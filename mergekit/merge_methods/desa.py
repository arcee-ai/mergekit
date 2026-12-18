# Copyright (C) 2026 Arcee AI
# SPDX-License-Identifier: LGPL-3.0-only

"""Delivered-Energy Spectral Allocation (DESA)."""

from typing import Annotated, List

import torch
from pydantic import Field

from mergekit.merge_methods.base import (
    BasePolicy,
    InputContract,
    PerNonBase,
    TensorGroup,
)
from mergekit.merge_methods.easy_define import merge_method


def _sqrt_and_invsqrt(G: torch.Tensor):
    """Return the diagonal of the Gram square root and its pseudoinverse."""
    lam, q = torch.linalg.eigh(G)
    root = lam.clamp_min(0).sqrt()
    # Shared singular directions and padding can make the Gram matrix singular.
    # Do not amplify roundoff in its null space during whitening.
    cutoff = lam[-1] * torch.finfo(lam.dtype).eps
    inv_root = torch.where(lam > cutoff, 1.0 / (root + 1e-12), 0.0)
    inv = q @ torch.diag(inv_root) @ q.mT
    diag_root = (q.pow(2) * root.unsqueeze(0)).sum(1)
    return diag_root, inv


def _retention_floor(
    u: torch.Tensor, paid: torch.Tensor, phi: torch.Tensor
) -> torch.Tensor:
    """Clamp each share to its minimum and redistribute the remaining energy."""
    N = u.numel()
    total_u = u.sum()
    tp = paid.sum()
    if float(total_u) <= 0 or float(tp) <= 0:
        return u
    share = u / total_u
    floor = phi * (paid / tp)
    clamped = torch.zeros(N, dtype=torch.bool, device=u.device)
    s = share
    for _ in range(N):
        rem = 1.0 - floor[clamped].sum()
        free = ~clamped
        denom = share[free].sum()
        if float(denom) <= 0:
            break
        s = torch.where(clamped, floor, share / denom * rem)
        newly = free & (s < floor)
        if not bool(newly.any()):
            break
        clamped = clamped | newly
    return s * total_u


def _desa_orthogonalize(
    deltas: List[torch.Tensor],
    beta: float,
    gate_p: float,
    energy_preserve: bool,
    floor: List[float],
) -> torch.Tensor:
    N = len(deltas)
    device = deltas[0].device
    dtype = deltas[0].dtype
    original_shape = deltas[0].shape
    compute_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    deltas = [d.to(compute_dtype) for d in deltas]

    phi = (
        torch.tensor(floor, device=device, dtype=compute_dtype) if any(floor) else None
    )

    if len(original_shape) > 2:
        deltas = [d.reshape(original_shape[0], -1) for d in deltas]

    rows, cols = deltas[0].shape
    min_dim = min(rows, cols)
    k = max(1, int(min_dim / N))

    if k * N > min_dim:
        result = torch.stack(deltas).mean(dim=0)
        if len(original_shape) > 2:
            result = result.reshape(original_shape)
        return result.to(dtype)

    # Keep the zero-padded slots when min_dim is not divisible by N.
    # Removing them changes the eigendecomposition in finite precision.
    n_slots = min_dim
    sum_u = torch.zeros(rows, n_slots, device=device, dtype=compute_dtype)
    sum_s = torch.zeros(n_slots, device=device, dtype=compute_dtype)
    sum_v = torch.zeros(n_slots, cols, device=device, dtype=compute_dtype)
    # Track the owning expert through the sort. Empty slots have ID -1.
    block = torch.full((n_slots,), -1, device=device, dtype=torch.long)

    for i, delta in enumerate(deltas):
        u, s, v = torch.linalg.svd(delta, full_matrices=False)
        sum_u[:, i * k : (i + 1) * k] = u[:, :k]
        sum_s[i * k : (i + 1) * k] = s[:k]
        sum_v[i * k : (i + 1) * k, :] = v[:k, :]
        block[i * k : (i + 1) * k] = i

    sum_s, indices = torch.sort(sum_s, stable=True)
    sum_u = torch.index_select(sum_u, 1, indices)
    sum_v = torch.index_select(sum_v, 0, indices)
    block = torch.index_select(block, 0, indices)

    # Each Gram decomposition gives the whitening transform and the alignment.
    align_u, u_orth = _sqrt_and_invsqrt(sum_u.mT @ sum_u)
    align_v, v_orth = _sqrt_and_invsqrt(sum_v @ sum_v.mT)
    gate = (align_u * align_v).clamp_min(0.0).pow(gate_p)
    s_gated = gate * sum_s

    # Allocate energy per expert, excluding the zero-padded slots.
    paid = torch.zeros(N, device=device, dtype=compute_dtype)
    paid.index_add_(0, block.clamp_min(0), s_gated.pow(2) * (block >= 0))
    if phi is None:
        # Skip renormalization for all-zero floors to preserve rounding.
        alpha = torch.where(paid > 0, paid.pow(-0.5 * beta), torch.ones_like(paid))
    else:
        u = torch.where(paid > 0, paid.pow(1.0 - beta), torch.zeros_like(paid))
        t = _retention_floor(u, paid, phi)
        alpha = torch.where(
            paid > 0, (t / paid).clamp_min(0.0).sqrt(), torch.ones_like(paid)
        )
    s_alloc = s_gated * torch.where(
        block >= 0, alpha[block.clamp_min(0)], torch.ones_like(s_gated)
    )

    # Restore the total top-k energy before applying the global scale.
    if energy_preserve:
        num = sum_s.pow(2).sum()
        den = s_alloc.pow(2).sum()
        if float(den) > 0:
            s_alloc = s_alloc * torch.sqrt(num / den)

    result = torch.linalg.multi_dot((sum_u, u_orth, torch.diag(s_alloc), v_orth, sum_v))

    if len(original_shape) > 2:
        result = result.reshape(original_shape)
    return result.to(dtype)


@merge_method(
    name="desa",
    pretty_name="Delivered-Energy Spectral Allocation",
    reference_url="https://openreview.net/forum?id=EAPLudodCg",
    contract=InputContract(base=BasePolicy.REQUIRED),
)
def desa_merge(
    group: TensorGroup,
    weight: PerNonBase[float] = 1.0,
    scaling_coefficient: float = 1.0,
    beta: float = 0.0,
    gate_p: Annotated[float, Field(ge=0)] = 0.0,
    energy_preserve: bool = True,
    floor: PerNonBase[Annotated[float, Field(ge=0, le=1)]] = 0.0,
) -> torch.Tensor:
    """Merge weighted task vectors with a retention floor for each expert."""
    base_tensor = group.base.tensor
    experts = group.non_base
    if not experts:
        return base_tensor

    deltas = [
        (entry.tensor.to(base_tensor.dtype) - base_tensor) * weight[entry.id]
        for entry in experts
    ]

    if deltas[0].dim() >= 2:
        merged_delta = _desa_orthogonalize(
            deltas,
            beta=beta,
            gate_p=gate_p,
            energy_preserve=energy_preserve,
            floor=floor.values_for(experts),
        )
    else:
        merged_delta = torch.stack(deltas).mean(dim=0)

    return (base_tensor + scaling_coefficient * merged_delta).to(base_tensor.dtype)
