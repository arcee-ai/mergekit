# Copyright (C) 2026 Arcee AI
# SPDX-License-Identifier: LGPL-3.0-only

from typing import Iterable

import torch

from mergekit.merge_methods.base import (
    BasePolicy,
    InputContract,
    PerNonBase,
    TensorGroup,
)
from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.numerics import (
    chunked_norm,
    chunked_sum,
    last_dim_chunks,
    work_dtype,
)


@merge_method(
    name="multislerp",
    pretty_name="Multi-SLERP",
    reference_url="https://goddard.blog/posts/multislerp-wow-what-a-cool-idea",
    contract=InputContract(base=BasePolicy.OPTIONAL, min_non_base=1),
)
def multislerp(
    group: TensorGroup,
    weight: PerNonBase[float],
    normalize_weights: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Implements barycentric interpolation on a hypersphere.

    The approach:
    1. Project points onto a tangent space at their weighted Euclidean mean.
    2. Perform the interpolation in the tangent space.
    3. Project the result back to the hypersphere.

    Limitations:
    - The weighted sum of the input tensors must not be zero.
    - The tensors must not be all parallel or antiparallel.

    Args:
        tensors: List of tensors to interpolate
        weight: List of weights for each tensor
        base_tensor: Optional tensor defining the origin of the hypersphere
        normalize_weights: If True, the weights will be normalized to sum to 1
        eps: Small constant for numerical stability
    """
    entries = group.non_base
    tensors = [entry.tensor for entry in entries]
    base_tensor = group.base.tensor if group.base else None
    if len(tensors) == 1:
        # No interpolation needed
        return tensors[0]

    flat = [tensor.reshape(-1) for tensor in tensors]
    base_flat = base_tensor.reshape(-1) if base_tensor is not None else None
    dtype = work_dtype(flat[0])
    chunks = last_dim_chunks(flat[0])

    def _load(tensor: torch.Tensor, c: slice) -> torch.Tensor:
        x = tensor[c].to(dtype)
        return x if base_flat is None else x - base_flat[c].to(dtype)

    def _finish(parts: Iterable[torch.Tensor]) -> torch.Tensor:
        result = torch.empty_like(flat[0])
        for c, part in zip(chunks, parts):
            result[c] = part if base_flat is None else part + base_flat[c].to(dtype)
        return result.view(tensors[0].shape)

    weights = torch.tensor(
        weight.values_for(entries), dtype=dtype, device=flat[0].device
    )
    if normalize_weights:
        weights = weights / weights.sum()

    # Project to unit hypersphere
    norms = torch.cat([chunked_norm(_load(x, c) for c in chunks) for x in flat])

    def _units(c: slice) -> torch.Tensor:
        return torch.stack([_load(x, c) for x in flat]) / (norms + eps).unsqueeze(-1)

    mean = [weights @ _units(c) for c in chunks]
    mean_norm = chunked_norm(mean)
    if mean_norm < eps:
        if len(flat) == 2:
            # fallback to linear interpolation
            return _finish(
                _load(flat[0], c) * weights[0] + _load(flat[1], c) * weights[1]
                for c in chunks
            )
        raise ValueError(
            "The weighted sum of the input tensors is zero. This occurs when "
            "antipodal vectors or sets of vectors have weights that exactly "
            "balance out (e.g., vectors a,-a with equal weights). Try using "
            "different weights if you have antipodal vectors."
        )
    mean = [part / mean_norm for part in mean]

    # Project to tangent space with the logarithmic map, which keeps each
    # point's geodesic distance theta from the mean. The orthogonal projection
    # alone would sum to zero, since mean is the direction of that same sum.
    dots = chunked_sum(_units(c) * m for c, m in zip(chunks, mean)).clamp(-1, 1)
    # theta / sin(theta) -> 1 as theta -> 0, and a point antipodal to the mean
    # has no tangent direction. Keep the unselected branch finite, including
    # its derivatives.
    regular = (1 - dots.square()) > eps**2
    theta = torch.acos(torch.where(regular, dots, 0))
    scale = torch.where(regular, theta / torch.sin(theta), 1)

    # Interpolate
    def _tangent(c: slice, m: torch.Tensor) -> torch.Tensor:
        return weights @ ((_units(c) - dots * m) * scale)

    # Project back to sphere using exponential map
    tangent_norm = chunked_norm(_tangent(c, m) for c, m in zip(chunks, mean)) + eps
    avg_norm = (norms * weights).sum()
    mean_coef = torch.cos(tangent_norm) * avg_norm
    tangent_coef = torch.sin(tangent_norm) / tangent_norm * avg_norm
    return _finish(
        m * mean_coef + _tangent(c, m) * tangent_coef for c, m in zip(chunks, mean)
    )
