# Copyright (C) 2026 Arcee AI
# SPDX-License-Identifier: LGPL-3.0-only

from typing import Optional

import torch

from mergekit.merge_methods.base import (
    BasePolicy,
    InputContract,
    OptionalTensorPolicy,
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


def nuslerp(
    t: float,
    v0: torch.Tensor,
    v1: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-8,
    flatten: bool = False,
    origin: Optional[torch.Tensor] = None,
):
    """SLERP between v0 and v1, taken relative to `origin` if it is given."""
    out_shape = v0.shape

    if flatten or v0.dim() == 0:
        flatten = True
        v0 = v0.reshape(-1)
        v1 = v1.reshape(-1)
        origin = origin.reshape(-1) if origin is not None else None
    elif dim != -1:
        v0 = v0.transpose(dim, -1)
        v1 = v1.transpose(dim, -1)
        origin = origin.transpose(dim, -1) if origin is not None else None

    dtype = work_dtype(v0)
    chunks = last_dim_chunks(v0)

    def _load(tensor: torch.Tensor, c: slice) -> torch.Tensor:
        x = tensor[..., c].to(dtype)
        return x if origin is None else x - origin[..., c].to(dtype)

    norm0 = chunked_norm(_load(v0, c) for c in chunks).clamp(min=1e-7)
    norm1 = chunked_norm(_load(v1, c) for c in chunks).clamp(min=1e-7)
    cos_theta = chunked_sum(
        (_load(v0, c) / norm0) * (_load(v1, c) / norm1) for c in chunks
    ).clamp(-1, 1)
    colinear = (1 - cos_theta.square()) <= eps**2
    # Keep the unselected spherical branch finite, including its derivatives.
    # Overwriting a singular result afterward still leaves NaNs in backward().
    theta = torch.acos(torch.where(colinear, 0, cos_theta))
    sin_theta = torch.sin(theta)
    coef0 = torch.where(colinear, 1 - t, torch.sin((1 - t) * theta) / sin_theta)
    coef1 = torch.where(colinear, t, torch.sin(t * theta) / sin_theta)

    result = torch.empty_like(v0)
    for c in chunks:
        part = coef0 * _load(v0, c) + coef1 * _load(v1, c)
        result[..., c] = part if origin is None else part + origin[..., c].to(dtype)

    if dim != -1 and not flatten:
        result = result.transpose(dim, -1)
    return result.reshape(out_shape)


@merge_method(
    name="nuslerp",
    pretty_name="NuSLERP",
    optional_tensor_policy=OptionalTensorPolicy.PASSTHROUGH_SINGLETON,
    contract=InputContract(
        base=BasePolicy.OPTIONAL,
        min_non_base=2,
        max_non_base=2,
    ),
)
def nuslerp_merge_method(
    group: TensorGroup,
    weight: PerNonBase[float],
    nuslerp_row_wise: bool = False,
    nuslerp_flatten: bool = True,
) -> torch.Tensor:
    entries = group.non_base
    tensors = [entry.tensor for entry in entries]
    weights = weight.values_for(entries)
    total = sum(weights)
    t = 0.5 if abs(total) < 1e-6 else weights[1] / total
    return nuslerp(
        t,
        tensors[0],
        tensors[1],
        dim=0 if nuslerp_row_wise else -1,
        flatten=nuslerp_flatten,
        origin=group.base.tensor if group.base else None,
    )
