# Copyright (C) 2026 Arcee AI
# SPDX-License-Identifier: LGPL-3.0-only

from itertools import combinations

import torch

from mergekit.merge_methods.base import (
    BasePolicy,
    InputContract,
    OptionalTensorPolicy,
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
    name="model_stock",
    pretty_name="Model Stock",
    optional_tensor_policy=OptionalTensorPolicy.BASE_OR_SKIP,
    reference_url="https://arxiv.org/abs/2403.19522",
    contract=InputContract(
        base=BasePolicy.REQUIRED,
        min_inputs=3,
    ),
)
def model_stock_merge_method(
    group: TensorGroup, filter_wise: bool = False
) -> torch.Tensor:
    all_weights = [group.base.tensor] + [entry.tensor for entry in group.non_base]
    w_0, ws = all_weights[0], all_weights[1:]
    out_shape = w_0.shape

    if filter_wise:
        if w_0.dim() <= 1:
            w_0 = w_0.reshape(1, -1)
            ws = [weight.reshape(1, -1) for weight in ws]
    else:
        w_0 = w_0.reshape(-1)
        ws = [weight.reshape(-1) for weight in ws]

    dtype = work_dtype(w_0)
    chunks = last_dim_chunks(w_0)

    def _offset(weight: torch.Tensor, c: slice) -> torch.Tensor:
        return weight[..., c].to(dtype) - w_0[..., c].to(dtype)

    norms = [chunked_norm(_offset(weight, c) for c in chunks) for weight in ws]
    cos_thetas = []
    for idx_a, idx_b in combinations(range(len(ws)), 2):
        dot = chunked_sum(_offset(ws[idx_a], c) * _offset(ws[idx_b], c) for c in chunks)
        norm_product = norms[idx_a] * norms[idx_b]
        cos_thetas.append((dot / norm_product.clamp(min=1e-6)).clamp(-1, 1))

    cos_theta = torch.stack(cos_thetas).mean(dim=0)
    count = len(ws)
    denominator = 1 + (count - 1) * cos_theta
    # At the singularity there is no finite interpolation estimate. Keep the
    # base for that filter instead of amplifying opposing updates. Mask the
    # denominator too: torch.where alone would leave NaNs in backward().
    singular = denominator.abs() < 1e-6
    safe_denominator = torch.where(singular, torch.ones_like(denominator), denominator)
    t = torch.where(
        singular,
        torch.zeros_like(cos_theta),
        (count * cos_theta) / safe_denominator,
    )
    result = torch.empty_like(w_0)
    for c in chunks:
        average = sum(weight[..., c].to(dtype) for weight in ws) / count
        result[..., c] = t * average + (1 - t) * w_0[..., c].to(dtype)
    return result.reshape(out_shape)
