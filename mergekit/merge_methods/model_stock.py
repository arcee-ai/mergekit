# Copyright (C) 2026 Arcee AI
# SPDX-License-Identifier: LGPL-3.0-only

import torch

from mergekit.merge_methods.base import (
    BasePolicy,
    InputContract,
    OptionalTensorPolicy,
    TensorGroup,
)
from mergekit.merge_methods.easy_define import merge_method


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
        if w_0.dim() == 1:
            w_0 = w_0.unsqueeze(0)
            ws = [weight.unsqueeze(0) for weight in ws]
    else:
        w_0 = w_0.reshape(-1)
        ws = [weight.reshape(-1) for weight in ws]

    offsets = [weight - w_0 for weight in ws]
    cos_thetas = []
    for idx, offset_a in enumerate(offsets):
        for offset_b in offsets[idx + 1 :]:
            norm_product = torch.norm(offset_a, dim=-1) * torch.norm(offset_b, dim=-1)
            # Only guard against division by zero. Small fine-tuning updates have
            # a norm product well below any fixed floor.
            norm_product = torch.where(norm_product > 0, norm_product, 1)
            cos_thetas.append(
                ((offset_a * offset_b).sum(dim=-1) / norm_product).clamp(-1, 1)
            )

    cos_theta = torch.stack(cos_thetas).mean(dim=0).unsqueeze(-1)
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
    average = sum(ws) / count
    return (t * average + (1 - t) * w_0).reshape(out_shape)
