# Copyright (C) 2026 Arcee AI
# SPDX-License-Identifier: LGPL-3.0-only

import torch

from mergekit.merge_methods.base import TensorGroup
from mergekit.merge_methods.easy_define import merge_method
from mergekit.merge_methods.numerics import (
    chunked_norm,
    chunked_sum,
    last_dim_chunks,
    work_dtype,
)


def karcher_merge_tensors(tensors, alphas, max_iter=10, tol=1e-5):
    """Compute a weighted Karcher mean on the unit hypersphere."""
    if len(tensors) == 1:
        return tensors[0]

    dtype = work_dtype(tensors[0])
    flat = [tensor.reshape(-1) for tensor in tensors]
    chunks = last_dim_chunks(flat[0])

    # Norms remain tensors wherever they affect the result. Scalar extraction
    # is only for choosing branches and deciding when to stop iterating.
    norms = [chunked_norm(x[c].to(dtype) for c in chunks) for x in flat]

    valid_indices = [idx for idx, norm in enumerate(norms) if norm.item() > tol]
    if not valid_indices:
        # The constant-zero branch still has zero derivatives for every input.
        return sum(tensor * 0 for tensor in tensors)

    valid_alphas = [alphas[idx] for idx in valid_indices]
    alpha_sum = sum(valid_alphas)
    normalized_alphas = [alpha / alpha_sum for alpha in valid_alphas]

    def _unit(idx: int, c: slice) -> torch.Tensor:
        return flat[idx][c].to(dtype) / norms[idx]

    mean = [
        sum(alpha * _unit(i, c) for alpha, i in zip(normalized_alphas, valid_indices))
        for c in chunks
    ]
    mean_norm = chunked_norm(mean)
    if mean_norm.item() < tol:
        mean = [_unit(valid_indices[0], c) for c in chunks]
    else:
        mean = [part / mean_norm for part in mean]

    for _ in range(max_iter):
        tangent = [torch.zeros_like(part) for part in mean]
        for alpha, idx in zip(normalized_alphas, valid_indices):
            dot = chunked_sum(m * _unit(idx, c) for m, c in zip(mean, chunks))
            dot = torch.clamp(dot, -1.0, 1.0)
            theta = torch.arccos(dot)
            if theta.item() < tol:
                continue
            coefficient = alpha * (theta / torch.sin(theta))
            for part, m, c in zip(tangent, mean, chunks):
                part += coefficient * (_unit(idx, c) - dot * m)

        tangent_norm = chunked_norm(tangent)
        if tangent_norm.item() < tol:
            break
        cos, sinc = torch.cos(tangent_norm), torch.sin(tangent_norm) / tangent_norm
        mean = [cos * m + sinc * part for m, part in zip(mean, tangent)]
        unit_norm = chunked_norm(mean)
        if unit_norm.item() > tol:
            mean = [part / unit_norm for part in mean]

    scale = sum(alpha * norm for alpha, norm in zip(alphas, norms))
    result = torch.empty_like(flat[0])
    for c, part in zip(chunks, mean):
        result[c] = scale * part
    return result.reshape(tensors[0].shape)


@merge_method(
    name="karcher",
    pretty_name="Karcher Mean",
    reference_url="https://arxiv.org/abs/2603.04972",
)
def karcher_merge_method(
    group: TensorGroup,
    max_iter: int = 10,
    tol: float = 1e-5,
) -> torch.Tensor:
    tensors = [entry.tensor for entry in group.entries]
    if len(tensors) == 1:
        return tensors[0]
    alphas = [1.0 / len(tensors)] * len(tensors)
    return karcher_merge_tensors(tensors, alphas, max_iter=max_iter, tol=tol)
