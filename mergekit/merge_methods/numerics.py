# Copyright (C) 2026 Arcee AI
# SPDX-License-Identifier: LGPL-3.0-only

"""Reductions over weights of any dtype, computed in at least float32.

The elements of a normalized weight are around 1 / sqrt(numel), so their products
underflow in float16, and bfloat16 is too coarse for the angle between two similar
weights. Callers convert one chunk at a time, so that the full precision scratch
stays small whatever the size of the weight.
"""

from typing import Iterable, List

import torch

_CHUNK_ELEMENTS = 1024 * 1024


def work_dtype(tensor: torch.Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def last_dim_chunks(tensor: torch.Tensor) -> List[slice]:
    """Slices over the last dimension that hold a bounded number of elements."""
    length = tensor.shape[-1]
    rows = max(1, tensor.shape[:-1].numel())
    size = max(1, _CHUNK_ELEMENTS // rows)
    return [slice(start, start + size) for start in range(0, max(1, length), size)]


def chunked_sum(chunks: Iterable[torch.Tensor]) -> torch.Tensor:
    """Sum over the last dimension of a tensor given in chunks, keeping it."""
    return torch.stack([x.sum(dim=-1, keepdim=True) for x in chunks]).sum(dim=0)


def chunked_norm(chunks: Iterable[torch.Tensor]) -> torch.Tensor:
    """Norm over the last dimension of a tensor given in chunks, keeping it."""
    # torch.norm accumulates float32 naively on CPU, which is off by 0.2% for a
    # typical embedding matrix. A sum is pairwise, and accurate.
    squares = chunked_sum(x.square() for x in chunks)
    # The root has an infinite derivative at zero, so make it zero there.
    nonzero = squares > 0
    return torch.where(nonzero, squares, 1).sqrt() * nonzero
