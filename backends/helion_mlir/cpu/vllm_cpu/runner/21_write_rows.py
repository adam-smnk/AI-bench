"""Runs of values written into rows of the request state, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[16]))
def write_rows(
    output: Tensor, indices: Tensor, starts: Tensor, contents: Tensor, ends: Tensor
) -> Tensor:
    for w in hl.grid(indices.size(0)):
        first = hl.zeros([], dtype=torch.int32)
        if w > 0:
            first = ends[w - 1]
        row, start = indices[w], starts[w]
        for c in hl.tile(start, start + ends[w] - first):
            output[row, c] = contents[first + c.index - start]
    return output


class Model(nn.Module):
    def __init__(self, max_len):
        super().__init__()

    def forward(self, output, indices, starts, contents, offsets):
        return write_rows(output, indices, starts, contents, offsets[1:])
