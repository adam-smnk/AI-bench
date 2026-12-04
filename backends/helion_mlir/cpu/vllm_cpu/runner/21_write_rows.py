"""Runs of values written into rows of the request state, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1024]))
def write_rows(
    output: Tensor, indices: Tensor, starts: Tensor, contents: Tensor, ends: Tensor
) -> Tensor:
    flat, columns = output.view(-1), output.size(1)
    for w in hl.grid(indices.size(0)):
        first = hl.zeros([], dtype=torch.int32)
        if w > 0:
            first = ends[w - 1]
        at = indices[w].long() * columns + starts[w]
        for t in hl.tile(first, ends[w]):
            flat[at + t.index - first] = contents[t]
    return output


class Model(nn.Module):
    def __init__(self, max_len):
        super().__init__()

    def forward(self, output, indices, starts, contents, offsets):
        return write_rows(output, indices, starts, contents, offsets[1:])
