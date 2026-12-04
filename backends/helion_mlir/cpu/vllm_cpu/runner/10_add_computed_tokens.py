"""Computed tokens of every request, increased by its tokens of the step."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
from torch import Tensor
import torch.nn as nn


# At most a few hundred requests: one tile holds them all.
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[256]))
def add_computed_tokens(
    idx_mapping: Tensor, num_computed: Tensor, query_start_loc: Tensor
) -> Tensor:
    for r in hl.tile(idx_mapping.size(0)):
        slot = idx_mapping[r]
        tokens = query_start_loc[r.index + 1] - query_start_loc[r]
        num_computed[slot] = num_computed[slot] + tokens
    return num_computed


class Model(nn.Module):
    def forward(self, idx_mapping, num_computed, query_start_loc):
        return add_computed_tokens(idx_mapping, num_computed, query_start_loc)
