"""Positions of a step's tokens and the length of every sequence, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
from torch import Tensor
import torch.nn as nn


@helion.kernel(
    backend="mlir",
    config=helion.Config(block_sizes=[256, 256], pid_type="persistent_blocked"),
)
def positions_and_lengths(
    idx_mapping: Tensor,
    query_start_loc: Tensor,
    num_computed: Tensor,
    pos: Tensor,
    seq_lens: Tensor,
) -> tuple[Tensor, Tensor]:
    num_reqs = idx_mapping.size(0)
    for r in hl.grid(num_reqs):
        computed = num_computed[idx_mapping[r]]
        start, end = query_start_loc[r], query_start_loc[r + 1]
        seq_lens[r] = computed + end - start
        for t in hl.tile(start, end):
            pos[t] = computed + t.index - start
    hl.barrier()
    for r in hl.tile(num_reqs, seq_lens.size(0)):
        seq_lens[r] = 0
    return pos, seq_lens


class Model(nn.Module):
    def forward(self, idx_mapping, query_start_loc, num_computed, pos, seq_lens):
        return positions_and_lengths(
            idx_mapping, query_start_loc, num_computed, pos, seq_lens
        )
