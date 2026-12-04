"""Block table of a step: the rows of its requests from the persistent table."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


@helion.kernel(
    backend="mlir",
    config=helion.Config(block_sizes=[1, 1024, 1], pid_type="persistent_blocked"),
)
def gather_block_table(
    idx_mapping: Tensor, table: Tensor, num_blocks: Tensor, batch: Tensor
) -> Tensor:
    rows, blocks = batch.shape
    num_reqs = idx_mapping.size(0)
    for r, b in hl.tile([num_reqs, blocks]):
        slot = idx_mapping[r]
        held = b.index[None, :] < num_blocks[slot][:, None]
        batch[r, b] = torch.where(held, table[slot, b], 0)
    hl.barrier()
    for r in hl.tile(num_reqs, rows):
        batch[r, :] = 0
    return batch


class Model(nn.Module):
    def forward(self, idx_mapping, table, num_blocks, batch):
        return gather_block_table(idx_mapping, table, num_blocks, batch)
