"""Slot in the KV cache of every token of a step, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn

BLOCK = 128


@helion.kernel(
    backend="mlir",
    config=helion.Config(block_sizes=[256, 256], pid_type="persistent_blocked"),
)
def slot_mapping(
    idx_mapping: Tensor,
    query_start_loc: Tensor,
    pos: Tensor,
    table: Tensor,
    block: hl.constexpr,
    slots: Tensor,
) -> Tensor:
    num_reqs = idx_mapping.size(0)
    blocks, held_max = table.view(-1), table.size(1)
    for r in hl.grid(num_reqs):
        row = idx_mapping[r]
        for t in hl.tile(query_start_loc[r], query_start_loc[r + 1]):
            p = pos[t]
            held = hl.load(blocks, [row * held_max + p // block], extra_mask=row >= 0)
            slots[t] = torch.where(row >= 0, held * block + p % block, -1)
    hl.barrier()
    for _ in hl.grid(1):
        for t in hl.tile(query_start_loc[num_reqs], slots.size(0)):
            slots[t] = -1
    return slots


class Model(nn.Module):
    def forward(self, idx_mapping, query_start_loc, pos, table, slots):
        return slot_mapping(idx_mapping, query_start_loc, pos, table, BLOCK, slots)
