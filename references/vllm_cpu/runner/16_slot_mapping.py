"""Slot in the KV cache of every token of a step, for one KV cache group.

A slot is the block of the token's position times the block size of 128, plus
the offset in the block. Requests with state slot -1 hold no blocks: their
tokens get -1, and so does everything behind the last token.
"""

import torch
import torch.nn as nn

BLOCK = 128


class Model(nn.Module):
    def forward(self, idx_mapping, query_start_loc, pos, table, slots):
        num_tokens = int(query_start_loc[-1])
        row = torch.repeat_interleave(idx_mapping, query_start_loc.diff())
        pos = pos[:num_tokens]
        real = row >= 0
        block = table[row.clamp(min=0), torch.where(real, pos, 0) // BLOCK]
        slots.fill_(-1)
        slots[:num_tokens] = torch.where(real, block * BLOCK + pos % BLOCK, -1)
        return slots
