"""Logits of the tokens that a grammar forbids set to -inf, in place.

A mask holds one bit per token, 32 in a word from the lowest bit on, and a set
bit allows its token. logits_indices names the request of every mask, whose row
of logits is cu_num_logits[request]. A request without a row is skipped.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, logits, logits_indices, cu_num_logits, bitmask):
        row = cu_num_logits[logits_indices]
        active = cu_num_logits[logits_indices + 1] > row
        bits = (bitmask[active][:, :, None] >> torch.arange(32)) & 1
        banned = bits.flatten(1)[:, : logits.shape[1]] == 0
        row = row[active]
        logits[row] = logits[row].masked_fill(banned, float("-inf"))
        return logits
