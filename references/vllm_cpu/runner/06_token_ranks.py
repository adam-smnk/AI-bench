"""Rank of one token of every row: the number of logits at least as large."""

import torch.nn as nn


class Model(nn.Module):
    def forward(self, logits, token_ids):
        return (logits >= logits.gather(-1, token_ids[:, None])).sum(dim=-1)
