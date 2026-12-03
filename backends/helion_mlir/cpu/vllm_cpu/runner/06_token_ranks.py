"""Rank of one token of every row: the number of logits at least as large."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1024]))
def token_ranks(logits: Tensor, token_ids: Tensor) -> Tensor:
    rows, vocab = logits.shape
    out = torch.empty([rows], dtype=torch.int64, device=logits.device)
    for r in hl.grid(rows):
        x = logits[r, token_ids[r]].to(torch.float32)
        count = hl.zeros([], dtype=torch.int32)
        for v in hl.tile(vocab):
            above = logits[r, v].to(torch.float32) >= x
            count = count + above.sum(dtype=torch.int32)
        out[r] = count.to(torch.int64)
    return out


class Model(nn.Module):
    def forward(self, logits, token_ids):
        return token_ranks(logits, token_ids)
