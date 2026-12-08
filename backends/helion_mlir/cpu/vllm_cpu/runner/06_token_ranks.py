"""Rank of one token of every row: the number of logits at least as large."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


@helion.kernel(backend="mlir", config=helion.Config())
def token_ranks(logits: Tensor, token_ids: Tensor) -> Tensor:
    out = torch.empty([logits.size(0)], dtype=torch.int64, device=logits.device)
    for r in hl.grid(logits.size(0)):
        out[r] = (logits[r, :] >= logits[r, token_ids[r]]).sum()
    return out


class Model(nn.Module):
    def forward(self, logits, token_ids):
        return token_ranks(logits, token_ids)
