"""Log-probabilities of selected tokens of every row, in f32."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


# One program per row: a row of logits stays in L2 between its two passes.
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1024, 1024]))
def token_logprobs(logits: Tensor, token_ids: Tensor) -> Tensor:
    rows, vocab = logits.shape
    out = torch.empty(token_ids.shape, dtype=torch.float32, device=logits.device)
    for r in hl.grid(rows):
        top = hl.full([], float("-inf"), dtype=torch.float32)
        for v in hl.tile(vocab):
            top = torch.maximum(top, logits[r, v].to(torch.float32).amax())
        total = hl.zeros([], dtype=torch.float32)
        for v in hl.tile(vocab):
            total = total + torch.exp(logits[r, v].to(torch.float32) - top).sum()
        picked = logits[r, token_ids[r, :]].to(torch.float32)
        out[r, :] = picked - top - torch.log(total)
    return out


class Model(nn.Module):
    def forward(self, logits, token_ids):
        return token_logprobs(logits, token_ids)
