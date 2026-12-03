"""Log-probabilities of selected tokens of every row, in f32.

A vocabulary of one token is not supported.
"""

import math

import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn

from helion_mlir_cpu_utils import per_config


# One program per row: a row of logits stays in L2 between its two passes.
@per_config(backend="mlir")
def token_logprobs(logits: Tensor, token_ids: Tensor) -> Tensor:
    rows, vocab = logits.shape
    hl.specialize(vocab)
    chunk = hl.register_block_size(vocab)
    out = torch.empty(token_ids.shape, dtype=torch.float32, device=logits.device)
    for r in hl.grid(rows):
        top = hl.full([chunk], float("-inf"), dtype=torch.float32)
        for v in hl.tile(vocab, block_size=chunk):
            top = torch.maximum(top, logits[r, v].to(torch.float32))
        row_top = top.amax()
        total = hl.zeros([chunk], dtype=torch.float32)
        for v in hl.tile(vocab, block_size=chunk):
            total = total + torch.exp(logits[r, v].to(torch.float32) - row_top)
        picked = logits[r, token_ids[r, :]].to(torch.float32)
        out[r, :] = picked - row_top - torch.log(total.sum())
    return out


class Model(nn.Module):
    def forward(self, logits, token_ids):
        # The lanes of a chunk accumulate across chunks, which divide the row:
        # the padding of a partial one would count as zeros.
        chunk = math.gcd(logits.shape[1], 1024)
        return token_logprobs((chunk,))(logits, token_ids)
