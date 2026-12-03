"""Min-p filter: drop tokens far less likely than the best one, in place."""

import math

import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn

from helion_mlir_cpu_utils import per_config


# One program per row: a row of f32 logits stays in L2 between its two passes.
@per_config(backend="mlir")
def apply_min_p(logits: Tensor, idx_mapping: Tensor, min_p: Tensor) -> Tensor:
    rows, vocab = logits.shape
    hl.specialize(vocab)
    chunk = hl.register_block_size(vocab)
    for r in hl.grid(rows):
        top = hl.full([chunk], float("-inf"), dtype=torch.float32)
        for v in hl.tile(vocab, block_size=chunk):
            top = torch.maximum(top, logits[r, v])
        threshold = top.amax() + torch.log(min_p[idx_mapping[r]])
        for v in hl.tile(vocab, block_size=chunk):
            x = logits[r, v]
            logits[r, v] = torch.where(x < threshold, float("-inf"), x)
    return logits


class Model(nn.Module):
    def forward(self, logits, idx_mapping, min_p):
        # The lanes of a chunk accumulate across chunks, which divide the row:
        # the padding of a partial one would count as zeros.
        chunk = math.gcd(logits.shape[1], 1024)
        return apply_min_p((chunk,))(logits, idx_mapping, min_p)
