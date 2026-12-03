"""Min-p filter: drop tokens far less likely than the best one, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


# One program per row: a row of f32 logits stays in L2 between its two passes.
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1024, 1024]))
def apply_min_p(logits: Tensor, idx_mapping: Tensor, min_p: Tensor) -> Tensor:
    rows, vocab = logits.shape
    for r in hl.grid(rows):
        top = hl.full([], float("-inf"), dtype=torch.float32)
        for v in hl.tile(vocab):
            top = torch.maximum(top, logits[r, v].amax())
        threshold = top + torch.log(min_p[idx_mapping[r]])
        for v in hl.tile(vocab):
            x = logits[r, v]
            logits[r, v] = torch.where(x < threshold, float("-inf"), x)
    return logits


class Model(nn.Module):
    def forward(self, logits, idx_mapping, min_p):
        return apply_min_p(logits, idx_mapping, min_p)
