"""Logits of the tokens that a grammar forbids set to -inf, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


# One word of the mask holds the bits of 32 tokens.
@helion.kernel(backend="mlir", config=helion.Config())
def apply_grammar_bitmask(
    logits: Tensor, logits_indices: Tensor, cu_num_logits: Tensor, bitmask: Tensor
) -> Tensor:
    for t in hl.tile(logits.size(1), block_size=32):
        for m in hl.grid(bitmask.size(0)):
            request = logits_indices[m]
            row = cu_num_logits[request]
            if cu_num_logits[request + 1] > row:
                bits = (bitmask[m, t.id] >> (t.index - t.begin)) & 1
                logits[row, t] = torch.where(bits == 0, float("-inf"), logits[row, t])
    return logits


class Model(nn.Module):
    def forward(self, logits, logits_indices, cu_num_logits, bitmask):
        return apply_grammar_bitmask(logits, logits_indices, cu_num_logits, bitmask)
