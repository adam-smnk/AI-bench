"""Logits of the tokens that a grammar forbids set to -inf, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1024]))
def apply_grammar_bitmask(
    logits: Tensor, logits_indices: Tensor, cu_num_logits: Tensor, bitmask: Tensor
) -> Tensor:
    for m in hl.grid(bitmask.size(0)):
        request = logits_indices[m]
        row = cu_num_logits[request]
        if cu_num_logits[request + 1] > row:
            for v in hl.tile(logits.size(1)):
                bit = (bitmask[m, v.index // 32] >> (v.index % 32)) & 1
                logits[row, v] = torch.where(bit == 0, float("-inf"), logits[row, v])
    return logits


class Model(nn.Module):
    def forward(self, logits, logits_indices, cu_num_logits, bitmask):
        return apply_grammar_bitmask(logits, logits_indices, cu_num_logits, bitmask)
