"""Logits divided by the temperature of their request, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


# Chunks of a row go to different threads: a step may have fewer rows than
# there are threads. 8192 logits are enough work for one.
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1, 8192]))
def apply_temperature(
    logits: Tensor, idx_mapping: Tensor, temperature: Tensor
) -> Tensor:
    rows, vocab = logits.shape
    for r, v in hl.tile([rows, vocab]):
        temp = temperature[idx_mapping[r]]
        temp = torch.where(temp == 0.0, 1.0, temp)
        logits[r, v] = logits[r, v] / temp[:, None]
    return logits


class Model(nn.Module):
    def forward(self, logits, idx_mapping, temperature):
        return apply_temperature(logits, idx_mapping, temperature)
