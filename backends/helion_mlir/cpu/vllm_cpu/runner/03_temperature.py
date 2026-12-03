"""Logits divided by the temperature of their request, in place."""

import math

import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn

from helion_mlir_cpu_utils import per_config


@per_config(backend="mlir")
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
        # Equal chunks of a row go to different threads: a step may have fewer rows
        # than there are threads.
        vocab = logits.shape[1]
        chunk = vocab // math.gcd(vocab, 16)
        return apply_temperature((1, chunk))(logits, idx_mapping, temperature)
