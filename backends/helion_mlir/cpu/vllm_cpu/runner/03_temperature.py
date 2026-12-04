"""Logits divided by the temperature of their request, in place."""

import math

import helion.language as hl
import helion_mlir_backend  # noqa: F401
from torch import Tensor
import torch.nn as nn

from helion_mlir_cpu_utils import per_config


@per_config(backend="mlir")
def apply_temperature(
    logits: Tensor, idx_mapping: Tensor, temperature: Tensor
) -> Tensor:
    rows, vocab = logits.shape
    for r, v in hl.tile([rows, vocab], block_size=[1, hl.register_block_size(vocab)]):
        temp = temperature[idx_mapping[r.begin]]
        if (temp != 0.0) & (temp != 1.0):
            logits[r, v] = logits[r, v] / temp
    return logits


class Model(nn.Module):
    def forward(self, logits, idx_mapping, temperature):
        # Chunks of a row go to different threads: a step may have fewer rows than
        # there are threads. They divide the row unless that makes them tiny.
        chunk = math.gcd(logits.shape[1], 8192)
        chunk = chunk if chunk >= 64 else 8192
        return apply_temperature((chunk,))(logits, idx_mapping, temperature)
