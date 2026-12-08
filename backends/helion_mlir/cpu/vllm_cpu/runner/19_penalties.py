"""Repetition, frequency and presence penalties of the sampled logits, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


# One word of the mask holds the bits of 32 tokens.
@helion.kernel(backend="mlir", config=helion.Config())
def apply_penalties(
    logits: Tensor,
    idx_mapping: Tensor,
    repetition: Tensor,
    frequency: Tensor,
    presence: Tensor,
    prompt_mask: Tensor,
    counts: Tensor,
) -> Tensor:
    for t in hl.tile(logits.size(1), block_size=32):
        for r in hl.grid(logits.size(0)):
            slot = idx_mapping[r]
            rep, freq, pres = repetition[slot], frequency[slot], presence[slot]
            if (rep != 1.0) | (freq != 0.0) | (pres != 0.0):
                x, count = logits[r, t], counts[slot, t]
                if rep != 1.0:
                    bits = (prompt_mask[slot, t.id] >> (t.index - t.begin)) & 1
                    scale = torch.where((bits != 0) | (count > 0), rep, 1.0)
                    x = x * torch.where(x > 0, 1.0 / scale, scale)
                logits[r, t] = x - freq * count - pres * (count > 0)
    return logits


class Model(nn.Module):
    def forward(self, *args):
        return apply_penalties(*args)
