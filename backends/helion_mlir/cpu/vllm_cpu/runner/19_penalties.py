"""Repetition, frequency and presence penalties of the sampled logits, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1024]))
def apply_penalties(
    logits: Tensor,
    idx_mapping: Tensor,
    repetition: Tensor,
    frequency: Tensor,
    presence: Tensor,
    prompt_mask: Tensor,
    counts: Tensor,
) -> Tensor:
    words, num_words = prompt_mask.view(-1), prompt_mask.size(1)
    for r in hl.grid(logits.size(0)):
        slot = idx_mapping[r]
        rep, freq, pres = repetition[slot], frequency[slot], presence[slot]
        if (rep != 1.0) | (freq != 0.0) | (pres != 0.0):
            for v in hl.tile(logits.size(1)):
                x, count = logits[r, v], counts[slot, v]
                word = words[slot * num_words + v.index // 32]
                in_prompt = ((word >> (v.index % 32)) & 1) != 0
                scale = torch.where(in_prompt | (count > 0), rep, 1.0)
                x = x * torch.where(x > 0, 1.0 / scale, scale)
                logits[r, v] = x - freq * count - pres * (count > 0)
    return logits


class Model(nn.Module):
    def forward(self, *args):
        return apply_penalties(*args)
