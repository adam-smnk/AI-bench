"""Repetition, frequency and presence penalties of the sampled logits, in place.

Tokens of the prompt have their bit set in prompt_mask, 32 to a word from the
lowest bit on; counts holds how often the output has every token. Tokens of
either are made less likely by the repetition penalty (a factor), and those of
the output also by the other two (subtracted, frequency per occurrence).
idx_mapping holds the state slot of every row. vLLM's function also counts
draft tokens, which are off here.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(
        self, logits, idx_mapping, repetition, frequency, presence, prompt_mask, counts
    ):
        bits = (prompt_mask[idx_mapping][:, :, None] >> torch.arange(32)) & 1
        in_prompt = bits.flatten(1)[:, : logits.shape[1]] != 0
        count = counts[idx_mapping]
        in_output = count > 0
        penalty = repetition[idx_mapping][:, None]
        scale = torch.where(in_prompt | in_output, penalty, 1.0)
        logits.mul_(torch.where(logits > 0, 1.0 / scale, scale))
        logits.sub_(frequency[idx_mapping][:, None] * count)
        return logits.sub_(presence[idx_mapping][:, None] * in_output)
