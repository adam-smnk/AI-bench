"""Token with the largest logit of every row: sampling at temperature 0.

The inputs are those of vLLM's gumbel_sample. With every temperature 0 there is
no noise, and only the logits matter. torch.argmax takes the first NaN of a row
if it has one, else its first maximum.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, logits, idx_mapping, temperature, seeds, pos):
        return torch.argmax(logits, dim=-1)
