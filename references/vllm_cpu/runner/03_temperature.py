"""Logits divided by the temperature of their request, in place.

idx_mapping holds the state slot of every row. Temperature 0 stands for greedy
sampling and leaves the row unchanged.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, logits, idx_mapping, temperature):
        temp = temperature[idx_mapping]
        temp = torch.where(temp == 0, 1.0, temp)
        return logits.div_(temp[:, None])
