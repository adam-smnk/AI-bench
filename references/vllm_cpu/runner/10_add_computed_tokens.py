"""Computed tokens of every request, increased by its tokens of the step.

The state is updated in place. idx_mapping holds the state slot of every
request, without duplicates.
"""

import torch.nn as nn


class Model(nn.Module):
    def forward(self, idx_mapping, num_computed, query_start_loc):
        num_computed[idx_mapping] += query_start_loc.diff()
        return num_computed
