"""Token whose log-probability every prompt position has to give: the next one.

idx_mapping holds the state slot of every request; its tokens in the step are
query_start_loc[i] to query_start_loc[i + 1].
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, query_start_loc, idx_mapping, num_computed, all_token_ids):
        query_lens = query_start_loc.diff()
        row = torch.repeat_interleave(idx_mapping, query_lens)
        first = num_computed[idx_mapping] + 1 - query_start_loc[:-1]
        column = torch.arange(len(row)) + torch.repeat_interleave(first, query_lens)
        return all_token_ids[row, column].to(torch.int64)
