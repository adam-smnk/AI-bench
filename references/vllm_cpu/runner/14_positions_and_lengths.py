"""Positions of a step's tokens, and the length of every sequence after it.

idx_mapping holds the state slot of every request; its tokens are
query_start_loc[i] to query_start_loc[i + 1]. The lengths of unused rows are 0,
and positions behind the last token stay as they are.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, idx_mapping, query_start_loc, num_computed, pos, seq_lens):
        num_reqs = len(idx_mapping)
        computed = num_computed[idx_mapping]
        query_lens = query_start_loc.diff()
        seq_lens.zero_()
        seq_lens[:num_reqs] = computed + query_lens
        num_tokens = int(query_start_loc[-1])
        shift = torch.repeat_interleave(computed - query_start_loc[:-1], query_lens)
        pos[:num_tokens] = torch.arange(num_tokens) + shift
        return pos, seq_lens
