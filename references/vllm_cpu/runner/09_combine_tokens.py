"""Rows of the logits to sample from, and the input tokens of decode requests.

Every request samples from its last token of the step. A request past its
prompt takes the token it sampled last as that token's id, in place.
idx_mapping holds the state slot of every request; its tokens are
query_start_loc[i] to query_start_loc[i + 1]. vLLM's function also handles
several rows of logits per request and draft tokens, which are off here.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(
        self,
        input_ids,
        idx_mapping,
        last_sampled,
        query_start_loc,
        seq_lens,
        prefill_len,
    ):
        logits_indices = query_start_loc[1:].to(torch.int64) - 1
        decode = seq_lens > prefill_len[idx_mapping]
        last = last_sampled[idx_mapping, 0].to(input_ids.dtype)
        input_ids[logits_indices] = torch.where(decode, last, input_ids[logits_indices])
        return logits_indices, input_ids
