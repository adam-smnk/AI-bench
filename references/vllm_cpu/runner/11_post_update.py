"""Commit of a step's sampled tokens to the state of the requests, in place.

A request that sampled a token appends it to its ids, stores it as the last
one, and counts it for the penalties. The computed tokens grow by the step's
tokens without the rejected ones. idx_mapping holds the state slot of every
request, without duplicates. vLLM's function also commits several tokens per
request (speculative decoding), which is off here.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(
        self,
        idx_mapping,
        num_computed,
        last_sampled,
        output_counts,
        sampled,
        num_sampled,
        num_rejected,
        query_start_loc,
        all_token_ids,
        total_len,
    ):
        num_computed[idx_mapping] += query_start_loc.diff() - num_rejected
        got = num_sampled > 0
        slot = idx_mapping[got]
        token = sampled[got, 0]
        last_sampled[slot, 0] = token
        all_token_ids[slot, total_len[slot].to(torch.int64)] = token.to(torch.int32)
        output_counts[slot, token] += 1
        total_len[slot] += 1
        return num_computed, last_sampled, output_counts, all_token_ids, total_len
