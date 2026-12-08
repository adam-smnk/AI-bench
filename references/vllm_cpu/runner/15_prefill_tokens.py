"""Input tokens of the requests that still process their prompt, in place.

Every such request copies the next tokens of its prompt into its part of the
step, query_start_loc[i] to query_start_loc[i + 1], and the ones after them
into next_tokens, with 0 behind the prompt. The others change nothing.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(
        self,
        input_ids,
        next_tokens,
        idx_mapping,
        query_start_loc,
        all_token_ids,
        prefill_len,
        num_computed,
    ):
        prefilling = num_computed[idx_mapping] < prefill_len[idx_mapping]
        slots = idx_mapping[prefilling]
        starts = query_start_loc[:-1][prefilling]
        query_lens = query_start_loc.diff()[prefilling]
        computed = num_computed[slots]

        row = torch.repeat_interleave(slots, query_lens)
        offset = torch.arange(len(row)) - torch.repeat_interleave(
            query_lens.cumsum(0) - query_lens, query_lens
        )
        source = torch.repeat_interleave(computed, query_lens) + offset
        target = torch.repeat_interleave(starts, query_lens) + offset
        input_ids[target] = all_token_ids[row, source]

        ahead = torch.arange(len(next_tokens))[:, None] + computed + query_lens
        inside = ahead < prefill_len[slots]
        tokens = all_token_ids[slots, torch.where(inside, ahead, 0)]
        next_tokens[:, slots] = torch.where(inside, tokens, 0)
        return input_ids, next_tokens
