"""Commit of a step's sampled tokens to the state of the requests, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
from torch import Tensor
import torch.nn as nn


@helion.kernel(backend="mlir", config=helion.Config())
def post_update(
    idx_mapping: Tensor,
    num_computed: Tensor,
    last_sampled: Tensor,
    output_counts: Tensor,
    sampled: Tensor,
    num_sampled: Tensor,
    num_rejected: Tensor,
    query_start_loc: Tensor,
    all_token_ids: Tensor,
    total_len: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    ids, counts = all_token_ids.view(-1), output_counts.view(-1)
    max_len, vocab = all_token_ids.size(1), output_counts.size(1)
    for r in hl.grid(idx_mapping.size(0)):
        slot = idx_mapping[r]
        got = num_sampled[r] > 0
        token = sampled[r, 0]
        length = total_len[slot]
        hl.store(last_sampled, [slot, 0], token, extra_mask=got)
        new_id = token.to(all_token_ids.dtype)
        hl.store(ids, [slot * max_len + length], new_id, extra_mask=got)
        at = slot * vocab + token
        count = counts[at] + 1
        hl.store(counts, [at], count, extra_mask=got)
        hl.store(total_len, [slot], length + 1, extra_mask=got)
        tokens = query_start_loc[r + 1] - query_start_loc[r] - num_rejected[r]
        num_computed[slot] = num_computed[slot] + tokens
    return num_computed, last_sampled, output_counts, all_token_ids, total_len


class Model(nn.Module):
    def forward(self, *state):
        return post_update(*state)
