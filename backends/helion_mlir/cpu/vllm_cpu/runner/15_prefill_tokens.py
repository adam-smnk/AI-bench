"""Input tokens of the requests that still process their prompt, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
from torch import Tensor
import torch.nn as nn


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[256, 1]))
def prefill_tokens(
    input_ids: Tensor,
    next_tokens: Tensor,
    idx_mapping: Tensor,
    query_start_loc: Tensor,
    all_token_ids: Tensor,
    prefill_len: Tensor,
    num_computed: Tensor,
) -> tuple[Tensor, Tensor]:
    ids, max_len = all_token_ids.view(-1), all_token_ids.size(1)
    following, num_slots = next_tokens.view(-1), next_tokens.size(1)
    for r in hl.grid(idx_mapping.size(0)):
        slot = idx_mapping[r]
        computed, prefill = num_computed[slot], prefill_len[slot]
        start, end = query_start_loc[r], query_start_loc[r + 1]
        if computed < prefill:
            for t in hl.tile(start, end):
                input_ids[t] = ids[slot * max_len + computed + t.index - start]
            for a in hl.tile(next_tokens.size(0)):
                ahead = computed + end - start + a.index
                following[a.index * num_slots + slot] = hl.load(
                    ids, [slot * max_len + ahead], extra_mask=ahead < prefill
                )
    return input_ids, next_tokens


class Model(nn.Module):
    def forward(self, *args):
        return prefill_tokens(*args)
