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
    for r in hl.grid(idx_mapping.size(0)):
        slot = idx_mapping[r]
        computed, prefill = num_computed[slot], prefill_len[slot]
        start, end = query_start_loc[r], query_start_loc[r + 1]
        if computed < prefill:
            for t in hl.tile(start, end):
                input_ids[t] = all_token_ids[slot, computed + t.index - start]
            for a in hl.tile(next_tokens.size(0)):
                ahead = computed + end - start + a.index
                next_tokens[a, slot] = hl.load(
                    all_token_ids, [slot, ahead], extra_mask=ahead < prefill
                )
    return input_ids, next_tokens


class Model(nn.Module):
    def forward(self, *args):
        return prefill_tokens(*args)
