"""Token after every prompt position of a step."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


# The number of tokens changes from step to step.
@helion.kernel(
    backend="mlir", static_shapes=False, config=helion.Config(block_sizes=[256])
)
def prompt_token_ids(
    num_tokens: int,
    query_start_loc: Tensor,
    idx_mapping: Tensor,
    num_computed: Tensor,
    all_token_ids: Tensor,
) -> Tensor:
    out = torch.empty([num_tokens], dtype=torch.int64, device=idx_mapping.device)
    ids, max_len = all_token_ids.view(-1), all_token_ids.size(1)
    for r in hl.grid(idx_mapping.size(0)):
        slot = idx_mapping[r]
        start = query_start_loc[r]
        first = num_computed[slot] + 1
        for t in hl.tile(start, query_start_loc[r + 1]):
            out[t] = ids[slot * max_len + first + t.index - start].to(torch.int64)
    return out


class Model(nn.Module):
    def forward(self, query_start_loc, idx_mapping, num_computed, all_token_ids):
        return prompt_token_ids(
            int(query_start_loc[-1]),
            query_start_loc,
            idx_mapping,
            num_computed,
            all_token_ids,
        )
