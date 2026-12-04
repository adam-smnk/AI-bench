"""Rows of the logits to sample from, and the input tokens of decode requests."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


# At most a few hundred requests: one tile holds them all.
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[256]))
def combine_tokens(
    input_ids: Tensor,
    idx_mapping: Tensor,
    last_sampled: Tensor,
    query_start_loc: Tensor,
    seq_lens: Tensor,
    prefill_len: Tensor,
) -> tuple[Tensor, Tensor]:
    rows = idx_mapping.size(0)
    logits_indices = torch.empty([rows], dtype=torch.int64, device=input_ids.device)
    for r in hl.tile(rows):
        slot = idx_mapping[r]
        last = query_start_loc[r.index + 1] - 1
        logits_indices[r] = last.to(torch.int64)
        token = last_sampled[slot, 0].to(input_ids.dtype)
        decode = seq_lens[r] > prefill_len[slot]
        hl.store(input_ids, [last], token, extra_mask=decode)
    return logits_indices, input_ids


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
        return combine_tokens(
            input_ids, idx_mapping, last_sampled, query_start_loc, seq_lens, prefill_len
        )
