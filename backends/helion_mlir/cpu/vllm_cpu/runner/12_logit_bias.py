"""Allowed tokens, logit bias and minimum length of every request, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
from torch import Tensor
import torch.nn as nn


# One program per row. The chunk is only that of the fill with -inf.
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1024, 16, 16]))
def apply_logit_bias(
    logits: Tensor,
    idx_mapping: Tensor,
    pos: Tensor,
    num_allowed: Tensor,
    allowed_ids: Tensor,
    num_bias: Tensor,
    bias_ids: Tensor,
    bias: Tensor,
    min_lens: Tensor,
    num_stop: Tensor,
    stop_ids: Tensor,
) -> Tensor:
    rows, vocab = logits.shape
    for r in hl.grid(rows):
        slot = idx_mapping[r]
        num = num_allowed[slot]
        if num > 0:
            token = allowed_ids[slot, :]
            kept = logits[r, token]
            for v in hl.tile(vocab):
                logits[r, v] = hl.full([v], float("-inf"), dtype=logits.dtype)
            used = hl.arange(allowed_ids.size(1)) < num
            hl.store(logits, [r, token], kept, extra_mask=used)
        for i in hl.tile(bias_ids.size(1)):
            token = bias_ids[slot, i]
            biased = logits[r, token] + bias[slot, i]
            hl.store(logits, [r, token], biased, extra_mask=i.index < num_bias[slot])
        early = pos[r] + 1 < min_lens[slot]
        for i in hl.tile(stop_ids.size(1)):
            masked = hl.full([i], float("-inf"), dtype=logits.dtype)
            used = (i.index < num_stop[slot]) & early
            hl.store(logits, [r, stop_ids[slot, i]], masked, extra_mask=used)
    return logits


class Model(nn.Module):
    def forward(self, *state):
        return apply_logit_bias(*state)
