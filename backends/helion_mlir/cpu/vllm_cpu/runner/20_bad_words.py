"""Logits of tokens that would complete a bad word set to -inf, in place."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


@helion.kernel(backend="mlir", config=helion.Config())
def apply_bad_words(
    logits: Tensor,
    idx_mapping: Tensor,
    word_tokens: Tensor,
    word_offsets: Tensor,
    num_words: Tensor,
    all_token_ids: Tensor,
    prompt_len: Tensor,
    total_len: Tensor,
    max_words: hl.constexpr,
) -> Tensor:
    words, ids = word_tokens.view(-1), all_token_ids.view(-1)
    for r, w in hl.grid([logits.size(0), max_words]):
        slot = idx_mapping[r]
        first = slot * word_tokens.size(1)
        start, end = word_offsets[slot, w], word_offsets[slot, w + 1]
        prefix = end - start - 1
        total = total_len[slot]
        if (w < num_words[slot]) & (prefix <= total - prompt_len[slot]):
            tail = slot * all_token_ids.size(1) + total - prefix
            differ = hl.zeros([], dtype=torch.int32)
            for i in hl.grid(prefix):
                differ = differ + (words[first + start + i] != ids[tail + i])
            if differ == 0:
                logits[r, words[first + end - 1]] = float("-inf")
    return logits


class Model(nn.Module):
    def __init__(self, max_words):
        super().__init__()
        self.max_words = max_words

    def forward(self, *args):
        return apply_bad_words(*args, self.max_words)
