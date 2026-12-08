"""Logits of tokens that would complete a bad word set to -inf, in place.

A request has up to max_words words. Word w has the tokens word_offsets[w] to
word_offsets[w + 1] of its row of word_tokens. If the output of the request,
which starts behind the prompt, ends with all tokens of a word but the last,
the last one is banned. idx_mapping holds the state slot of every row. vLLM's
function also looks at draft tokens, which are off here.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, max_words):
        super().__init__()
        self.max_words = max_words

    def forward(
        self,
        logits,
        idx_mapping,
        word_tokens,
        word_offsets,
        num_words,
        all_token_ids,
        prompt_len,
        total_len,
    ):
        slots = idx_mapping[:, None]
        start = word_offsets[idx_mapping, : self.max_words]
        end = word_offsets[idx_mapping, 1 : self.max_words + 1]
        total = total_len[idx_mapping][:, None]
        output_len = total - prompt_len[idx_mapping][:, None]
        prefix = end - start - 1
        used = torch.arange(self.max_words) < num_words[idx_mapping][:, None]
        banned = used & (prefix <= output_len)
        longest = max(torch.where(banned, prefix, 0).flatten().tolist(), default=0)
        for i in range(longest):
            compare = banned & (i < prefix)
            expected = word_tokens[slots, torch.where(compare, start + i, 0)]
            actual = all_token_ids[slots, torch.where(compare, total - prefix + i, 0)]
            banned &= ~compare | (expected == actual)
        row, word = banned.nonzero(as_tuple=True)
        last = word_tokens[idx_mapping[row], end[row, word] - 1]
        logits[row, last] = float("-inf")
        return logits
