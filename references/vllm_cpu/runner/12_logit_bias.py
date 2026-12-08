"""Allowed tokens, logit bias and minimum length of every request, in place.

A request with a list of allowed tokens keeps only their logits; the others
become -inf. Then the biases are added to the logits of their tokens. A request
that would end below its minimum length can't sample a stop token: their logits
become -inf. idx_mapping holds the state slot of every row, pos the position
of its last token.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(
        self,
        logits,
        idx_mapping,
        pos,
        num_allowed,
        allowed_ids,
        num_bias,
        bias_ids,
        bias,
        min_lens,
        num_stop,
        stop_ids,
    ):
        def pairs(num, ids):
            """Row and slot entry of every used id."""
            cols = torch.arange(ids.shape[1], device=ids.device)
            return torch.nonzero(cols < num[:, None], as_tuple=True)

        num = num_allowed[idx_mapping]
        row, col = pairs(num, allowed_ids)
        token = allowed_ids[idx_mapping[row], col]
        kept = logits[row, token]
        logits[num > 0] = float("-inf")
        logits[row, token] = kept

        row, col = pairs(num_bias[idx_mapping], bias_ids)
        slot = idx_mapping[row]
        logits[row, bias_ids[slot, col]] += bias[slot, col]

        early = pos + 1 < min_lens[idx_mapping]
        row, col = pairs(num_stop[idx_mapping] * early, stop_ids)
        logits[row, stop_ids[idx_mapping[row], col]] = float("-inf")
        return logits
