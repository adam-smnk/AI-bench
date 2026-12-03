"""Numbers of sampled and of rejected tokens of every request.

A request whose prompt isn't processed completely (chunked prefill) samples
nothing and rejects nothing. num_sampled is overwritten. idx_mapping holds the
state slot of every request; the logits of request i are the rows
cu_num_logits[i] to cu_num_logits[i + 1].
"""

import torch.nn as nn


class Model(nn.Module):
    def forward(self, num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len):
        prefilling = seq_lens < prefill_len[idx_mapping]
        num_sampled.masked_fill_(prefilling, 0)
        num_rejected = cu_num_logits.diff() - num_sampled
        num_rejected.masked_fill_(prefilling, 0)
        return num_sampled, num_rejected
