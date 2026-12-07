"""Top-k then top-p masks of the logits, in place.

Per row, top-k keeps the logits at least the k-th largest one (all of a tie at
it); k at least the vocab size keeps the row. Top-p then drops, among those,
the logits whose cumulative softmax mass (over the kept logits) in ascending
order is at most 1 - p, all but the largest; with p 1 that drops only
logits whose probability is 0 in f64 (more than about 745 below the
largest), which vLLM's kernel and the Helion kernel keep. The others
become -inf. Of a tie at the top-p boundary, the first ones by position
stay, as in vLLM's kernel.

Adapted from vLLM's sort-based apply_top_k_top_p_pytorch
(https://github.com/vllm-project/vllm), Apache-2.0, Copyright contributors to
the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/v1/sample/ops/topk_topp_sampler.py: apply_top_k_top_p_pytorch
with ties ordered (last position first, so the first ones stay), k at
least the vocab size as no top-k, and the sums in f64.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, logits, k, p):
        vocab = logits.shape[1]
        # Ascending, ties with the last position first.
        logits_sort, logits_idx = logits.double().flip(-1).sort(dim=-1, stable=True)
        logits_idx = vocab - 1 - logits_idx
        kth = logits_sort.gather(1, (vocab - k.clamp(1, vocab).long())[:, None])
        logits_sort.masked_fill_(logits_sort < kth, float("-inf"))
        probs_sum = logits_sort.softmax(dim=-1).cumsum(dim=-1)
        top_p_mask = probs_sum <= 1 - p.double()[:, None]
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, float("-inf"))
        keep = torch.empty_like(top_p_mask).scatter_(
            1, logits_idx, logits_sort != float("-inf")
        )
        return logits.masked_fill_(~keep, float("-inf"))
