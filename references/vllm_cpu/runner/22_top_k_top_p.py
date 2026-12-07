"""Top-k then top-p masks of the logits, in place.

Per row, top-k keeps the logits at least the k-th largest one (all of a tie at
it); k at least the vocab size keeps the row. Top-p then keeps, among those,
every logit whose softmax mass (over the kept logits) strictly above it is less
than p; p 1 keeps them all, and the largest logit always stays. The others
become -inf. On a tie, every logit of it stays or goes together.

Adapted from vLLM's sort-based apply_top_k_top_p_pytorch
(https://github.com/vllm-project/vllm), Apache-2.0, Copyright contributors to
the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/v1/sample/ops/topk_topp_sampler.py: apply_top_k_top_p_pytorch
vLLM's keeps part of a tie at the top-p boundary (a cumulative sum in sort
order); this one decides a tie as a whole, as a threshold does.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, logits, k, p):
        vocab = logits.shape[1]
        sorted_, _ = logits.double().sort(dim=-1)
        kth = sorted_.gather(1, (vocab - k.clamp(1, vocab).long())[:, None])
        keep = logits.double() >= kth
        # Mass strictly above each logit, among the kept ones.
        kept = torch.where(keep, logits.double(), float("-inf"))
        values, order = kept.sort(dim=-1)
        sorted_probs = kept.softmax(dim=-1).gather(1, order)
        suffix = sorted_probs.flip(-1).cumsum(-1).flip(-1)
        suffix = torch.cat([suffix, torch.zeros_like(suffix[:, :1])], dim=-1)
        above = suffix.gather(1, torch.searchsorted(values, logits.double(), right=True))
        keep &= above < p.double()[:, None]
        return logits.masked_fill_(~keep, float("-inf"))
