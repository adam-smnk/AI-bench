"""Top-k then top-p masks of f32 logits, in place: vLLM's sampler op as a
Helion kernel (helion_mlir_cpu_utils.vllm_topk_topp)."""

import torch.nn as nn

from helion_mlir_cpu_utils.vllm_topk_topp import apply_top_k_top_p


class Model(nn.Module):
    def forward(self, logits, k, p):
        return apply_top_k_top_p(logits, k, p)
