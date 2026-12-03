"""Residual add fused with a weighted RMS normalization of the last dim.

Adapted from vLLM (https://github.com/vllm-project/vllm), Apache-2.0,
Copyright contributors to the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/ir/ops/layernorm.py: fused_add_rms_norm
  vllm/model_executor/layers/layernorm.py: GemmaRMSNorm.forward_native
The function is wrapped in a module that owns the weight, and returns the
new residual instead of updating its argument.

The sum is formed in f32 and rounded to the input dtype to give the new
residual; the normalization takes the unrounded f32 sum. Outputs: the
normalized sum and the new residual.
"""

import torch
import torch.nn as nn


def fused_add_rms_norm(x, x_residual, weight, epsilon):
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    x = x + x_residual.to(torch.float32)
    x_residual = x.to(orig_dtype)

    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + epsilon)
    x = x.to(weight.dtype) * weight
    return x.to(orig_dtype), x_residual


class Model(nn.Module):
    def __init__(self, hidden_size, eps, gemma=False):
        super().__init__()
        self.eps = eps
        self.gemma = bool(gemma)
        self.weight = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x, residual):
        weight = self.weight.float() + 1.0 if self.gemma else self.weight
        return fused_add_rms_norm(x, residual, weight, self.eps)
