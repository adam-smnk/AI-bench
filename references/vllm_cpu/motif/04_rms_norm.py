"""Root-mean-square normalization over the last dim with a weight.

Adapted from vLLM (https://github.com/vllm-project/vllm), Apache-2.0,
Copyright contributors to the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/ir/ops/layernorm.py: rms_norm
  vllm/model_executor/layers/layernorm.py: GemmaRMSNorm.forward_native
The function is wrapped in a module that owns the weight.

The input is cast to f32 for the sum of squares and the scaling; the result
is cast to the weight's dtype before the multiplication by the weight. The
epsilon is added to the mean of squares, inside the square root. The Gemma
form multiplies by (1 + w), with the weight cast to f32 first, so the whole
multiplication is in f32.
"""

import torch
import torch.nn as nn


def rms_norm(x, weight, epsilon):
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + epsilon)
    x = x.to(weight.dtype) * weight
    return x.to(orig_dtype)


class Model(nn.Module):
    def __init__(self, hidden_size, eps, gemma=False):
        super().__init__()
        self.eps = eps
        self.gemma = bool(gemma)
        self.weight = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x):
        weight = self.weight.float() + 1.0 if self.gemma else self.weight
        return rms_norm(x, weight, self.eps)
