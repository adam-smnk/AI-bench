"""Gated activation with the exact (erf) GELU: gelu(x[..., :d]) * x[..., d:],
d = width / 2. vLLM's CPU op gelu_and_mul (csrc/cpu/activation.cpp).

Adapted from vLLM (https://github.com/vllm-project/vllm), Apache-2.0,
Copyright contributors to the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/model_executor/layers/activation.py: GeluAndMul.forward_native
  (approximate="none", the default; motif/06_gelu_and_mul is the tanh form)
"""

import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        d = x.shape[-1] // 2
        return F.gelu(x[..., :d]) * x[..., d:]
