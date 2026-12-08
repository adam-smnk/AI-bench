"""Gated activation of GeGLU: gelu(x[..., :d]) * x[..., d:], d = width / 2.

Adapted from vLLM (https://github.com/vllm-project/vllm), Apache-2.0,
Copyright contributors to the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/model_executor/layers/activation.py: GeluAndMul.forward_native
The approximation is the tanh form, as vLLM's Gemma models use it
(GeluAndMul(approximate="tanh")).
"""

import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        d = x.shape[-1] // 2
        return F.gelu(x[..., :d], approximate="tanh") * x[..., d:]
