"""Gated activation of SwiGLU: silu(x[..., :d]) * x[..., d:], d = width / 2.

Adapted from vLLM (https://github.com/vllm-project/vllm), Apache-2.0,
Copyright contributors to the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/model_executor/layers/activation.py: SiluAndMul.forward_native
"""

import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        d = x.shape[-1] // 2
        return F.silu(x[..., :d]) * x[..., d:]
