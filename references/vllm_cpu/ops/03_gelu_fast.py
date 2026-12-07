"""Fast GELU: 0.5 x (1 + tanh(0.7978845608 x (1 + 0.044715 x^2))).
vLLM's CPU op gelu_fast (csrc/cpu/activation.cpp).

Adapted from vLLM (https://github.com/vllm-project/vllm), Apache-2.0,
Copyright contributors to the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/model_executor/layers/activation.py: FastGELU.forward_native
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(x * 0.7978845608 * (1.0 + 0.044715 * x * x)))
