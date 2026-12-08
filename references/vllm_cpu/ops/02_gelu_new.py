"""GELU of GPT-2 ("gelu_new"): 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))).
vLLM's CPU op gelu_new (csrc/cpu/activation.cpp).

Adapted from vLLM (https://github.com/vllm-project/vllm), Apache-2.0,
Copyright contributors to the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/model_executor/layers/activation.py: NewGELU.forward_native
"""

import math

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        c = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
