"""Gated MLP of a decoder layer: gate+up linear, SwiGLU, down linear.

y = down(silu(gate(x)) * up(x)), with gate and up as one linear layer of
width 2 * intermediate, split in halves as vLLM's SiluAndMul does.
The activation is adapted from vLLM (https://github.com/vllm-project/vllm),
Apache-2.0, Copyright contributors to the vLLM project; see NOTICE and
LICENSE-vllm:
  vllm/model_executor/layers/activation.py: SiluAndMul.forward_native
"""

import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        d = gate_up.shape[-1] // 2
        return self.down_proj(F.silu(gate_up[..., :d]) * gate_up[..., d:])
