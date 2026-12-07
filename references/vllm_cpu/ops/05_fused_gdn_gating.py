"""Gating of Gated DeltaNet: g = -exp(A_log) softplus(a + dt_bias) in f32 and
beta = sigmoid(b) in b's dtype, both [1, tokens, heads]. vLLM's CPU op
fused_gdn_gating_cpu (csrc/cpu/sgl-kernels).

Adapted from vLLM (https://github.com/vllm-project/vllm), Apache-2.0,
Copyright contributors to the vLLM project; see NOTICE and LICENSE-vllm:
  tests/kernels/mamba/cpu/test_cpu_gdn_ops.py: ref_gdn_gating
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A_log, a, b, dt_bias):
        x = a.float() + dt_bias.float()
        g = -torch.exp(A_log.float()) * F.softplus(x, beta=1.0, threshold=20.0)
        beta = torch.sigmoid(b.float()).to(b.dtype)
        return g.unsqueeze(0), beta.unsqueeze(0)
