"""One decode step of a depthwise causal conv with bias and SiLU: row b
convolves conv_state[indices[b]] ([dim, width - 1]) and x[b], then shifts x[b]
into that state, in place. vLLM's CPU ops causal_conv1d_update_cpu and
causal_conv1d_update_cpu_vec.

Adapted from vLLM (https://github.com/vllm-project/vllm), Apache-2.0,
Copyright contributors to the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/model_executor/layers/mamba/ops/cpu/causal_conv1d.py: causal_conv1d_update_torch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, conv_state, weight, bias, indices):
        rows = indices.long()
        state = conv_state[rows]
        window = torch.cat([state, x.unsqueeze(-1)], dim=-1)
        conv_state[rows] = window[..., 1:]
        out = F.conv1d(window, weight.unsqueeze(1), bias, groups=x.size(1))[..., -1]
        return F.silu(out), conv_state
