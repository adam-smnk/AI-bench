"""Prefill of a depthwise causal conv with bias and SiLU over the sequences
of a step: sequence s is x[starts[s]:starts[s + 1]], convolved after
conv_state[slots[s]] if has_initial_state[s], else after zeros; its last
width - 1 inputs become that state, in place. The output covers the
sequences' rows, x[:starts[-1]]. vLLM's CPU op causal_conv1d_fwd_cpu.

Adapted from vLLM (https://github.com/vllm-project/vllm), Apache-2.0,
Copyright contributors to the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/model_executor/layers/mamba/ops/cpu/causal_conv1d.py: causal_conv1d_fn_cpu
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, weight, bias, conv_state, starts, slots, has_initial_state):
        width = weight.size(1)
        out = torch.empty_like(x[: int(starts[-1])])
        for s in range(slots.numel()):
            a, b, slot = int(starts[s]), int(starts[s + 1]), int(slots[s])
            before = conv_state[slot]
            if not has_initial_state[s]:
                before = torch.zeros_like(before)
            seq = torch.cat([before, x[a:b].t()], dim=1)
            if b > a:
                y = F.conv1d(
                    seq.unsqueeze(0), weight.unsqueeze(1), bias, groups=x.size(1)
                )
                out[a:b] = F.silu(y[0]).t()
            conv_state[slot] = seq[:, -(width - 1) :]
        return out, conv_state
