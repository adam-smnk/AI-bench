import torch.nn as nn

from helion_mlir_cpu_utils import vllm_state_ops


class Model(nn.Module):
    """As vLLM's CPU op causal_conv1d_fwd_cpu, with bias and SiLU."""

    def forward(self, x, weight, bias, conv_state, starts, slots, has_initial_state):
        rows = x[: int(starts[-1])]
        out = vllm_state_ops.causal_conv1d_fwd(
            rows.t(), weight, bias, conv_state, starts, slots, has_initial_state, True
        )
        return out.t(), conv_state
