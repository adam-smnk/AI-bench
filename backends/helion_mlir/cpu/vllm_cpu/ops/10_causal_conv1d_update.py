import torch.nn as nn

from helion_mlir_cpu_utils import vllm_state_ops


class Model(nn.Module):
    """As vLLM's CPU op causal_conv1d_update_cpu, with bias and SiLU."""

    def forward(self, x, conv_state, weight, bias, indices):
        out = vllm_state_ops.causal_conv1d_update(
            x, conv_state, weight, bias, True, indices
        )
        return out, conv_state
