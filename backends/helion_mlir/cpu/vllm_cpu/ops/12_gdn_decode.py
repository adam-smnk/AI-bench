import torch
import torch.nn as nn

from helion_mlir_cpu_utils import vllm_state_ops


class Model(nn.Module):
    """As vLLM's CPU op fused_sigmoid_gating_delta_rule_update_cpu, with the
    L2 norm of q and k."""

    def forward(self, q, k, v, a, b, A_log, dt_bias, state, indices):
        cu = torch.arange(indices.numel() + 1, dtype=torch.int32)
        out = vllm_state_ops.fused_sigmoid_gating_delta_rule_update(
            A_log, dt_bias, q, k, v, a, b, state, indices, cu, True
        )
        return out, state
