import torch.nn as nn

from helion_mlir_cpu_utils import vllm_ops


class Model(nn.Module):
    """As vLLM's CPU op fused_gdn_gating_cpu."""

    def forward(self, A_log, a, b, dt_bias):
        return vllm_ops.fused_gdn_gating(A_log, a, b, dt_bias)
