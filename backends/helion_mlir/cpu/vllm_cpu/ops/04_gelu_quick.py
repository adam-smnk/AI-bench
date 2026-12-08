import torch
import torch.nn as nn

from helion_mlir_cpu_utils import vllm_ops


class Model(nn.Module):
    """As vLLM's CPU op gelu_quick."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return vllm_ops.activation("gelu_quick", torch.empty_like(x), x)
