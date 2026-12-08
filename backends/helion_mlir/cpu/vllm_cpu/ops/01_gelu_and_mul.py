import torch
import torch.nn as nn

from helion_mlir_cpu_utils import vllm_ops


class Model(nn.Module):
    """GeGLU with the exact GELU, as vLLM's CPU op gelu_and_mul."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(*x.shape[:-1], x.shape[-1] // 2, dtype=x.dtype)
        return vllm_ops.activation("gelu_and_mul", out, x)
