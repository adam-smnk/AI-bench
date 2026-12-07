import torch
import torch.nn as nn

from helion_mlir_cpu_utils import gated_activation


class Model(nn.Module):
    """SwiGLU: one half of the columns gates the other."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gated_activation(x, torch.nn.functional.silu)
