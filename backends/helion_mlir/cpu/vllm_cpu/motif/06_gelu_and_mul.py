import math

import torch
import torch.nn as nn

from helion_mlir_cpu_utils import gated_activation

_SCALE = math.sqrt(2.0 / math.pi)


def _gelu_tanh(v: torch.Tensor) -> torch.Tensor:
    return 0.5 * v * (1.0 + torch.tanh(_SCALE * (v + 0.044715 * v * v * v)))


class Model(nn.Module):
    """GeGLU: one half of the columns gates the other."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gated_activation(x, _gelu_tanh)
