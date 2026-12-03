import torch
import torch.nn as nn

from helion_mlir_cpu_utils import cumprod
from helion_mlir_cpu_utils import supports_scan


class Model(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not supports_scan(x, self.dim):
            return torch.cumprod(x, dim=self.dim)
        return cumprod(x)
