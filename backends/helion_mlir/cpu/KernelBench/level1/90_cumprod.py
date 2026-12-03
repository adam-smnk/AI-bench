from helion_mlir_cpu_utils import cumprod, supports_scan
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not supports_scan(x, self.dim):
            return torch.cumprod(x, dim=self.dim)
        return cumprod(x)
