from helion_mlir_cpu_utils import cumsum, supports_scan
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not supports_scan(x, self.dim):
            return torch.cumsum(x.flip(self.dim), dim=self.dim).flip(self.dim)
        return cumsum(x, reverse=True)
