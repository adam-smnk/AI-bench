import torch
import torch.nn as nn

from helion_mlir_cpu_utils import cumsum
from helion_mlir_cpu_utils import supports_scan


class Model(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not supports_scan(x, self.dim):
            head = x.narrow(self.dim, 0, x.size(self.dim) - 1)
            first = torch.zeros_like(x.narrow(self.dim, 0, 1))
            return torch.cat((first, torch.cumsum(head, self.dim)), dim=self.dim)
        return cumsum(x, exclusive=True)
