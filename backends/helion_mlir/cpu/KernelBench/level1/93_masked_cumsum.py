import torch
import torch.nn as nn

from helion_mlir_cpu_utils import cumsum
from helion_mlir_cpu_utils import supports_scan


class Model(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        same = mask.dtype == torch.bool and mask.shape == x.shape
        if not same or not supports_scan(x, self.dim):
            return torch.cumsum(x * mask, dim=self.dim)
        return cumsum(x, mask)
