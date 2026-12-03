import torch
import torch.nn as nn

from helion_mlir_cpu_utils import reduce_dim
from helion_mlir_cpu_utils import supports_reduce_dim


class Model(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not supports_reduce_dim(x, self.dim):
            return torch.argmax(x, dim=self.dim)
        return reduce_dim(x, self.dim, "argmax")
