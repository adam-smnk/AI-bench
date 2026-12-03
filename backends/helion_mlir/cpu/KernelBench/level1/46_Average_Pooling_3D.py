import torch
import torch.nn as nn

from helion_mlir_cpu_utils import avg_pool_nd
from helion_mlir_cpu_utils import in_format_of
from helion_mlir_cpu_utils import supports_pooling


class Model(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(kernel_size, stride, padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pool = self.avg_pool
        window = (pool.kernel_size, pool.stride, pool.padding)
        if not supports_pooling(x, 3, *window):
            return pool(x)
        return in_format_of(x, avg_pool_nd(x, 3, *window))
