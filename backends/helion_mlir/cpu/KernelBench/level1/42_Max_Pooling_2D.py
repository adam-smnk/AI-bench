import torch
import torch.nn as nn

from helion_mlir_cpu_utils import in_format_of
from helion_mlir_cpu_utils import max_pool_nd
from helion_mlir_cpu_utils import supports_pooling


class Model(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size, stride, padding, dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pool = self.maxpool
        window = (pool.kernel_size, pool.stride, pool.padding, pool.dilation)
        if not supports_pooling(x, 2, *window):
            return pool(x)
        return in_format_of(x, max_pool_nd(x, 2, *window))
