import torch
import torch.nn as nn

from helion_mlir_cpu_utils import in_format_of
from helion_mlir_cpu_utils import max_pool_nd
from helion_mlir_cpu_utils import supports_pooling


class Model(nn.Module):
    def __init__(
        self,
        kernel_size: int,
        stride: int = None,
        padding: int = 0,
        dilation: int = 1,
        return_indices: bool = False,
        ceil_mode: bool = False,
    ):
        super().__init__()
        self.maxpool = nn.MaxPool3d(
            kernel_size, stride, padding, dilation, return_indices, ceil_mode
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pool = self.maxpool
        window = (pool.kernel_size, pool.stride, pool.padding, pool.dilation)
        if pool.return_indices or pool.ceil_mode or not supports_pooling(x, 3, *window):
            return pool(x)
        return in_format_of(x, max_pool_nd(x, 3, *window))
