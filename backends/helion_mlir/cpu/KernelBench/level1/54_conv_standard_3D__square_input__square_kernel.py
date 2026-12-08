import torch
import torch.nn as nn

from helion_mlir_cpu_utils import conv_layer


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.conv3d = nn.Conv3d(
            in_channels,
            out_channels,
            (kernel_size, kernel_size, kernel_size),
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self._cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, self._cache = conv_layer(x, self.conv3d, self._cache)
        return out
