import torch
import torch.nn as nn

from helion_mlir_cpu_utils import depthwise_nd
from helion_mlir_cpu_utils import in_format_of
from helion_mlir_cpu_utils import supports_depthwise


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=(kernel_size, 1),
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv2d
        window = (conv.stride, conv.padding, conv.dilation)
        if not supports_depthwise(x, conv.weight, *window):
            return conv(x)
        return in_format_of(x, depthwise_nd(x, conv.weight, conv.bias, *window))
