import torch
import torch.nn as nn

from helion_mlir_cpu_utils import depthwise_nd
from helion_mlir_cpu_utils import in_format_of
from helion_mlir_cpu_utils import supports_depthwise


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size_h: int,
        kernel_size_w: int,
        stride_h: int = 1,
        stride_w: int = 1,
        padding_h: int = 0,
        padding_w: int = 0,
        dilation_h: int = 1,
        dilation_w: int = 1,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels,
            in_channels,
            (kernel_size_h, kernel_size_w),
            stride=(stride_h, stride_w),
            padding=(padding_h, padding_w),
            dilation=(dilation_h, dilation_w),
            groups=in_channels,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv2d
        window = (conv.stride, conv.padding, conv.dilation)
        if not supports_depthwise(x, conv.weight, *window):
            return conv(x)
        return in_format_of(x, depthwise_nd(x, conv.weight, conv.bias, *window))
