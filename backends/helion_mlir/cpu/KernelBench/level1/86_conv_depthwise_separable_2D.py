import torch
import torch.nn as nn

from helion_mlir_cpu_utils import bmm
from helion_mlir_cpu_utils import depthwise_nd
from helion_mlir_cpu_utils import supports_depthwise


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv, pointwise = self.depthwise, self.pointwise
        window = (conv.stride, conv.padding, conv.dilation)
        if not supports_depthwise(x, conv.weight, *window):
            return pointwise(conv(x))
        y = depthwise_nd(x, conv.weight, conv.bias, *window)
        n, c, h, w = y.shape
        weight = pointwise.weight.detach().view(1, -1, c).expand(n, -1, -1)
        out = bmm(weight.contiguous(), y.view(n, c, h * w)).view(n, -1, h, w)
        if pointwise.bias is not None:
            out = out + pointwise.bias.view(-1, 1, 1)
        # As torch: a channels-last input gives a channels-last output.
        if x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous():
            out = out.contiguous(memory_format=torch.channels_last)
        return out
