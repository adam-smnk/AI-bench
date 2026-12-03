import torch
import torch.nn as nn

from helion_mlir_cpu_utils import conv_transposed


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        groups: int = 1,
        bias: bool = False,
    ):
        super(Model, self).__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
        )
        self._cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, self._cache = conv_transposed(x, self.conv1d_transpose, self._cache)
        return out
