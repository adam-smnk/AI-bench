import torch
import torch.nn as nn

from helion_mlir_cpu_utils import conv_layer


class Model(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2)
        self._cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, self._cache = conv_layer(x, self.conv1, self._cache)
        return out
