import torch
import torch.nn as nn

from helion_mlir_cpu_utils import linear


class Model(nn.Module):
    """Linear layer whose constant weight is packed by the first call and reused."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self._cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, self._cache = linear(x, self.linear, cache=self._cache)
        return y
