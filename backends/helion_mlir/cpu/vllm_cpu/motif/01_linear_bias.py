import torch
import torch.nn as nn

from helion_mlir_cpu_utils import linear


class Model(nn.Module):
    """Linear layer with bias; the constant weight is packed by the first call
    and reused, as vLLM's oneDNN handle is built once."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)
        self._cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, self._cache = linear(x, self.linear, cache=self._cache)
        return y
