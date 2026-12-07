import torch
import torch.nn as nn

from helion_mlir_cpu_utils import gated_activation
from helion_mlir_cpu_utils import linear


class Model(nn.Module):
    """Gated MLP; the constant weights are packed by the first call and reused."""

    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self._gate_up_cache = None
        self._down_cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, self._gate_up_cache = linear(x, self.gate_up_proj, cache=self._gate_up_cache)
        y = gated_activation(y, torch.nn.functional.silu)
        y, self._down_cache = linear(y, self.down_proj, cache=self._down_cache)
        return y
