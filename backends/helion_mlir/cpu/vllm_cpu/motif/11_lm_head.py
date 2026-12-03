import torch
import torch.nn as nn

from helion_mlir_cpu_utils import linear


class Model(nn.Module):
    """Language model head; the constant weight is packed by the first call."""

    def __init__(self, hidden_size, vocab_size):
        super().__init__()
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self._cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, self._cache = linear(x, self.lm_head, cache=self._cache)
        return y
