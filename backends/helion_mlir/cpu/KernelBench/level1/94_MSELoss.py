import torch
import torch.nn as nn

from helion_mlir_cpu_utils import pair_sum
from helion_mlir_cpu_utils import supports_pair_sum


def _term(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    d = p - t
    return d * d


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not supports_pair_sum(predictions, targets):
            return torch.mean((predictions - targets) ** 2)
        return pair_sum(predictions, targets, _term, predictions.numel())
