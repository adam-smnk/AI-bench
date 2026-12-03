import torch
import torch.nn as nn

from helion_mlir_cpu_utils import pair_sum
from helion_mlir_cpu_utils import supports_pair_sum


def _term(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    d = torch.abs(p - t)
    return torch.where(d < 1.0, 0.5 * d * d, d - 0.5)


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not supports_pair_sum(predictions, targets):
            return torch.nn.functional.smooth_l1_loss(predictions, targets)
        return pair_sum(predictions, targets, _term, predictions.numel())
