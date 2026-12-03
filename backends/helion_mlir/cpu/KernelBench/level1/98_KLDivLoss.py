import torch
import torch.nn as nn

from helion_mlir_cpu_utils import pair_sum
from helion_mlir_cpu_utils import supports_pair_sum


def _term(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    entropy = torch.where(t == 0, 0.0, t * torch.log(t))
    return entropy - t * torch.log(p)


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not supports_pair_sum(predictions, targets):
            return torch.nn.functional.kl_div(
                torch.log(predictions), targets, reduction="batchmean"
            )
        return pair_sum(predictions, targets, _term, predictions.shape[0])
