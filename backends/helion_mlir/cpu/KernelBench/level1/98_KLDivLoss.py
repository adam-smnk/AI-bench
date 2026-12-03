import math

import torch
import torch.nn as nn

from helion_mlir_cpu_utils import pair_sum
from helion_mlir_cpu_utils import supports_pair_sum

# The smallest normal f32, 2**24 and its logarithm.
_MIN_NORMAL = 2.0**-126
_SCALE = 2.0**24
_LOG_SCALE = math.log(_SCALE)


def _log(p: torch.Tensor) -> torch.Tensor:
    """``log`` of an f32 tile that may hold denormals, as a softmax's output does:
    MLIR's vector approximation takes them all for the smallest normal number."""
    small = p < _MIN_NORMAL
    scaled = torch.where(small, p * _SCALE, p)
    return torch.log(scaled) - torch.where(small, _LOG_SCALE, 0.0)


def _term(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    # A denormal target contributes nothing at f32's precision, whatever its log.
    entropy = torch.where(t == 0, 0.0, t * torch.log(t))
    return entropy - t * _log(p)


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not supports_pair_sum(predictions, targets):
            return torch.nn.functional.kl_div(
                torch.log(predictions), targets, reduction="batchmean"
            )
        batch = predictions.shape[0] if predictions.dim() else 1
        return pair_sum(predictions, targets, _term, batch)
