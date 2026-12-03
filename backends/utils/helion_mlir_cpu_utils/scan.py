"""Prefix sums and products along rows on Helion's MLIR backend.

Values accumulate in f64, as torch's CPU scans do, and are rounded once per
output element.
"""

from __future__ import annotations

from typing import Callable

import helion
import helion.language as hl
from helion_mlir_backend import output_pool
import torch
from torch import Tensor


# One row per tile: rows are independent, and each is one stream in memory.
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1]))
def _scan_kernel(
    x: Tensor,
    mask: Tensor | None,
    combine: Callable[[Tensor, Tensor], Tensor],
    unit: hl.constexpr,
    first: hl.constexpr,
    step: hl.constexpr,
    exclusive: hl.constexpr,
) -> Tensor:
    """Scan of the rows of ``[B, N]`` from column ``first`` on in steps of
    ``step`` (1 or -1); ``mask`` is ``[B, N]`` of 0 and 1."""
    b, n = x.shape
    hl.specialize(n)
    out = output_pool.empty_like(x)
    for tile_b in hl.tile(b):
        carry = hl.full([tile_b], unit, dtype=torch.float64)
        for i in hl.grid(n):
            j = first + step * i
            v = x[tile_b, j].to(torch.float64)
            if mask is not None:
                v = v * mask[tile_b, j].to(torch.float64)
            if exclusive:
                out[tile_b, j] = carry.to(x.dtype)
            carry = combine(carry, v)
            if not exclusive:
                out[tile_b, j] = carry.to(x.dtype)
    return out


def supports_scan(x: Tensor, dim: int) -> bool:
    """Whether :func:`cumsum` and :func:`cumprod` can scan ``x`` over ``dim``: a
    non-empty f32 or bf16 CPU tensor over its last dimension."""
    return (
        x.device.type == "cpu"
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.numel() > 0
        and x.dim() > 0
        and dim in (-1, x.dim() - 1)
    )


def _scan(
    x: Tensor,
    mask: Tensor | None,
    combine: Callable[[Tensor, Tensor], Tensor],
    unit: float,
    *,
    reverse: bool = False,
    exclusive: bool = False,
) -> Tensor:
    if not supports_scan(x, -1):
        raise ValueError(
            f"scans take a non-empty f32 or bf16 CPU tensor, got {tuple(x.shape)} "
            f"{x.dtype} on {x.device}"
        )
    n = x.shape[-1]
    if mask is not None:
        if mask.shape != x.shape or mask.dtype != torch.bool:
            raise ValueError(
                f"the mask must be boolean and shaped {tuple(x.shape)}, got "
                f"{tuple(mask.shape)} {mask.dtype}"
            )
        # Its bytes are 0 and 1.
        mask = mask.contiguous().view(-1, n).view(torch.int8)
    out = _scan_kernel(
        x.contiguous().view(-1, n),
        mask,
        combine,
        hl.constexpr(unit),
        hl.constexpr(n - 1 if reverse else 0),
        hl.constexpr(-1 if reverse else 1),
        hl.constexpr(exclusive),
    )
    return out.view(x.shape)


def cumsum(
    x: Tensor,
    mask: Tensor | None = None,
    *,
    reverse: bool = False,
    exclusive: bool = False,
) -> Tensor:
    """Prefix sums over the last dimension, of ``x * mask`` with a boolean
    ``mask``. ``reverse`` sums from the end; ``exclusive`` leaves out the element
    itself."""
    return _scan(x, mask, torch.add, 0.0, reverse=reverse, exclusive=exclusive)


def cumprod(x: Tensor) -> Tensor:
    """Prefix products over the last dimension."""
    return _scan(x, None, torch.mul, 1.0)
