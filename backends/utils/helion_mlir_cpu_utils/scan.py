"""Prefix sums and products along rows on Helion's MLIR backend.

Values accumulate in f64, for f32 and bf16 inputs alike, and are rounded once per
output element.
"""

from __future__ import annotations

from typing import Callable

import helion
import helion.language as hl
from helion_mlir_backend import output_pool
import torch
from torch import Tensor

# Elements per step: what a 512-bit register holds in f64.
_LANES = 8


def _sum_lanes(v: Tensor) -> Tensor:
    return v.sum(1)


def _prod_lanes(v: Tensor) -> Tensor:
    return v.prod(1)


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[_LANES, 1]))
def _scan_kernel(
    x: Tensor,
    mask: Tensor | None,
    combine: Callable[[Tensor, Tensor], Tensor],
    over_lanes: Callable[[Tensor], Tensor],
    unit: hl.constexpr,
    reverse: hl.constexpr,
    first: hl.constexpr,
    step: hl.constexpr,
    width: hl.constexpr,
) -> Tensor:
    """Scan of the rows of ``[B, N]`` in steps of ``width`` elements, from step
    ``first`` on in direction ``step`` (1 or -1); ``mask`` is ``[B, N]`` of 0 and 1."""
    b, n = x.shape
    hl.specialize(n)
    lanes = hl.register_block_size(width)
    out = output_pool.empty_like(x)
    for tile_b in hl.tile(b):
        carry = hl.full([tile_b], unit, dtype=torch.float64)
        for i in hl.grid((n + width - 1) // width):
            begin = max((first + step * i) * width, 0)
            for tile in hl.tile(begin, min(begin + width, n), block_size=lanes):
                v = x[tile_b, tile].to(torch.float64)
                if mask is not None:
                    v = v * mask[tile_b, tile].to(torch.float64)
                inner = hl.associative_scan(combine, v, dim=1, reverse=reverse)
                out[tile_b, tile] = combine(carry[:, None], inner).to(x.dtype)
                carry = combine(carry, over_lanes(v))
    return out


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[_LANES, 1]))
def _exclusive_sum_kernel(x: Tensor, width: hl.constexpr, head: hl.constexpr) -> Tensor:
    """Exclusive sums of the rows of ``[B, N]``. Steps of ``width`` elements store their
    results one column later; the first ``head`` results are made one by one, so that
    the stores are the aligned side."""
    b, n = x.shape
    hl.specialize(n)
    lanes = hl.register_block_size(width)
    out = output_pool.empty_like(x)
    for tile_b in hl.tile(b):
        carry = hl.zeros([tile_b], dtype=torch.float64)
        out[tile_b, 0] = carry.to(x.dtype)
        for i in hl.grid(1, head):
            carry = carry + x[tile_b, i - 1].to(torch.float64)
            out[tile_b, i] = carry.to(x.dtype)
        if head < n:
            for tile in hl.tile(head - 1, n - 1, block_size=lanes):
                v = x[tile_b, tile].to(torch.float64)
                inner = torch.cumsum(v, dim=1)
                result = (carry[:, None] + inner).to(x.dtype)
                out[tile_b, tile.index + 1] = result
                carry = carry + v.sum(1)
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


def _rows(x: Tensor) -> Tensor:
    """``x`` as ``[B, N]``, checked."""
    if not supports_scan(x, -1):
        raise ValueError(
            f"scans take a non-empty f32 or bf16 CPU tensor, got {tuple(x.shape)} "
            f"{x.dtype} on {x.device}"
        )
    return x.contiguous().view(-1, x.shape[-1])


def _scan(
    x: Tensor,
    mask: Tensor | None,
    combine: Callable[[Tensor, Tensor], Tensor],
    over_lanes: Callable[[Tensor], Tensor],
    unit: float,
    *,
    reverse: bool = False,
) -> Tensor:
    rows = _rows(x)
    n = rows.shape[1]
    if mask is not None:
        if mask.shape != x.shape or mask.dtype != torch.bool:
            raise ValueError(
                f"the mask must be boolean and shaped {tuple(x.shape)}, got "
                f"{tuple(mask.shape)} {mask.dtype}"
            )
        # Its bytes are 0 and 1.
        mask = mask.contiguous().view(-1, n).view(torch.int8)
    first, step = ((n - 1) // _LANES, -1) if reverse else (0, 1)
    out = _scan_kernel(
        rows,
        mask,
        combine,
        over_lanes,
        *(hl.constexpr(value) for value in (unit, reverse, first, step, _LANES)),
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
    if reverse and exclusive:
        raise ValueError("cumsum() is either reverse or exclusive")
    if exclusive:
        if mask is not None:
            raise ValueError("cumsum() is either masked or exclusive")
        rows = _rows(x)
        head = min(_LANES, rows.shape[1])
        return _exclusive_sum_kernel(
            rows, hl.constexpr(_LANES), hl.constexpr(head)
        ).view(x.shape)
    return _scan(x, mask, torch.add, _sum_lanes, 0.0, reverse=reverse)


def cumprod(x: Tensor) -> Tensor:
    """Prefix products over the last dimension."""
    return _scan(x, None, torch.mul, _prod_lanes, 1.0)
