"""Prefix sums and products along rows on Helion's MLIR backend.

Values accumulate in f64, as torch's CPU scans do, and are rounded once per
output element.
"""

from __future__ import annotations

from typing import Callable

import helion
import helion.language as hl
from helion_mlir_backend import inline_mlir
from helion_mlir_backend import output_pool
import torch
from torch import Tensor

# Elements per step: one register of the f64 values. The f32 output then goes out
# in half cache lines.
_LANES = 8


def _prefix_snippet(
    op: str, unit: float, *, reverse: bool = False, exclusive: bool = False
) -> str:
    """MLIR for the prefix sums or products of a ``[1, 8]`` f64 tile.

    Three steps, each combining every lane with the one 1, 2 and 4 lanes before it
    (after it, if ``reverse``): the scan of the register, and no serial chain. An
    exclusive scan is the scan of the lanes moved by one.
    """
    vector = f"vector<{_LANES}xf64>"
    tile = f"tensor<1x{_LANES}xf64>"
    lines = []

    def moved(value: str, by: int) -> str:
        sources = [lane + by if reverse else lane - by for lane in range(_LANES)]
        picks = [lane if 0 <= lane < _LANES else _LANES for lane in sources]
        name = f"%m{len(lines)}"
        lines.append(
            f"{name} = vector.shuffle {value}, %unit {picks} : {vector}, {vector}"
        )
        return name

    value = moved("%v", 1) if exclusive else "%v"
    for by in (1, 2, 4):
        other = moved(value, by)
        lines.append(f"%p{by} = arith.{op} {value}, {other} : {vector}")
        value = f"%p{by}"
    steps = "\n  ".join(lines)
    return f"""
func.func @prefix(%tile: {tile}) -> {tile} {{
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f64
  %unit = arith.constant dense<{unit}> : {vector}
  %v = vector.transfer_read %tile[%c0, %c0], %pad {{in_bounds = [true]}}
    : {tile}, {vector}
  {steps}
  %empty = tensor.empty() : {tile}
  %out = vector.transfer_write {value}, %empty[%c0, %c0] {{in_bounds = [true]}}
    : {vector}, {tile}
  return %out : {tile}
}}
"""


_SUM = _prefix_snippet("addf", 0.0)
_SUM_REVERSE = _prefix_snippet("addf", 0.0, reverse=True)
_SUM_EXCLUSIVE = _prefix_snippet("addf", 0.0, exclusive=True)
_PROD = _prefix_snippet("mulf", 1.0)


def _sum_lanes(v: Tensor) -> Tensor:
    return v.sum(1)


def _prod_lanes(v: Tensor) -> Tensor:
    return v.prod(1)


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[_LANES, 1]))
def _scan_kernel(
    x: Tensor,
    mask: Tensor | None,
    snippet: hl.constexpr,
    combine: Callable[[Tensor, Tensor], Tensor],
    over_lanes: Callable[[Tensor], Tensor],
    unit: hl.constexpr,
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
                inner = inline_mlir(snippet, [v], v)
                out[tile_b, tile] = combine(carry[:, None], inner).to(x.dtype)
                carry = combine(carry, over_lanes(v))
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
    snippet: str,
    combine: Callable[[Tensor, Tensor], Tensor],
    over_lanes: Callable[[Tensor], Tensor],
    unit: float,
    *,
    reverse: bool = False,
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
    first, step = ((n - 1) // _LANES, -1) if reverse else (0, 1)
    out = _scan_kernel(
        x.contiguous().view(-1, n),
        mask,
        hl.constexpr(snippet),
        combine,
        over_lanes,
        *(hl.constexpr(value) for value in (unit, first, step, _LANES)),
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
    snippet = _SUM
    if reverse:
        snippet = _SUM_REVERSE
    elif exclusive:
        snippet = _SUM_EXCLUSIVE
    return _scan(
        x,
        mask,
        snippet,
        torch.add,
        _sum_lanes,
        0.0,
        reverse=reverse,
    )


def cumprod(x: Tensor) -> Tensor:
    """Prefix products over the last dimension."""
    return _scan(x, None, _PROD, torch.mul, _prod_lanes, 1.0)
