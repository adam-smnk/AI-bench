"""Prefix sums and products along rows on Helion's MLIR backend.

Values accumulate in f64, for f32 and bf16 inputs alike, and are rounded once per
output element.

The scan of the lanes of one register is an ``inline_mlir`` snippet: three steps on the
whole vector, where a loop over the lanes is a chain of eight additions (or products) that
each wait for the one before. Helion can't shift the lanes of a tile, and LLVM keeps the
chain. Helion's own code generation doesn't take snippets: other backends, and Helion's
reference mode, run the same scan written with ``hl.associative_scan``.
"""

from __future__ import annotations

import functools
from typing import Callable

import helion
import helion.language as hl
from helion_mlir_backend import inline_mlir
from helion_mlir_backend import output_pool
import torch
from torch import Tensor

# Elements per step: what a 512-bit register holds in f64.
_LANES = 8


@functools.cache
def _snippet(
    op: str, unit: float, *, reverse: bool = False, lanes: int = _LANES
) -> str:
    """The scan of a ``[1, lanes]`` f64 tile by ``op``: steps that each combine every lane
    with the one 1, 2 and 4 lanes before it (after it, if ``reverse``). The unit of a sum
    is -0.0, which changes no element, not even -0.0."""
    vector = f"vector<{lanes}xf64>"
    tile = f"tensor<1x{lanes}xf64>"
    steps = ""
    value = "%v"
    by = 1
    while by < lanes:
        sources = [lane + by if reverse else lane - by for lane in range(lanes)]
        # Past the ends: the first lane of the second operand, the unit.
        picked = [lane if 0 <= lane < lanes else lanes for lane in sources]
        steps += f"""
  %moved{by} = vector.shuffle {value}, %unit {picked} : {vector}, {vector}
  %by{by} = arith.{op} %moved{by}, {value} : {vector}"""
        value = f"%by{by}"
        by *= 2
    return f"""
func.func @scan(%tile: {tile}) -> {tile} {{
  %c0 = arith.constant 0 : index
  %padding = arith.constant 0.0 : f64
  %unit = arith.constant dense<{unit}> : {vector}
  %v = vector.transfer_read %tile[%c0, %c0], %padding {{in_bounds = [true]}}
    : {tile}, {vector}{steps}
  %empty = tensor.empty() : {tile}
  %out = vector.transfer_write {value}, %empty[%c0, %c0] {{in_bounds = [true]}}
    : {vector}, {tile}
  return %out : {tile}
}}
"""


_SUMS = _snippet("addf", -0.0)
_REVERSE_SUMS = _snippet("addf", -0.0, reverse=True)
_PRODUCTS = _snippet("mulf", 1.0)


def _plain_sums(v: Tensor) -> Tensor:
    return hl.associative_scan(torch.add, v, dim=1)


def _plain_reverse_sums(v: Tensor) -> Tensor:
    return hl.associative_scan(torch.add, v, dim=1, reverse=True)


def _plain_products(v: Tensor) -> Tensor:
    return hl.associative_scan(torch.mul, v, dim=1)


def _sum_lanes(v: Tensor) -> Tensor:
    return v.sum(1)


def _prod_lanes(v: Tensor) -> Tensor:
    return v.prod(1)


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1]))
def _scan_kernel(
    x: Tensor,
    mask: Tensor | None,
    snippet: hl.constexpr,
    plain: Callable[[Tensor], Tensor],
    combine: Callable[[Tensor, Tensor], Tensor],
    over_lanes: Callable[[Tensor], Tensor],
    unit: hl.constexpr,
    first: hl.constexpr,
    step: hl.constexpr,
    width: hl.constexpr,
) -> Tensor:
    """Scan of the rows of ``[B, N]`` in steps of ``width`` elements, from step
    ``first`` on in direction ``step`` (1 or -1); ``mask`` is ``[B, N]`` of 0 and 1.
    Past the end of a row, a tile holds zeros, which a reverse sum starts from."""
    b, n = x.shape
    hl.specialize(n)
    out = output_pool.empty_like(x)
    for tile_b in hl.tile(b):
        carry = hl.full([tile_b], unit, dtype=torch.float64)
        for i in hl.grid((n + width - 1) // width):
            begin = max((first + step * i) * width, 0)
            for tile in hl.tile(begin, min(begin + width, n), block_size=width):
                v = x[tile_b, tile].to(torch.float64)
                if mask is not None:
                    v = v * mask[tile_b, tile].to(torch.float64)
                inner = inline_mlir(snippet, [v], v, reference=plain)
                out[tile_b, tile] = combine(carry[:, None], inner).to(x.dtype)
                carry = combine(carry, over_lanes(v))
    return out


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1]))
def _exclusive_sum_kernel(
    x: Tensor, snippet: hl.constexpr, width: hl.constexpr
) -> Tensor:
    """Exclusive sums of the rows of ``[B, N]``. Steps of ``width`` elements store their
    results one column later."""
    b, n = x.shape
    hl.specialize(n)
    out = output_pool.empty_like(x)
    for tile_b in hl.tile(b):
        carry = hl.zeros([tile_b], dtype=torch.float64)
        out[tile_b, 0] = carry.to(x.dtype)
        if n > 1:
            for tile in hl.tile(n - 1, block_size=width):
                v = x[tile_b, tile].to(torch.float64)
                inner = inline_mlir(snippet, [v], v, reference=_plain_sums)
                out[tile_b, tile.index + 1] = (carry[:, None] + inner).to(x.dtype)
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
    snippet: str,
    plain: Callable[[Tensor], Tensor],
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
        hl.constexpr(snippet),
        plain,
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
    if exclusive:
        if mask is not None:
            raise ValueError("cumsum() is either masked or exclusive")
        rows = _rows(x)
        # A step of static size, as a row shorter than a register has.
        width = min(_LANES, max(1, rows.shape[1] - 1))
        snippet = _snippet("addf", -0.0, lanes=width)
        out = _exclusive_sum_kernel(rows, hl.constexpr(snippet), hl.constexpr(width))
        return out.view(x.shape)
    lanes = (_REVERSE_SUMS, _plain_reverse_sums) if reverse else (_SUMS, _plain_sums)
    return _scan(x, mask, *lanes, torch.add, _sum_lanes, 0.0, reverse=reverse)


def cumprod(x: Tensor) -> Tensor:
    """Prefix products over the last dimension."""
    return _scan(x, None, _PRODUCTS, _plain_products, torch.mul, _prod_lanes, 1.0)
