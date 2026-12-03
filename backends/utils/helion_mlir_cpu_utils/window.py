"""Padding and shared rules of the kernels that slide a window over ``[N, C, *S]``."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING

import helion.language as hl
import helion_mlir_backend  # noqa: F401
from helion_mlir_backend import output_pool
import torch
from torch import Tensor

from .kernels import per_config

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence


@per_config(backend="mlir")
def _pad_kernel(
    x: Tensor,
    low_d: hl.constexpr,
    low_h: hl.constexpr,
    low_w: hl.constexpr,
    od: hl.constexpr,
    oh: hl.constexpr,
    ow: hl.constexpr,
    value: hl.constexpr,
) -> Tensor:
    """``x`` ``[P, D, H, W]`` inside ``[P, od, oh, ow]`` filled with ``value``,
    ``low`` elements from each start. One output row per iteration."""
    p, d, h, w = x.shape
    hl.specialize(d)
    hl.specialize(h)
    hl.specialize(w)
    out = output_pool.empty((p, od, oh, ow), dtype=x.dtype, device=x.device)
    for tp, td, th in hl.tile([p, od, oh]):
        row = hl.full([ow], value, dtype=x.dtype)
        out[tp.begin, td.begin, th.begin, :] = row
        if td.begin >= low_d:
            if td.begin < low_d + d:
                if th.begin >= low_h:
                    if th.begin < low_h + h:
                        out[tp.begin, td.begin, th.begin, low_w : low_w + w] = x[
                            tp.begin, td.begin - low_d, th.begin - low_h, :
                        ]
    return out


# Least recently used bound kernels, evicted past _BOUND_SIZE.
_BOUND: OrderedDict[tuple, object] = OrderedDict()
_BOUND_SIZE = 256


def bound_kernel(key: tuple, bind: Callable[[], object]) -> object:
    """``bind()`` once per ``key``, a hashable description of everything the
    bound kernel depends on: binding per call costs more host time than a small
    kernel itself."""
    if (kernel := _BOUND.get(key)) is None:
        kernel = _BOUND[key] = bind()
        if len(_BOUND) > _BOUND_SIZE:
            _BOUND.popitem(last=False)
    else:
        _BOUND.move_to_end(key)
    return kernel


def pad_nd(
    x: Tensor, low: Sequence[int], high: Sequence[int], value: float = 0.0
) -> Tensor:
    """``x`` ``[N, C, *S]`` (1 to 3 spatial dims) with ``low`` elements of
    ``value`` before and ``high`` after each spatial dim, contiguous: what
    ``F.pad`` gives. ``x`` itself if there is nothing to pad and it is
    contiguous. f32 and bf16."""
    low, high = tuple(map(int, low)), tuple(map(int, high))
    spatial = x.dim() - 2
    if spatial not in (1, 2, 3) or len(low) != spatial or len(high) != spatial:
        raise ValueError(
            f"pad_nd() expects [N, C, *S] with 1 to 3 spatial dims and an amount per "
            f"spatial dim, got {tuple(x.shape)}, {low} and {high}"
        )
    if min(low + high) < 0 or x.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"pad_nd() expects amounts of at least 0 and float32 or bfloat16, got "
            f"{low}, {high} and {x.dtype}"
        )
    x = x.contiguous()
    if not any(low + high):
        return x
    n, c, *sizes = map(int, x.shape)
    out_sizes = [s + a + b for s, a, b in zip(sizes, low, high, strict=True)]
    unit = [1] * (3 - spatial)
    x4 = x.view(n * c, *unit, *sizes)
    args = [0] * (3 - spatial) + list(low) + unit + out_sizes + [float(value)]

    def bind() -> Callable[[Tensor], Tensor]:
        constants = tuple(map(hl.constexpr, args))
        bound = _pad_kernel((1, 1, 1)).bind((x4, *constants))
        return lambda x4: bound(x4, *constants)

    key = (_pad_kernel, x4.shape, x4.dtype, x4.device, *args, str(value))
    return bound_kernel(key, bind)(x4).view(n, c, *out_sizes)
