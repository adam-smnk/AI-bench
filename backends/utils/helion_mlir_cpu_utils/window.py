"""Padding and shared rules of the kernels that slide a window over ``[N, C, *S]``:
pooling and the convolutions.

**What they ask of a backend.** Helion's reference mode gives the same results, and no
result depends on the block sizes of a config. But most of these kernels are only for
this backend, as Helion's own code generation refuses them:

- They pad and crop tiles by ``F.pad``, as values computed in a tile have no slices.
  It would take a lowering of ``aten.constant_pad_nd`` there.
- They reshape what they cropped or stacked to static sizes, and contract it with
  weights of static sizes. It would take slices of static size, ``x[i, :]`` of a tensor
  with a static shape: their sizes are symbolic there.

Without them, each tap would be a load at its own position, from an input that is
padded before. The kernels would no longer pack a row once for all of its taps.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
from helion_mlir_backend import output_pool
import torch
from torch import Tensor
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[]))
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
    for tp, td, th in hl.grid([p, od, oh]):
        row = hl.full([ow], value, dtype=x.dtype)
        out[tp, td, th, :] = row
        if td >= low_d:
            if td < low_d + d:
                if th >= low_h:
                    if th < low_h + h:
                        out[tp, td, th, low_w : low_w + w] = x[
                            tp, td - low_d, th - low_h, :
                        ]
    return out


# Inputs per run of a long row: a few dozen vectors, which are unrolled whole. Wider
# values go through loops over parts of them, with masked tails.
_RUN = 128
# Elements a window may span in a run. The runtime-sized values of a run have a size
# hint of 64 in Helion, and crops that leave fewer than 2 of those fail to trace.
_MAX_RUN_REACH = 63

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
    none = [0] * (3 - spatial)
    numbers = (*none, *low, *unit, *out_sizes, float(value))
    return call_bound(_pad_kernel, (x4,), numbers).view(n, c, *out_sizes)


def per_axis(value: int | Sequence[int], axes: int) -> tuple[int, ...]:
    """``value`` per spatial axis, as torch's modules take it: one for all or one
    each."""
    if isinstance(value, int):
        return (value,) * axes
    value = tuple(map(int, value))
    if len(value) == 1:
        return value * axes
    if len(value) != axes:
        raise ValueError(f"expected 1 or {axes} values, got {value}")
    return value


def output_sizes(
    sizes: Sequence[int],
    kernel: Sequence[int],
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
) -> tuple[int, ...]:
    """Positions of a window along each axis (torch's ``ceil_mode=False``)."""
    return tuple(
        (n + 2 * p - d * (k - 1) - 1) // s + 1
        for n, k, s, p, d in zip(sizes, kernel, stride, padding, dilation, strict=True)
    )


def part(v: Tensor, size: int, start: int, length: int) -> Tensor:
    """``v[start : start + length]`` of the ``size`` elements of ``v``. (Helion has
    no slices of a tile's values; a negative pad is one.)"""
    return F.pad(v, (-start, start + length - size))


def every(v: Tensor, size: int, stride: int, count: int) -> Tensor:
    """``count`` of the ``size`` elements of ``v``, every ``stride``-th."""
    if stride == 1:
        return v
    if not isinstance(v.shape[0], int):  # A tile's size: no reshape to whole strides.
        return v.index_select(0, torch.arange(0, count * stride, stride))
    whole = part(v, size, 0, count * stride).reshape(count, stride)
    return F.pad(whole, (0, 1 - stride)).reshape(count)


def call_bound(
    kernel: helion.Kernel,
    tensors: tuple[Tensor, ...],
    numbers: tuple[float, ...],
    functions: tuple[Callable[..., Tensor], ...] = (),
) -> Tensor:
    """``kernel(*tensors, *numbers, *functions)`` with constant ``numbers``, bound
    once per layout of the tensors and the rest."""

    def bind() -> Callable[..., Tensor]:
        rest = (*map(hl.constexpr, numbers), *functions)
        bound = kernel.bind((*tensors, *rest))
        return lambda *tensors: bound(*tensors, *rest)

    layouts = tuple((t.shape, t.dtype, t.device) for t in tensors)
    return bound_kernel((kernel, layouts, str(numbers), functions), bind)(*tensors)


def has_inner_window(
    n: int, kernel: int, stride: int, padding: int, dilation: int, out: int
) -> bool:
    """Whether any of the ``out`` windows along an axis of ``n`` elements lies inside
    it, without padding."""
    first = -(-padding // stride)
    return first < out and first * stride - padding + (kernel - 1) * dilation < n


def long_row(
    w: int, kernel: int, stride: int, padding: int, dilation: int, ow: int
) -> tuple[int, ...]:
    """How a long output row of ``ow`` is made in runs: outputs per run and of the
    last run, inputs under a run, the last run's first output and first input, and
    how far its windows reach past the end. Zeros for a row made whole: a short one, or
    a window too wide for a run."""
    run = max(16, _RUN // stride)
    reach = (kernel - 1) * dilation + 1
    if ow < 3 * run or padding > run or reach > _MAX_RUN_REACH:
        return (0,) * 6
    last = (ow // run - 1) * run
    start = last * stride - padding
    missing = (ow - last - 1) * stride + reach - (w - start)
    return run, ow - last, (run - 1) * stride + reach, last, start, missing


def in_format_of(x: Tensor, out: Tensor) -> Tensor:
    """``out`` in the memory format of ``x``, as torch's pooling and convolutions
    give it: channels-last for a channels-last input, with a copy."""
    formats = {4: torch.channels_last, 5: torch.channels_last_3d}
    if (last := formats.get(x.dim())) is None or x.is_contiguous():
        return out
    return (
        out.contiguous(memory_format=last)
        if x.is_contiguous(memory_format=last)
        else out
    )
