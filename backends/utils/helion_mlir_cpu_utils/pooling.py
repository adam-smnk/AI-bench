"""Max and average pooling on Helion's MLIR backend.

One output row per grid iteration: the input rows under the window are combined
first (the unpadded rows in place, no padded copy of the input), then the taps
along the row, on that one combined row in L1. A window of ``KD x KH x KW``
costs about ``KD * KH`` row passes plus the passes along the row instead of
their product. Everything accumulates in f32 and is rounded once.
"""

from __future__ import annotations

from itertools import starmap
import math
from typing import TYPE_CHECKING

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
from helion_mlir_backend import output_pool
import torch
from torch import Tensor
import torch.nn.functional as F

from .window import call_bound
from .window import every
from .window import has_inner_window
from .window import long_row
from .window import output_sizes
from .window import part
from .window import per_axis

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

# Input rows combined in one expression; more are combined one after the other.
_MAX_UNROLLED_ROWS = 16


def _max_row(
    v: Tensor,
    size: int,
    kernel: int,
    stride: int,
    low: int,
    high: int,
    dilation: int,
    count: int,
    _elements: int,
) -> Tensor:
    """Max pooling of the ``size`` elements of the row ``v``, ``count`` outputs.
    Windows double in width, and the last step may overlap: a maximum counts no
    element twice. Of equal elements (zeros of both signs) the second operand stays,
    the first in the row, as in eager."""
    if low or high:
        v = F.pad(v, (low, high), value=float("-inf"))
        size += low + high
    width = 1
    while width < kernel:
        step = min(width, kernel - width)
        rest = size - step * dilation
        v = torch.maximum(part(v, size, step * dilation, rest), part(v, size, 0, rest))
        size = rest
        width += step
    return every(v, size, stride, count)


def _mean_row(
    v: Tensor,
    size: int,
    kernel: int,
    stride: int,
    low: int,
    high: int,
    dilation: int,
    count: int,
    elements: int,
) -> Tensor:
    """Sums of the windows of the ``size`` elements of the row ``v`` over
    ``elements``, put together from the sums of windows of 1, 2, 4, ... elements."""
    if low or high:
        v = F.pad(v, (low, high))
        size += low + high
    if kernel == stride and dilation == 1 and isinstance(v.shape[0], int):
        v = part(v, size, 0, count * stride)
        return v.reshape(count, kernel).sum(-1) / elements
    length = size - (kernel - 1) * dilation
    total, done, width = None, 0, 1
    while True:
        if kernel & width:
            piece = part(v, size, done * dilation, length)
            total = piece if total is None else total + piece
            done += width
        if done == kernel:
            return every(total, length, stride, count) / elements
        rest = size - width * dilation
        v = part(v, size, 0, rest) + part(v, size, width * dilation, rest)
        size = rest
        width *= 2


# One output row per iteration.
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1, 1, 1]))
def _pool_kernel(
    x: Tensor,
    KD: hl.constexpr,
    KH: hl.constexpr,
    KW: hl.constexpr,
    SD: hl.constexpr,
    SH: hl.constexpr,
    SW: hl.constexpr,
    PD: hl.constexpr,
    PH: hl.constexpr,
    PW: hl.constexpr,
    DD: hl.constexpr,
    DH: hl.constexpr,
    DW: hl.constexpr,
    od: hl.constexpr,
    oh: hl.constexpr,
    ow: hl.constexpr,
    init: hl.constexpr,
    looped: hl.constexpr,
    UD: hl.constexpr,
    UH: hl.constexpr,
    BD: hl.constexpr,
    BH: hl.constexpr,
    RUN: hl.constexpr,
    LAST: hl.constexpr,
    span: hl.constexpr,
    last: hl.constexpr,
    start: hl.constexpr,
    missing: hl.constexpr,
    combine: Callable[[Tensor, Tensor], Tensor],
    finish: Callable[..., Tensor],
) -> Tensor:
    """Pool ``x`` ``[P, D, H, W]`` to ``[P, od, oh, ow]``: ``combine`` the rows
    under the window (``init`` where they are padding), then ``finish`` maps the
    combined row to the output row. A long output row (``RUN`` not 0) is made in
    runs of ``RUN`` outputs from the ``span`` inputs under them, the last one of
    ``LAST``, from output ``last`` and input ``start`` on, with windows that reach
    ``missing`` elements past the end. Rows ``looped`` or more inside the tensor take
    the ``UD x UH`` input rows in one expression, from ``-BD`` and ``-BH`` on, the
    others in a loop."""
    p, d, h, w = x.shape
    hl.specialize(d)
    hl.specialize(h)
    hl.specialize(w)
    out = output_pool.empty((p, od, oh, ow), dtype=x.dtype, device=x.device)
    for tp, td, th in hl.tile([p, od, oh]):
        # The first and the last row under the window are in the tensor.
        inside = min(
            td.begin * SD - PD,
            d - 1 + PD - (KD - 1) * DD - td.begin * SD,
            th.begin * SH - PH,
            h - 1 + PH - (KH - 1) * DH - th.begin * SH,
        )
        if inside >= looped:
            if RUN:
                a = hl.full([span - PW], init, dtype=torch.float32)
                for ad in hl.static_range(UD):
                    for ah in hl.static_range(UH):
                        arow = x[
                            tp.begin,
                            td.begin * SD + ad * DD - BD,
                            th.begin * SH + ah * DH - BH,
                            0 : span - PW,
                        ]
                        a = combine(arow.to(torch.float32), a)
                out[tp.begin, td.begin, th.begin, 0:RUN] = finish(
                    a, span - PW, KW, SW, PW, 0, DW, RUN, KD * KH * KW
                ).to(x.dtype)
                for to in hl.tile(RUN, last, block_size=RUN):
                    i = to.begin * SW - PW
                    for tx in hl.tile(i, i + span, block_size=span):
                        v = hl.full([tx], init, dtype=torch.float32)
                        for vd in hl.static_range(UD):
                            for vh in hl.static_range(UH):
                                vrow = x[
                                    tp.begin,
                                    td.begin * SD + vd * DD - BD,
                                    th.begin * SH + vh * DH - BH,
                                    tx,
                                ]
                                v = combine(vrow.to(torch.float32), v)
                        out[tp.begin, td.begin, th.begin, to] = finish(
                            v, span, KW, SW, 0, 0, DW, RUN, KD * KH * KW
                        ).to(x.dtype)
                z = hl.full([w - start], init, dtype=torch.float32)
                for zd in hl.static_range(UD):
                    for zh in hl.static_range(UH):
                        zrow = x[
                            tp.begin,
                            td.begin * SD + zd * DD - BD,
                            th.begin * SH + zh * DH - BH,
                            start:w,
                        ]
                        z = combine(zrow.to(torch.float32), z)
                out[tp.begin, td.begin, th.begin, last:ow] = finish(
                    z, w - start, KW, SW, 0, missing, DW, LAST, KD * KH * KW
                ).to(x.dtype)
            else:
                r = hl.full([w], init, dtype=torch.float32)
                for rd in hl.static_range(UD):
                    for rh in hl.static_range(UH):
                        rrow = x[
                            tp.begin,
                            td.begin * SD + rd * DD - BD,
                            th.begin * SH + rh * DH - BH,
                            :,
                        ]
                        r = combine(rrow.to(torch.float32), r)
                out[tp.begin, td.begin, th.begin, :] = finish(
                    r, w, KW, SW, PW, PW, DW, ow, KD * KH * KW
                ).to(x.dtype)
        else:
            e = hl.full([w], init, dtype=torch.float32)
            for jd in hl.tile(KD, block_size=1):
                zd = td.begin * SD + jd.begin * DD - PD
                if zd >= 0:
                    if zd < d:
                        for jh in hl.tile(KH, block_size=1):
                            zh = th.begin * SH + jh.begin * DH - PH
                            if zh >= 0:
                                if zh < h:
                                    edge = x[tp.begin, zd, zh, :]
                                    e = combine(edge.to(torch.float32), e)
            out[tp.begin, td.begin, th.begin, :] = finish(
                e, w, KW, SW, PW, PW, DW, ow, KD * KH * KW
            ).to(x.dtype)
    return out


def _given(stride: int | Sequence[int] | None) -> bool:
    """Not torch's two ways to say "the window": ``None`` and an empty sequence."""
    return isinstance(stride, int) or bool(stride)


def supports_pooling(
    x: Tensor,
    axes: int,
    kernel: int | Sequence[int],
    stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0,
    dilation: int | Sequence[int] = 1,
) -> bool:
    """Whether :func:`max_pool_nd` and :func:`avg_pool_nd` can pool ``x``: f32 or
    bf16 on the CPU, not empty, and a window torch accepts."""
    if (
        x.dim() not in (axes + 1, axes + 2)
        or x.dtype not in (torch.float32, torch.bfloat16)
        or x.device.type != "cpu"
        or not x.numel()
    ):
        return False
    kernel = per_axis(kernel, axes)
    stride = per_axis(stride, axes) if _given(stride) else kernel
    padding, dilation = per_axis(padding, axes), per_axis(dilation, axes)
    return (
        min(kernel + stride + dilation) > 0
        and all(0 <= 2 * p <= k for p, k in zip(padding, kernel, strict=True))
        and min(output_sizes(x.shape[-axes:], kernel, stride, padding, dilation)) > 0
    )


def _pool(
    x: Tensor,
    axes: int,
    kernel: int | Sequence[int],
    stride: int | Sequence[int] | None,
    padding: int | Sequence[int],
    dilation: int | Sequence[int],
    init: float,
    combine: Callable[[Tensor, Tensor], Tensor],
    finish: Callable[..., Tensor],
) -> Tensor:
    if not supports_pooling(x, axes, kernel, stride, padding, dilation):
        raise ValueError(
            f"{axes}-D pooling does not support {tuple(x.shape)}, {x.dtype}, window "
            f"{kernel}, stride {stride}, padding {padding}, dilation {dilation}; see "
            "supports_pooling()"
        )
    kernel = per_axis(kernel, axes)
    stride = per_axis(stride, axes) if _given(stride) else kernel
    padding, dilation = per_axis(padding, axes), per_axis(dilation, axes)
    x = x.contiguous()
    lead, sizes = x.shape[:-axes], tuple(map(int, x.shape[-axes:]))
    out = output_sizes(sizes, kernel, stride, padding, dilation)
    unit = (1,) * (3 - axes)
    runs = long_row(
        sizes[-1], kernel[-1], stride[-1], padding[-1], dilation[-1], out[-1]
    )
    none = (0,) * (3 - axes)
    rows = (0, *(*unit, *kernel)[:2], *(*none, *padding)[:2])
    inner = starmap(
        has_inner_window,
        zip(sizes, kernel, stride, padding, dilation, out, strict=True),
    )
    if math.prod(kernel[:-1]) > _MAX_UNROLLED_ROWS or not all(list(inner)[:-1]):
        # All output rows take the loop over the window's rows: none is this far
        # inside. The expression not taken reads one row at a valid position.
        rows, runs = (max(sizes), 1, 1, 0, 0), (0,) * 6
    x4 = x.view(math.prod(lead), *unit, *sizes)
    args = (
        *unit,
        *kernel,
        *unit,
        *stride,
        *none,
        *padding,
        *unit,
        *dilation,
        *unit,
        *out,
        init,
        *rows,
        *runs,
    )

    return call_bound(_pool_kernel, (x4,), args, (combine, finish)).view(*lead, *out)


def max_pool_nd(
    x: Tensor,
    axes: int,
    kernel: int | Sequence[int],
    stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0,
    dilation: int | Sequence[int] = 1,
) -> Tensor:
    """``F.max_pool{axes}d`` over the last ``axes`` dims (1 to 3) of f32 or bf16,
    NaN propagated as torch does; no ``ceil_mode``, no indices. Denormal bf16
    values may become 0. Raises ``ValueError`` where :func:`supports_pooling` is false."""
    return _pool(
        x,
        axes,
        kernel,
        stride,
        padding,
        dilation,
        float("-inf"),
        torch.maximum,
        _max_row,
    )


def avg_pool_nd(
    x: Tensor,
    axes: int,
    kernel: int | Sequence[int],
    stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0,
) -> Tensor:
    """``F.avg_pool{axes}d`` over the last ``axes`` dims (1 to 3) of f32 or bf16,
    with the padding counted (torch's default); no ``ceil_mode``.
    Denormal bf16 values may become 0. Raises ``ValueError`` where
    :func:`supports_pooling` is false."""
    return _pool(x, axes, kernel, stride, padding, 1, 0.0, torch.add, _mean_row)
