"""Depthwise convolution (one filter per channel) on Helion's MLIR backend.

One output row per grid iteration: the sum of the taps, read from the input in
place, in f32 and rounded once. Rows under the window that are padding are left
out, and the ends of a padded row are extended in a copy of that row.
"""

from __future__ import annotations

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
    from collections.abc import Sequence

# Taps of a window, all in one expression: more take long to compile.
_MAX_TAPS = 128


def _taps(
    total: Tensor | None,
    row: Tensor,
    size: int,
    weights: Tensor,
    kernel: int,
    low: int,
    high: int,
    dilation: int,
) -> Tensor:
    """``total`` plus the taps of ``row`` (``size`` elements, ``low`` and ``high``
    zeros around it): one sum per window position, strides not applied."""
    if low or high:
        row = F.pad(row, (low, high))
        size += low + high
    length = size - (kernel - 1) * dilation
    for k in range(kernel):
        values = part(row, size, k * dilation, length).to(torch.float32)
        tap = values * part(weights, kernel, k, 1)
        total = tap if total is None else total + tap
    return total


# One output row per iteration.
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1, 1, 1]))
def _depthwise_kernel(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    KH: hl.constexpr,
    KW: hl.constexpr,
    SH: hl.constexpr,
    SW: hl.constexpr,
    PH: hl.constexpr,
    PW: hl.constexpr,
    DH: hl.constexpr,
    DW: hl.constexpr,
    oh: hl.constexpr,
    ow: hl.constexpr,
    whole: hl.constexpr,
    looped: hl.constexpr,
    UH: hl.constexpr,
    BH: hl.constexpr,
    RUN: hl.constexpr,
    LAST: hl.constexpr,
    span: hl.constexpr,
    last: hl.constexpr,
    start: hl.constexpr,
    missing: hl.constexpr,
) -> Tensor:
    """``x`` ``[N, C, H, W]`` with the f32 ``weight`` ``[C, KH, KW]`` and ``bias``
    ``[C, 1]``, as ``[N, C, oh, ow]``. ``whole``: positions of a window in a padded
    row, before the stride. Rows ``looped`` or more inside the tensor take the ``UH``
    input rows from ``-BH`` on in one expression, the others in a loop. The runs of a
    long row: ``window.long_row``."""
    n, c, h, w = x.shape
    hl.specialize(h)
    hl.specialize(w)
    out = output_pool.empty((n, c, oh, ow), dtype=x.dtype, device=x.device)
    for tn, tc, th in hl.tile([n, c, oh]):
        top = th.begin * SH - PH
        b = bias[tc.begin, :]
        if min(top, h - 1 - (KH - 1) * DH - top) >= looped:
            row = th.begin * SH - BH
            if RUN:
                a = _taps(
                    None,
                    x[tn.begin, tc.begin, row, 0 : span - PW],
                    span - PW,
                    weight[tc.begin, 0, :],
                    KW,
                    PW,
                    0,
                    DW,
                )
                if UH > 1:
                    for ah in hl.static_range(1, UH):
                        a = _taps(
                            a,
                            x[tn.begin, tc.begin, row + ah * DH, 0 : span - PW],
                            span - PW,
                            weight[tc.begin, ah, :],
                            KW,
                            PW,
                            0,
                            DW,
                        )
                out[tn.begin, tc.begin, th.begin, 0:RUN] = (
                    every(a, (RUN - 1) * SW + 1, SW, RUN) + b
                ).to(x.dtype)
                for to in hl.tile(RUN, last, block_size=RUN):
                    i = to.begin * SW - PW
                    for tx in hl.tile(i, i + span, block_size=span):
                        v = _taps(
                            None,
                            x[tn.begin, tc.begin, row, tx],
                            span,
                            weight[tc.begin, 0, :],
                            KW,
                            0,
                            0,
                            DW,
                        )
                        if UH > 1:
                            for vh in hl.static_range(1, UH):
                                v = _taps(
                                    v,
                                    x[tn.begin, tc.begin, row + vh * DH, tx],
                                    span,
                                    weight[tc.begin, vh, :],
                                    KW,
                                    0,
                                    0,
                                    DW,
                                )
                        out[tn.begin, tc.begin, th.begin, to] = (
                            every(v, (RUN - 1) * SW + 1, SW, RUN) + b
                        ).to(x.dtype)
                z = _taps(
                    None,
                    x[tn.begin, tc.begin, row, start:w],
                    w - start,
                    weight[tc.begin, 0, :],
                    KW,
                    0,
                    missing,
                    DW,
                )
                if UH > 1:
                    for zh in hl.static_range(1, UH):
                        z = _taps(
                            z,
                            x[tn.begin, tc.begin, row + zh * DH, start:w],
                            w - start,
                            weight[tc.begin, zh, :],
                            KW,
                            0,
                            missing,
                            DW,
                        )
                out[tn.begin, tc.begin, th.begin, last:ow] = (
                    every(z, (LAST - 1) * SW + 1, SW, LAST) + b
                ).to(x.dtype)
            else:
                r = _taps(
                    None,
                    x[tn.begin, tc.begin, row, :],
                    w,
                    weight[tc.begin, 0, :],
                    KW,
                    PW,
                    PW,
                    DW,
                )
                if UH > 1:
                    for rh in hl.static_range(1, UH):
                        r = _taps(
                            r,
                            x[tn.begin, tc.begin, row + rh * DH, :],
                            w,
                            weight[tc.begin, rh, :],
                            KW,
                            PW,
                            PW,
                            DW,
                        )
                out[tn.begin, tc.begin, th.begin, :] = (every(r, whole, SW, ow) + b).to(
                    x.dtype
                )
        else:
            e = hl.zeros([whole], dtype=torch.float32)
            for jh in hl.tile(KH, block_size=1):
                zh_ = top + jh.begin * DH
                if zh_ >= 0:
                    if zh_ < h:
                        e = _taps(
                            e,
                            x[tn.begin, tc.begin, zh_, :],
                            w,
                            weight[tc.begin, jh.begin, :],
                            KW,
                            PW,
                            PW,
                            DW,
                        )
            out[tn.begin, tc.begin, th.begin, :] = (every(e, whole, SW, ow) + b).to(
                x.dtype
            )
    return out


def supports_depthwise(
    x: Tensor,
    weight: Tensor,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] | str = 0,
    dilation: int | Sequence[int] = 1,
) -> bool:
    """Whether :func:`depthwise_nd` can convolve ``x``: ``[N, C, *S]`` with 1 or 2
    spatial dims, f32 or bf16, on the CPU and not empty, one filter per channel of at
    most ``_MAX_TAPS`` taps and numeric padding."""
    axes = x.dim() - 2
    if (
        axes not in (1, 2)
        or weight.dim() != x.dim()
        or weight.shape[:2] != (x.shape[1], 1)
        or x.dtype not in (torch.float32, torch.bfloat16)
        or weight.dtype != x.dtype
        or x.device.type != "cpu"
        or not x.numel()
        or isinstance(padding, str)
    ):
        return False
    kernel = tuple(weight.shape[2:])
    stride, padding, dilation = (per_axis(v, axes) for v in (stride, padding, dilation))
    return (
        min(kernel + stride + dilation) > 0
        and math.prod(kernel) <= _MAX_TAPS
        and min(padding) >= 0
        and min(output_sizes(x.shape[2:], kernel, stride, padding, dilation)) > 0
    )


def depthwise_nd(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    dilation: int | Sequence[int] = 1,
) -> Tensor:
    """``F.conv{1,2}d(x, weight, bias, stride, padding, dilation, groups=C)`` of
    ``x`` ``[N, C, *S]`` and ``weight`` ``[C, 1, *K]`` in f32 or bf16: one filter
    per channel, no channel multiplier."""
    if not supports_depthwise(x, weight, stride, padding, dilation):
        raise ValueError(
            f"depthwise_nd() does not support {tuple(x.shape)}, {x.dtype}, weight "
            f"{tuple(weight.shape)}, {weight.dtype}, stride {stride}, padding "
            f"{padding}, dilation {dilation}; see supports_depthwise()"
        )
    axes = x.dim() - 2
    n, c, *sizes = map(int, x.shape)
    kernel = tuple(map(int, weight.shape[2:]))
    stride, padding, dilation = (per_axis(v, axes) for v in (stride, padding, dilation))
    out = output_sizes(sizes, kernel, stride, padding, dilation)
    unit, none = (1,) * (2 - axes), (0,) * (2 - axes)
    reach = (kernel[-1] - 1) * dilation[-1]
    axis = tuple(zip(sizes, kernel, stride, padding, dilation, out, strict=True))
    rows, runs = (0, (1, *kernel)[-2], (0, *padding)[-2]), long_row(*axis[-1])
    if axes == 2 and not has_inner_window(*axis[0]):
        # All output rows take the loop over the window's rows: none is this far
        # inside. The expression not taken reads one row at a valid position.
        rows, runs = (max(sizes), 1, 0), (0,) * 6
    numbers = (
        *(*unit, *kernel),
        *(*unit, *stride),
        *(*none, *padding),
        *(*unit, *dilation),
        *(*unit, *out),
        sizes[-1] + 2 * padding[-1] - reach,
        *rows,
        *runs,
    )
    x = x.contiguous().view(n, c, *unit, *sizes)
    weight = weight.detach().to(torch.float32).contiguous()
    weight = weight.view(c, *unit, *kernel)
    bias = x.new_zeros(c, dtype=torch.float32) if bias is None else bias.detach()
    tensors = (x, weight, bias.to(torch.float32).view(c, 1))
    return call_bound(_depthwise_kernel, tensors, numbers).view(n, c, *out)
