"""Transposed convolution of ``[N, C, *S]`` as plain correlations.

Along an axis with stride ``s``, output ``o = j * s + phase`` collects the taps ``k``
with ``(k * d - phase - p) % s == 0``, each from input ``j - (k * d - phase - p) / s``.
So the outputs of one phase are a stride-1 correlation of the zero-padded input with
every ``s / gcd(s, d)``-th tap of the kernel, and the output interleaves the phases.
"""

from __future__ import annotations

import itertools
import os
from typing import TYPE_CHECKING
from typing import NamedTuple

import helion.language as hl
import helion_mlir_backend  # noqa: F401
from helion_mlir_backend import output_pool
import torch
from torch import Tensor
import torch.nn.functional as F

from .conv import _BLOCK_M
from .conv import _BLOCK_N
from .conv import _vnni
from .conv import correlation
from .conv import pack_taps
from .kernels import per_config
from .linear import _parameter_key
from .linear import cache_prepacked_weights
from .window import call_bound
from .window import pad_nd
from .window import per_axis

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from torch import nn


class Phase(NamedTuple):
    """Outputs ``phase + j * stride`` of an axis, ``j < count``."""

    count: int
    taps: tuple[tuple[int, int], ...]
    """Kernel index and offset of each tap: output ``j`` reads the padded input at
    ``j + offset``. Offsets are not negative."""


class AxisPlan(NamedTuple):
    size: int
    """Outputs along the axis."""
    low: int
    high: int
    """Zeros the input needs before and after."""
    phases: tuple[Phase, ...]
    """One per output position below the stride."""
    stride: int


def axis_plan(
    size: int,
    kernel: int,
    stride: int,
    padding: int,
    output_padding: int,
    dilation: int,
) -> AxisPlan:
    """The phases of one axis with ``size`` inputs (the module docstring)."""
    out = (size - 1) * stride - 2 * padding + dilation * (kernel - 1)
    out += output_padding + 1
    shifts, low, high = [], 0, 0
    for phase in range(min(stride, out)):
        count = (out - phase + stride - 1) // stride
        taps = [
            (k, (k * dilation - phase - padding) // stride)
            for k in range(kernel)
            if (k * dilation - phase - padding) % stride == 0
        ]
        shifts.append((count, taps))
        for _, shift in taps:
            low = max(low, shift)
            high = max(high, count - size - shift)
    phases = (
        Phase(count, tuple((k, low - shift) for k, shift in taps))
        for count, taps in shifts
    )
    return AxisPlan(out, low, high, tuple(phases), stride)


class PhasePart(NamedTuple):
    """The outputs of one phase per axis."""

    phase: tuple[int, ...]
    counts: tuple[int, ...]
    kernel: tuple[tuple[int, ...], ...]
    """Kernel position of each tap."""
    offsets: tuple[tuple[int, ...], ...]
    """Offset of each tap into the padded input; empty without taps: zeros."""


def phase_parts(axes: Sequence[AxisPlan]) -> list[PhasePart]:
    """Every combination of the axes' phases."""
    parts = []
    for combination in itertools.product(*(enumerate(a.phases) for a in axes)):
        phases = [p for _, p in combination]
        taps = list(itertools.product(*(p.taps for p in phases)))
        parts.append(
            PhasePart(
                tuple(i for i, _ in combination),
                tuple(p.count for p in phases),
                tuple(tuple(k for k, _ in tap) for tap in taps),
                tuple(tuple(c for _, c in tap) for tap in taps),
            )
        )
    return parts


def tap_weights(
    weight: Tensor, groups: int, kernel: Sequence[tuple[int, ...]]
) -> Tensor:
    """``[G, T, OCg, ICg]``: the matrices of the taps at the positions ``kernel`` of
    a transposed convolution's ``weight`` ``[IC, OCg, *K]``."""
    ic, oc, *sizes = weight.shape
    grouped = weight.reshape(groups, ic // groups, oc, *sizes)
    taps = [grouped[(slice(None), slice(None), slice(None), *k)] for k in kernel]
    return torch.stack(taps, 1).transpose(2, 3)


def plan_axes(
    sizes: Sequence[int],
    kernel: Sequence[int],
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    output_padding: int | Sequence[int] = 0,
    dilation: int | Sequence[int] = 1,
) -> tuple[AxisPlan, ...]:
    """:func:`axis_plan` of each spatial axis."""
    n = len(sizes)
    options = (per_axis(v, n) for v in (stride, padding, output_padding, dilation))
    return tuple(
        itertools.starmap(axis_plan, zip(sizes, kernel, *options, strict=True))
    )


# Outputs per phase of a row made in one tile: the packed taps of a longer one leave
# the caches.
_MAX_ROW = 128


def _part(v: Tensor, start: int, stop: int) -> Tensor:
    """``v[start:stop]`` along the first dim. (Helion has no slices of a tile's
    values; a negative pad is one.)"""
    return F.pad(v, (0, 0) * (v.dim() - 1) + (-start, stop - v.size(0)))


def _accumulate(w: Tensor, tiles: list[Tensor]) -> Tensor:
    """The f32 ``[OC, run]`` sum over the taps' input ``tiles`` ``[IC, run]`` times
    their weights ``w``, as ``pack_taps`` lays them out."""
    if w.dtype == torch.float32:
        return torch.einsum("tmc,tcn->mn", w.squeeze(-1), torch.stack(tiles))
    blocks, _, pairs, _ = w.shape
    if tiles[0].size(0) == 2 * pairs:
        tiles = [_vnni(tile, pairs) for tile in tiles]
        b = torch.stack(tiles) if blocks > 1 else tiles[0]
    else:
        b = torch.stack(tiles)
        k = b.size(0) * b.size(1)
        b = F.pad(b.reshape(k, b.size(2)), (0, 0, 0, blocks * pairs * 2 - k))
        if blocks > 1:
            b = b.reshape(blocks, pairs, 2, b.size(1)).permute(0, 1, 3, 2)
        else:
            b = _vnni(b, pairs)
    if blocks > 1:
        return torch.einsum("tmcv,tcnv->mn", w, b)
    # (A batch dim of 1 keeps the contraction off AMX.)
    return torch.einsum("mcv,cnv->mn", w.squeeze(0), b)


def _interleave(
    w: Tensor,
    tiles: list[Tensor],
    bias: Tensor,
    phases: tuple[tuple[int, int, int, int], ...],
    cut: int,
    dtype: torch.dtype,
) -> Tensor:
    """``[OC, run * phases - cut]``: the outputs of every phase, from its part of
    ``tiles`` and of ``w``, or the bias alone for a phase without taps."""
    channels = bias.size(0)
    parts = []
    for start, stop, first, last in phases:
        if stop > start:
            acc = torch.zeros([w.size(1), tiles[0].size(1)], dtype=torch.float32)
            acc = acc + _accumulate(_part(w, first, last), tiles[start:stop])
            if acc.size(0) != channels:
                acc = _part(acc, 0, channels)
            parts.append(acc + bias)
        else:
            zeros = torch.zeros([channels, tiles[0].size(1)], dtype=torch.float32)
            parts.append(zeros + bias)
    if len(parts) == 1:
        outs = parts[0].to(dtype)
        return F.pad(outs, (0, -cut)) if cut else outs
    # (Transposed as a whole: stacking along the last dim copies by element.)
    outs = torch.stack([p.to(dtype) for p in parts], dim=1).permute(0, 2, 1)
    outs = outs.reshape(outs.size(0), outs.size(1) * outs.size(2))
    return F.pad(outs, (0, -cut)) if cut else outs


@per_config(backend="mlir", static_shapes=True)
def _run_kernel(
    x: Tensor,
    w: Tensor,
    bias: Tensor,
    out: Tensor,
    taps: hl.constexpr,
    phases: hl.constexpr,
    run: hl.constexpr,
    stride_d: hl.constexpr,
    stride_h: hl.constexpr,
    phase_d: hl.constexpr,
    phase_h: hl.constexpr,
) -> Tensor:
    """The rows ``phase + j * stride`` of ``out`` ``[N, G, OCg, OD, OH, OW]`` from the
    padded ``x`` ``[N, G, ICg, D, H, W]``. A tile is ``run`` outputs of every phase of
    the last axis, whose taps and weights follow each other in ``taps`` and ``w``."""
    n, g, _, od, oh, ow = out.shape
    for tn, tg, td, th, to in hl.tile([n, g, od, oh, ow]):
        if td.begin % stride_d == phase_d:
            if th.begin % stride_h == phase_h:
                j = to.begin // len(phases)
                for tj in hl.tile(j, j + run, block_size=run):
                    tiles = _tiles(
                        x,
                        tn.begin,
                        tg.begin,
                        td.begin // stride_d,
                        th.begin // stride_h,
                        taps,
                        tj.index,
                        None,
                    )
                    out[tn.begin, tg.begin, :, td.begin, th.begin, to] = _interleave(
                        w[tg.begin, :, :, :, :],
                        tiles,
                        bias[tg.begin, :, :],
                        phases,
                        0,
                        x.dtype,
                    )
    return out


def _tiles(
    x: Tensor,
    n: int,
    g: int,
    d: int,
    h: int,
    taps: tuple[tuple[int, int, int], ...],
    index: Tensor | None,
    run: int | None,
) -> list[Tensor]:
    """The inputs of each tap: at the tile ``index`` of outputs per phase, or of
    the first ``run`` of them."""
    return [
        hl.load(
            x,
            [
                n,
                g,
                slice(None),
                d + t[0],
                h + t[1],
                slice(t[2], t[2] + run) if index is None else index + t[2],
            ],
        )
        for t in taps
    ]


@per_config(backend="mlir", static_shapes=True)
def _row_kernel(
    x: Tensor,
    w: Tensor,
    bias: Tensor,
    out: Tensor,
    taps: hl.constexpr,
    phases: hl.constexpr,
    run: hl.constexpr,
    cut: hl.constexpr,
    stride_d: hl.constexpr,
    stride_h: hl.constexpr,
    phase_d: hl.constexpr,
    phase_h: hl.constexpr,
) -> Tensor:
    """:func:`_run_kernel` with one tile per row: ``run`` outputs of every phase,
    ``cut`` of them past the row's end. Every size is static, so a row of any length
    is computed by whole AMX tiles."""
    n, g, _, od, oh, ow = out.shape
    _, _, ic, _, _, width = x.shape
    hl.specialize(ic)
    hl.specialize(width)
    hl.specialize(ow)
    for tn, tg, td, th in hl.tile([n, g, od, oh]):
        if td.begin % stride_d == phase_d:
            if th.begin % stride_h == phase_h:
                tiles = _tiles(
                    x,
                    tn.begin,
                    tg.begin,
                    td.begin // stride_d,
                    th.begin // stride_h,
                    taps,
                    None,
                    run,
                )
                out[tn.begin, tg.begin, :, td.begin, th.begin, :] = _interleave(
                    w[tg.begin, :, :, :, :],
                    tiles,
                    bias[tg.begin, :, :],
                    phases,
                    cut,
                    x.dtype,
                )
    return out


@per_config(backend="mlir", static_shapes=True)
def _bias_kernel(
    bias: Tensor,
    out: Tensor,
    stride_d: hl.constexpr,
    stride_h: hl.constexpr,
    phase_d: hl.constexpr,
    phase_h: hl.constexpr,
) -> Tensor:
    """``bias`` ``[G, OCg, 1]`` into the rows ``phase + j * stride`` of ``out``."""
    n, g, _, od, oh, ow = out.shape
    for tn, tg, td, th in hl.tile([n, g, od, oh]):
        if td.begin % stride_d == phase_d:
            if th.begin % stride_h == phase_h:
                row = bias[tg.begin, :, :].expand(bias.size(1), ow)
                out[tn.begin, tg.begin, :, td.begin, th.begin, :] = row.to(out.dtype)
    return out


def row_run(count: int) -> int:
    """Outputs per phase that a whole row of ``count`` takes in one tile, in whole
    AMX register blocks; 0 for a row that is made in runs."""
    run = -(-count // _BLOCK_N) * _BLOCK_N
    return run if run <= _MAX_ROW else 0


def _strided_calls(
    weight: Tensor, bias: Tensor, axes: Sequence[AxisPlan], groups: int
) -> list[Callable[[Tensor, Tensor], object]]:
    """Calls that fill ``out`` ``[N, G, OCg, *3 sizes]`` from the padded ``x``
    ``[N, G, ICg, *3 sizes]``, one per phase of the rows."""
    rows, run_axis = axes[:2], axes[2]
    stride = run_axis.stride
    longest = run_axis.phases[0].count
    whole = row_run(longest)
    # Whole AMX columns of every phase; fewer where a tile holds more phases.
    run = whole or (64 if stride < 3 else 32)
    # Rows of zero weights up to whole AMX tiles: a partial one is compiled to much
    # code. They are cut from the accumulator.
    oc = weight.shape[1]
    tile = _BLOCK_M if oc > _BLOCK_M // 2 else _BLOCK_M // 2
    pad_oc = -oc % tile if weight.dtype == torch.bfloat16 else 0
    calls = []
    for row in phase_parts(rows):
        strides = (*(a.stride for a in rows), *row.phase)
        taps, phases, blocks = [], [], []
        total = 0
        for phase in run_axis.phases:
            kernel = [(*k, i) for k in row.kernel for i, _ in phase.taps]
            start, first = len(taps), total
            if kernel:
                taps += [(*c, i) for c in row.offsets for _, i in phase.taps]
                block = tap_weights(weight, groups, kernel)
                block = pack_taps(F.pad(block, (0, 0, 0, pad_oc)))
                blocks.append(block if block.dim() == 5 else block.unsqueeze(-1))
                total += block.shape[1]
            phases.append((start, len(taps), first, total))
        # Phases past the end of a row shorter than the stride.
        phases += [(0, 0, 0, 0)] * (stride - len(phases))
        if not taps:
            fill = _bias_kernel((1, 1, 1, 1))
            calls.append(
                lambda x, out, n=strides, k=fill: call_bound(k, (bias, out), n)
            )
            continue
        w = torch.cat(blocks, 1).contiguous()
        numbers = (tuple(taps), tuple(phases), run)
        if whole:
            numbers += (run * stride - run_axis.size,)
            kernel = _row_kernel((1, 1, 1, 1))
        else:
            kernel = _run_kernel((1, 1, 1, 1, run * stride))
        numbers += strides
        calls.append(
            lambda x, out, w=w, n=numbers, k=kernel: call_bound(k, (x, w, bias, out), n)
        )
    return calls


class ConvTransposedCache(NamedTuple):
    key: tuple
    call: Callable[[Tensor], Tensor]
    """The transposed convolution of inputs of the key's shape, weights packed."""


def _build(
    sizes: Sequence[int],
    weight: Tensor,
    bias: Tensor | None,
    axes: Sequence[AxisPlan],
    groups: int,
) -> Callable[[Tensor], Tensor]:
    """The call for inputs ``[N, C, *sizes]``."""
    oc = weight.shape[1] * groups
    low, high = [a.low for a in axes], [a.high for a in axes]
    out_sizes = [a.size for a in axes]
    run = row_run(axes[-1].phases[0].count)
    if all(a.stride == 1 for a in axes) and not run:
        (part,) = phase_parts(axes)
        taps = tap_weights(weight, groups, part.kernel)
        correlate = correlation(taps, part.offsets, part.counts, bias, last_pad=low[-1])
        low[-1] = high[-1] = 0
        return lambda x: correlate(pad_nd(x, low, high))
    if run:
        ends = [run + c for phase in axes[-1].phases for _, c in phase.taps]
        high[-1] = max([high[-1]] + [e - low[-1] - sizes[-1] for e in ends])

    unit = 3 - len(axes)
    weight = weight.reshape(*weight.shape[:2], *[1] * unit, *weight.shape[2:])
    axes3 = [axis_plan(1, 1, 1, 0, 0, 1)] * unit + list(axes)
    if bias is None:
        bias = weight.new_zeros(oc)
    bias = bias.float().reshape(groups, oc // groups, 1)
    calls = _strided_calls(weight, bias, axes3, groups)
    out3 = [a.size for a in axes3]

    def call(x: Tensor) -> Tensor:
        n, ic = x.shape[:2]
        x = pad_nd(x, low, high)
        x = x.view(n, groups, ic // groups, *[1] * unit, *x.shape[2:])
        out = output_pool.empty(
            (n, groups, oc // groups, *out3), dtype=x.dtype, device=x.device
        )
        for fill in calls:
            fill(x, out)
        return out.view(n, oc, *out_sizes)

    return call


def supports_conv_transposed(
    x: Tensor,
    weight: Tensor,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    output_padding: int | Sequence[int] = 0,
    groups: int = 1,
    dilation: int | Sequence[int] = 1,
) -> bool:
    """Whether :func:`conv_transpose_nd` can convolve ``x``: ``[N, C, *S]`` with 1 to
    3 spatial dims, f32 or bf16, on the CPU and not empty, and a config torch
    takes."""
    spatial = x.dim() - 2
    if (
        spatial not in (1, 2, 3)
        or weight.dim() != x.dim()
        or weight.shape[0] != x.shape[1]
        or x.shape[1] % groups
        or x.dtype not in (torch.float32, torch.bfloat16)
        or x.device.type != "cpu"
        or not x.numel()
        or not weight.numel()
    ):
        return False
    stride, padding, extra, dilation = (
        per_axis(v, spatial) for v in (stride, padding, output_padding, dilation)
    )
    if min(stride + dilation) < 1 or min(padding + extra) < 0:
        return False
    if any(e >= max(s, d) for e, s, d in zip(extra, stride, dilation, strict=True)):
        return False
    axes = plan_axes(x.shape[2:], weight.shape[2:], stride, padding, extra, dilation)
    return min(a.size for a in axes) > 0


def conv_transpose_nd(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    output_padding: int | Sequence[int] = 0,
    groups: int = 1,
    dilation: int | Sequence[int] = 1,
    cache: ConvTransposedCache | None = None,
) -> tuple[Tensor, ConvTransposedCache | None]:
    """``F.conv_transpose{1,2,3}d`` in f32 or bf16, and the cache to pass to the next
    call: the weights are packed once and reused until the parameters, the input's
    shape or the config change, as in :func:`~.linear.linear`."""
    options = (stride, padding, output_padding, groups, dilation)
    key = (
        _parameter_key(weight),
        _parameter_key(bias),
        x.shape,
        x.dtype,
        x.device,
        str(options),
        os.environ.get("OMP_NUM_THREADS"),
    )
    if cache is None or cache.key != key:
        if not supports_conv_transposed(x, weight, *options):
            raise ValueError(
                f"conv_transpose_nd() does not support {tuple(x.shape)}, {x.dtype}, "
                f"weight {tuple(weight.shape)}, stride {stride}, padding {padding}, "
                f"output_padding {output_padding}, groups {groups}, dilation "
                f"{dilation}; see supports_conv_transposed()"
            )
        axes = plan_axes(
            x.shape[2:], weight.shape[2:], stride, padding, output_padding, dilation
        )
        call = _build(
            x.shape[2:],
            weight.detach().to(dtype=x.dtype, device=x.device),
            None if bias is None else bias.detach().to(dtype=x.dtype, device=x.device),
            axes,
            groups,
        )
        cache = ConvTransposedCache(key, call)
    out = cache.call(x)
    return out, cache if cache_prepacked_weights() else None


def conv_transposed(
    x: Tensor, layer: nn.Module, cache: ConvTransposedCache | None = None
) -> tuple[Tensor, ConvTransposedCache | None]:
    """:func:`conv_transpose_nd` with the parameters and config of an
    ``nn.ConvTranspose{1,2,3}d``; the layer itself runs what that doesn't support."""
    options = (layer.stride, layer.padding, layer.output_padding, layer.groups)
    options += (layer.dilation,)
    weight = layer.weight
    known = cache is not None and cache.key[2:4] == (x.shape, x.dtype)
    if x.dtype != weight.dtype or not (
        known or supports_conv_transposed(x, weight, *options)
    ):
        return layer(x), cache
    return conv_transpose_nd(x, weight, layer.bias, *options, cache=cache)
