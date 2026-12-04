"""Transposed convolution of ``[N, C, *S]`` as plain correlations.

Along an axis with stride ``s``, output ``o = j * s + phase`` collects the taps ``k``
with ``(k * d - phase - p) % s == 0``, each from input ``j - (k * d - phase - p) / s``.
So the outputs of one phase are a stride-1 correlation of the zero-padded input with
every ``s / gcd(s, d)``-th tap of the kernel, and the output interleaves the phases.
"""

from __future__ import annotations

import itertools
import math
import os
from typing import TYPE_CHECKING
from typing import NamedTuple

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
from helion_mlir_backend import output_pool
import torch
from torch import Tensor
import torch.nn.functional as F

from .conv import _BLOCK_M
from .conv import _BLOCK_N
from .conv import _STEP
from .conv import _vnni
from .conv import correlation
from .conv import pack_taps
from .linear import _parameter_key
from .linear import _storage_refs
from .linear import cache_prepacked_weights
from .window import call_bound
from .window import in_format_of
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


@helion.kernel(backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[]))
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
    for tn, tg, td, th, to in hl.tile(
        [n, g, od, oh, ow], block_size=[1, 1, 1, 1, run * len(phases)]
    ):
        if td.begin % stride_d == phase_d:
            if th.begin % stride_h == phase_h:
                # (The last run may read past the input. It's only for outputs past the
                # end of the row, which the store cuts.)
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


@helion.kernel(backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[]))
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
    for tn, tg, td, th in hl.grid([n, g, od, oh]):
        if td % stride_d == phase_d:
            if th % stride_h == phase_h:
                tiles = _tiles(
                    x,
                    tn,
                    tg,
                    td // stride_d,
                    th // stride_h,
                    taps,
                    None,
                    run,
                )
                out[tn, tg, :, td, th, :] = _interleave(
                    w[tg, :, :, :, :],
                    tiles,
                    bias[tg, :, :],
                    phases,
                    cut,
                    x.dtype,
                )
    return out


@helion.kernel(backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[]))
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
    for tn, tg, td, th in hl.grid([n, g, od, oh]):
        if td % stride_d == phase_d:
            if th % stride_h == phase_h:
                row = bias[tg, :, :].expand(bias.size(1), ow)
                out[tn, tg, :, td, th, :] = row.to(out.dtype)
    return out


def row_run(count: int, weight: Tensor, groups: int) -> int:
    """Outputs per phase that a whole row of ``count`` takes in one tile, in whole
    AMX register blocks; 0 for a row that is made in runs."""
    block = _min_run(weight, groups)
    run = -(-count // block) * block
    return run if run <= _MAX_ROW else 0


def _min_run(weight: Tensor, groups: int) -> int:
    """One AMX register block of outputs, or two in bf16 where one would hold a whole
    contraction, or the rest of one, without a loop: much and slow code."""
    ic, oc = weight.shape[0] // groups, weight.shape[1]
    small = oc <= _BLOCK_M or 0 < oc % _BLOCK_M <= _BLOCK_M // 2
    if weight.dtype == torch.bfloat16 and ic < _STEP and small:
        return 2 * _BLOCK_N
    return _BLOCK_N


def _strided_calls(
    weight: Tensor, bias: Tensor, axes: Sequence[AxisPlan], groups: int
) -> list[Callable[[Tensor, Tensor], object]]:
    """Calls that fill ``out`` ``[N, G, OCg, *3 sizes]`` from the padded ``x``
    ``[N, G, ICg, *3 sizes]``, one per phase of the rows."""
    rows, run_axis = axes[:2], axes[2]
    stride = run_axis.stride
    longest = run_axis.phases[0].count
    whole = row_run(longest, weight, groups)
    # Whole AMX columns of every phase; fewer where a tile holds more phases, unless
    # it is a single AMX tile of each: those are compiled to much code.
    oc = weight.shape[1]
    run = whole or (64 if stride < 3 or oc < 2 * _BLOCK_M else 32)
    # Rows of zero weights up to whole AMX tiles: a partial one is compiled to much
    # code. They are cut from the accumulator.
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
            calls.append(
                lambda x, out, n=strides: call_bound(_bias_kernel, (bias, out), n)
            )
            continue
        w = torch.cat(blocks, 1).contiguous()
        numbers = (tuple(taps), tuple(phases), run)
        if whole:
            numbers += (run * stride - run_axis.size,)
            kernel = _row_kernel
        else:
            kernel = _run_kernel
        numbers += strides
        calls.append(
            lambda x, out, w=w, n=numbers, k=kernel: call_bound(k, (x, w, bias, out), n)
        )
    return calls


@helion.kernel(backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[]))
def _pack_planes_kernel(
    x: Tensor,
    z: Tensor,
    low_d: hl.constexpr,
    low_h: hl.constexpr,
    low_w: hl.constexpr,
    channels: hl.constexpr,
) -> Tensor:
    """``x`` ``[N, C, D, H, W]`` in AMX's VNNI layout ``z`` ``[N, planes, pairs, rows,
    W + low_w, 2]``: every row starts with ``low_w`` zeros, and whole rows and planes
    of zeros come before the input's. ``channels`` zero channels are added."""
    n, ic, d, h, w = x.shape
    _, planes, pairs, rows, width, _ = z.shape
    hl.specialize(ic)
    hl.specialize(w)
    hl.specialize(pairs)
    hl.specialize(width)
    for tn, td, th in hl.grid([n, planes, rows]):
        inside = min(
            td - low_d,
            d + low_d - 1 - td,
            th - low_h,
            h + low_h - 1 - th,
        )
        if inside >= 0:
            row = x[tn, :, td - low_d, th - low_h, :]
            padded = F.pad(row, (low_w, 0, 0, channels))
            z[tn, td, :, th, :, :] = _vnni(padded, pairs)
        else:
            z[tn, td, :, th, :, :] = hl.zeros([pairs, width, 2], dtype=x.dtype)
    return z


def _rounded(acc: Tensor, bias: Tensor, dtype: torch.dtype) -> Tensor:
    """The channels that ``bias`` has of ``acc``, plus ``bias``."""
    if acc.size(0) != bias.size(0):
        acc = _part(acc, 0, bias.size(0))
    return (acc + bias).to(dtype)


@helion.kernel(backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[]))
def _plane_runs_kernel(
    z: Tensor,
    w: Tensor,
    bias: Tensor,
    out: Tensor,
    shifts: hl.constexpr,
    first: hl.constexpr,
    last: hl.constexpr,
    depth: hl.constexpr,
    groups: hl.constexpr,
    run: hl.constexpr,
    start: hl.constexpr,
    end: hl.constexpr,
) -> Tensor:
    """Outputs ``[start, end)`` of every ``depth``-th plane of ``out`` ``[N, OC, OD, L]``
    from ``first`` on. ``z`` ``[N * groups, depth, pairs, L + .., 2]`` holds packed
    planes as groups, the ``depth`` planes under each of those outputs: they and the
    channels are K. One contraction per tap along rows and columns, at its shift, all
    read in place."""
    n, _, _, _ = out.shape
    for tn, td, to in hl.tile(
        [0, first, start], [n, last, end], block_size=[1, depth, run]
    ):
        acc = hl.zeros([w.size(2), to], dtype=torch.float32)
        for t in hl.static_range(len(shifts)):
            acc = acc + torch.einsum(
                "dmcv,dcnv->mn",
                w[t, :, :, :, :],
                z[
                    tn.begin * groups + td.begin // depth,
                    :,
                    :,
                    to.index + shifts[t],
                    :,
                ],
            )
        out[tn.begin, :, td.begin, to] = _rounded(acc, bias[:, :], out.dtype)
    return out


def _is_planes(sizes: Sequence[int], weight: Tensor, axes: Sequence[AxisPlan]) -> bool:
    """Whether :func:`_planes_call` covers a convolution without groups."""
    if len(axes) != 3 or weight.dtype != torch.bfloat16:
        return False
    depth, rows, columns = (len(a.phases[0].taps) for a in axes)
    oc = weight.shape[1]
    block = _BLOCK_M if oc > _BLOCK_M // 2 else _BLOCK_M // 2
    return (
        depth > 1
        and axes[1].size * axes[2].size >= 2 * _BLOCK_N
        and all(
            a.stride == 1 and a.low == a.high == a.size - s
            for a, s in zip(axes, sizes, strict=True)
        )
        and axes[0].low == depth - 1
        # (Helion can't type a cut of one contraction's runs.)
        and (rows * columns > 1 or oc % block == 0)
    )


def _planes_call(
    sizes: Sequence[int],
    weight: Tensor,
    bias: Tensor,
    axes: Sequence[AxisPlan],
) -> Callable[[Tensor], Tensor] | None:
    """The bf16 convolution of ``[N, C, *3 sizes]`` without groups, strides and
    padding, with the input packed once. ``None`` for what it doesn't cover.

    It's for large 3-D outputs with many taps, as of KernelBench's level 1 problems 58,
    61, 68 and 70, and for nothing else. The other 3-D convolutions are made in rows,
    with fewer and smaller kernels: those with padding, which would only cut this
    output, and those in f32.

    The zeros after a row are those before the next one, and the same holds for the
    rows of a plane. So an output plane is one run, at the pitch of the output's
    rows, and a tap along rows and columns is a shift of it."""
    if not _is_planes(sizes, weight, axes):
        return None
    depth = len(axes[0].phases[0].taps)
    size = axes[1].size * axes[2].size
    ic, oc = map(int, weight.shape[:2])
    (part,) = phase_parts(axes)
    row = axes[2].size
    order = sorted(
        range(len(part.offsets)),
        key=lambda i: part.offsets[i][1:] + part.offsets[i][:1],
    )
    shifts = tuple(
        part.offsets[i][1] * row + part.offsets[i][2] for i in order[::depth]
    )
    # Whole AMX tiles of K pairs and rows, with zero weights.
    pad_ic = -ic % _STEP
    block = _BLOCK_M if oc > _BLOCK_M // 2 else _BLOCK_M // 2
    taps = tap_weights(weight, 1, [part.kernel[i] for i in order])[0]
    taps = F.pad(taps, (0, pad_ic, 0, -oc % block))
    pairs = taps.shape[2] // 2
    w = taps.reshape(len(shifts), depth, taps.shape[1], pairs, 2).contiguous()
    # An accumulator of a few KB; runs of 2 blocks at least for half-height tiles.
    run = _BLOCK_N if w.shape[2] > _BLOCK_M else 2 * _BLOCK_N
    end = size // run * run
    tail = -(-(size - end) // _BLOCK_N) * _BLOCK_N
    if tail and w.shape[2] < _BLOCK_M:
        tail = run
    groups = -(-(axes[0].size + depth - 1) // depth)
    planes = groups * depth
    rows = -(-(size + max(shifts)) // row)
    low = tuple(a.low for a in axes)
    bias = bias.reshape(oc, 1)
    out_sizes = [a.size for a in axes]
    # Every plane has the groups that start with it: one call per residue.
    residues = [
        (first, first + -(-(out_sizes[0] - first) // depth) * depth)
        for first in range(min(depth, out_sizes[0]))
    ]

    def call(x: Tensor) -> Tensor:
        n = int(x.shape[0])
        x = x.contiguous()
        z = output_pool.empty(
            (n * planes + depth, pairs, rows * row, 2), dtype=x.dtype, device=x.device
        )
        packed = z[: n * planes].view(n, planes, pairs, rows, row, 2)
        call_bound(_pack_planes_kernel, (x, packed), (*low, pad_ic))
        out = output_pool.empty(
            (n, oc, out_sizes[0], size), dtype=x.dtype, device=x.device
        )
        for first, last in residues:
            under = z[first : first + n * planes]
            under = under.view(n * groups, depth, pairs, rows * row, 2)
            tensors = (under, w, bias, out)
            numbers = (shifts, first, last, depth, groups)
            if end:
                call_bound(_plane_runs_kernel, tensors, (*numbers, run, 0, end))
            if tail:
                last_run = (*numbers, tail, size - tail, size)
                call_bound(_plane_runs_kernel, tensors, last_run)
        return out.view(n, oc, *out_sizes)

    return call


class ConvTransposedCache(NamedTuple):
    key: tuple
    call: Callable[[Tensor], Tensor]
    """The transposed convolution of inputs of the key's shape, weights packed."""
    sources: tuple[object, ...] = ()
    """``_storage_refs`` of the parameters, for the key."""


def _is_correlation(weight: Tensor, axes: Sequence[AxisPlan], groups: int) -> bool:
    """Whether :func:`~.conv.correlation` makes the long rows of one phase."""
    plain = all(a.stride == 1 for a in axes)
    return plain and not row_run(axes[-1].phases[0].count, weight, groups)


def _build(
    sizes: Sequence[int],
    weight: Tensor,
    bias: Tensor | None,
    axes: Sequence[AxisPlan],
    groups: int,
) -> Callable[[Tensor], Tensor]:
    """The call for inputs ``[N, C, *sizes]``."""
    oc = weight.shape[1] * groups
    if groups == 1 and len(axes) == 3:
        zeros = weight.new_zeros(oc, dtype=torch.float32)
        plane_bias = zeros if bias is None else bias.float()
        if (planes := _planes_call(sizes, weight, plane_bias, axes)) is not None:
            return planes
    low, high = [a.low for a in axes], [a.high for a in axes]
    out_sizes = [a.size for a in axes]
    run = row_run(axes[-1].phases[0].count, weight, groups)
    if _is_correlation(weight, axes, groups):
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


# The kernels a call may need, in units of a small one. Beyond it, the first call
# would compile for much longer than any later one saves.
_MAX_KERNELS = 10


def _kernel_units(
    sizes: Sequence[int], weight: Tensor, axes: Sequence[AxisPlan], groups: int
) -> float:
    """What a first call has to compile: a kernel for every phase of the rows and
    columns before the last axis, with an input per tap. (The weights are of what
    the compiler needs for them.)"""
    if groups == 1 and _is_planes(sizes, weight, axes):
        depth, rows, columns = (len(a.phases[0].taps) for a in axes)
        # Runs and ends, for every plane modulo the depth of the kernel.
        return 2 * min(depth, axes[0].size) * (0.6 + rows * columns / 40)
    if _is_correlation(weight, axes, groups):
        return 1 + math.prod(len(a.phases[0].taps) for a in axes) / 10
    *rows, last = axes
    run = row_run(last.phases[0].count, weight, groups)
    taps = sum(len(phase.taps) for phase in last.phases)
    each_tap = 1 / 25 if run else 1 / 4
    # What an input of a phase adds if others have more or less of them, in runs: code
    # that grows with the square of the channels, unless those are halved down to one.
    ic = weight.shape[0] // groups
    uneven = 0.0
    if not run and ic < 2 * _STEP and ic & (ic - 1):
        uneven = ic**2 / (200 if weight.dtype == torch.float32 else 1000)
    # Interleaved phases of some rows only, with channels that aren't whole vectors,
    # are moved by element.
    oc = weight.shape[1]
    moved = 0
    if last.stride > 2 and oc > 8 and oc % 16 and any(a.stride > 1 for a in rows):
        moved = oc * (run or 2 * _BLOCK_N) * last.stride
    units = 0.0
    for part in phase_parts(rows):
        if contracted := len(part.kernel) * taps:
            units += 1 + contracted * each_tap + moved / 1000
            # (A phase of one input has no sum over them.)
            inputs = {len(part.kernel) * len(phase.taps) for phase in last.phases}
            if len(inputs - {0, 1}) > 1:
                units += contracted * uneven
        else:
            units += 0.5
    return units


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
    takes, of no more kernels than ``_MAX_KERNELS``."""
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
    if min(a.size for a in axes) < 1:
        return False
    return _kernel_units(x.shape[2:], weight, axes, groups) <= _MAX_KERNELS


def _config(x: Tensor, weight: Tensor, options: tuple[object, ...]) -> tuple:
    """What :func:`supports_conv_transposed` decides by."""
    return x.shape, x.dtype, x.device, weight.shape, str(options)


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
        _config(x, weight, options),
        _parameter_key(weight),
        _parameter_key(bias),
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
        cache = ConvTransposedCache(key, call, _storage_refs(weight, bias))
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
    known = cache is not None and cache.key[0] == _config(x, weight, options)
    if x.dtype != weight.dtype or not (
        known or supports_conv_transposed(x, weight, *options)
    ):
        return layer(x), cache
    out, cache = conv_transpose_nd(x, weight, layer.bias, *options, cache=cache)
    return in_format_of(x, out), cache
