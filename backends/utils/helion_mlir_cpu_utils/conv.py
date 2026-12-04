"""Convolutions on AMX: a GEMM per run of output positions.

:func:`conv_nd` is a convolution of 1 to 3 spatial dims as
``torch.nn.functional`` defines it. It is built on :func:`correlation`, a sum over
taps at explicit offsets into an input that is already padded:

    out[n, g, :, o] = bias[g] + sum over taps t of w[g, t] @ x[n, g, :, o * stride + offset_t]

Per output tile (all of a group's output channels by positions along the last
spatial dim) the weights are GEMM's A and the input is its B. The inputs of all taps
are packed into AMX's VNNI layout and stacked in a private buffer, so that they are
one contraction, whose accumulator stays in AMX tiles over all of K. Rows of the
result are output channels and its columns contiguous positions: the tile is stored
as it is.

Two kernels do this. :func:`_correlate_rows` computes a whole output row per tile:
it packs each input row under the window once, and the taps along the last dim are
shifted copies of it. Output rows too long for a tile run :func:`_correlate_runs`,
which splits them into runs and packs the input tile of every tap.

Interface of :func:`correlation` and its parts, in index order:

- input: a contiguous ``[N, G * ICg, D, H, W]`` (or fewer spatial dims), padded: no
  tap reads past its end, except along the last dim, where :func:`correlation` adds
  the zeros that are missing;
- ``taps``: one offset per spatial dim and tap, all static and at least 0, with
  the dilation multiplied in, in any order and spacing;
- tap weights: ``[G, T, OCg, ICg]``, in the order of the taps; :func:`pack_taps`
  makes them the kernels' A;
- output: a contiguous ``[N, G * OCg, *O]``; ``bias`` is ``[G * OCg]``.

Other kernels that read their taps this way use the same device code for a tile's
accumulator ``[OCg, run]``: :func:`stack_taps`, then ``F.pad`` by the layout's
zeros as a statement of the kernel's own (inside a helper, it fixes the run's
symbolic size), then :func:`tap_product` (see :func:`_correlate_runs`).
"""

from __future__ import annotations

import itertools
import math
import os
from typing import TYPE_CHECKING
from typing import Callable
from typing import NamedTuple

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
from helion_mlir_backend import output_pool
import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F

from .linear import _parameter_key
from .linear import _storage_refs
from .linear import cache_prepacked_weights
from .window import bound_kernel
from .window import pad_nd
from .window import per_axis

if TYPE_CHECKING:
    from collections.abc import Sequence

_DTYPES = (torch.bfloat16, torch.float32)
# K elements of an AMX step: a tile of 16 pairs.
_STEP = 32
# Rows of an AMX register block: output channels of a group are padded to whole
# blocks (one tile if they fit it), as a partial one is compiled to much code.
_BLOCK_M = 32
# Columns of an AMX register block (two tiles): a run is whole blocks.
_BLOCK_N = 32
# A whole output row is one tile while its f32 accumulator and its packed taps are
# within this many bytes each, half of a core's L2 cache: 1 MiB is also the limit of
# the compiler's stack buffers.
_MAX_ROW_BYTES = 1 << 20
# And while it has at most this many outputs: a row is compiled as one block, in a time
# that grows faster than its length. Few channels reach it, with rows that were joined.
_MAX_ROW = 1536


def _vnni(tile: Tensor, pairs: int) -> Tensor:
    """``[2 * pairs, N]`` in AMX's VNNI layout ``[pairs, N, 2]``."""
    return tile.reshape(pairs, 2, tile.size(1)).permute(0, 2, 1)


def stack_taps(
    x: Tensor,
    n: int,
    g: int,
    d: int,
    h: int,
    run: object,
    taps: tuple[tuple[int, int, int], ...],
    layout: tuple[int, ...],
    stride: int = 1,
) -> Tensor:
    """The tiles of ``x`` ``[N, G, ICg, D, H, W]`` that ``taps`` read for a run of
    output positions, stacked: at batch ``n``, group ``g``, plane ``d``, row ``h``
    (strides multiplied in) and the tile ``run``, each plus the tap's offsets;
    ``layout`` from :func:`taps_layout`. B of :func:`tap_product`, once padded.
    With a ``stride`` along the run, ``x``'s last dim is viewed as ``[W / stride,
    stride]``."""
    tiles = []
    for t in taps:
        last = [run.index + t[2] // stride] + [t[2] % stride] * (stride > 1)
        tiles.append(hl.load(x, [n, g, slice(None), d + t[0], h + t[1], *last]))
    if not layout:
        return torch.stack(tiles)
    blocks, pairs, k, pad = layout
    if pad is None:
        # Each tap's channels are whole AMX steps: a tap is a block of pairs.
        return torch.stack([_vnni(tile, pairs) for tile in tiles])
    b = torch.stack(tiles)
    return b.reshape(k, b.size(2))


def tap_product(w: Tensor, b: Tensor, layout: tuple[int, ...]) -> Tensor:
    """The contraction of one group's packed weights (``w`` of :func:`pack_taps`)
    with the stacked taps, ``[OCg, run]``; add it to an f32 accumulator."""
    if not layout:
        return torch.einsum("tmc,tcn->mn", w, b)
    blocks, pairs, _, pad = layout
    if pad is not None:
        b = b.reshape(blocks, pairs, 2, b.size(1)).permute(0, 1, 3, 2)
    return torch.einsum("tmcv,tcnv->mn", w, b)


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[]))
def _correlate_runs(
    x: Tensor,
    w: Tensor,
    bias: Tensor | None,
    taps: hl.constexpr,
    stride_d: hl.constexpr,
    stride_h: hl.constexpr,
    stride_w: hl.constexpr,
    run_size: hl.constexpr,
    layout: hl.constexpr,
    k_pad: hl.constexpr,
    m_pad: hl.constexpr,
    out: Tensor,
) -> Tensor:
    """:func:`correlation` by runs: ``x`` ``[N, G, ICg, D, H, W]`` (``[.., W /
    stride_w, stride_w]`` with a stride along the runs), ``out`` ``[N, G, OCg, OD, OH,
    OW]``, ``bias`` ``[G, OCg]``."""
    n, g, _, od, oh, ow = out.shape
    for tn, tg, td, th, run in hl.tile(
        [n, g, od, oh, ow], block_size=[1, 1, 1, 1, run_size]
    ):
        b = stack_taps(
            x,
            tn.begin,
            tg.begin,
            td.begin * stride_d,
            th.begin * stride_h,
            run,
            taps,
            layout,
            stride_w,
        )
        acc = hl.zeros([w.size(2), run], dtype=torch.float32)
        if x.dtype == torch.float32:
            acc = acc + tap_product(w[tg.begin, :, :, :], b, layout)
        elif k_pad > 0:
            padded = F.pad(b, (0, 0, 0, k_pad))
            acc = acc + tap_product(w[tg.begin, :, :, :, :], padded, layout)
        else:
            acc = acc + tap_product(w[tg.begin, :, :, :, :], b, layout)
        if bias is not None:
            acc = acc + bias[tg.begin, :, None]
        if m_pad > 0:
            rows = F.pad(acc, (0, 0, 0, -m_pad))
            out[tn.begin, tg.begin, :, td.begin, th.begin, run] = rows.to(x.dtype)
        else:
            out[tn.begin, tg.begin, :, td.begin, th.begin, run] = acc.to(x.dtype)
    return out


def _columns(row: Tensor, channels: int, cols: int, phases: int) -> Tensor:
    """A row ``[C, cols * phases]`` as it is, or with several ``phases`` ``[phases,
    C, cols]``: every ``phases``-th column, from each of the first ones on."""
    if phases == 1:
        return row
    return row.reshape(channels, cols, phases).permute(2, 0, 1)


def _vnni_phases(flat: Tensor, pairs: int, cols: int, phases: int) -> Tensor:
    """``[(phases,) 2 * pairs, cols]`` in AMX's VNNI layout."""
    if phases == 1:
        return flat.reshape(pairs, 2, cols).permute(0, 2, 1)
    return flat.reshape(phases, pairs, 2, cols).permute(0, 1, 3, 2)


def _shifted_product(
    packed: Tensor, w: Tensor, span: tuple, product: tuple[int, ...]
) -> Tensor:
    """The accumulator of one ``span`` of a row (its outputs and, per shift, the crop
    of the packed rows): the shifted ``packed`` input rows stacked to all of K, times
    the weights."""
    n, shifts = span
    k, k_pad, blocks, block_k = product
    b = torch.stack([F.pad(packed, shift) for shift in shifts])
    acc = hl.zeros([w.size(1), n], dtype=torch.float32)
    if packed.dtype == torch.bfloat16:
        if k_pad or blocks != len(shifts):
            # Reshapes that only merge or only split dims read the stack in place.
            b = b.reshape(k // 2, n, 2)
            if k_pad:
                b = F.pad(b, (0, 0, 0, 0, 0, k_pad // 2))
        b = b.reshape(blocks, block_k // 2, n, 2)
        acc = acc + torch.einsum("tmcv,tcnv->mn", w, b)
    else:
        b = b.reshape(blocks, block_k, n)
        acc = acc + torch.einsum("tmc,tcn->mn", w, b)
    return acc


@helion.kernel(backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[]))
def _correlate_rows(
    x: Tensor,
    w: Tensor,
    bias: Tensor | None,
    rows: hl.constexpr,
    stride_d: hl.constexpr,
    stride_h: hl.constexpr,
    phases: hl.constexpr,
    row_pad: hl.constexpr,
    cols: hl.constexpr,
    by_row: hl.constexpr,
    channels: hl.constexpr,
    flat_shape: hl.constexpr,
    odd_pad: hl.constexpr,
    pairs: hl.constexpr,
    rows_dim: hl.constexpr,
    product: hl.constexpr,
    main: hl.constexpr,
    main_end: hl.constexpr,
    main_crop: hl.constexpr,
    last: hl.constexpr,
    last_start: hl.constexpr,
    last_crop: hl.constexpr,
    ow: hl.constexpr,
    out: Tensor,
) -> Tensor:
    """:func:`correlation` with a whole output row per tile, for taps that are all
    pairs of one of ``rows`` (offsets into planes and rows) and a shift along the
    last dim.

    ``x`` ``[N, G, ICg, D, H, W]``, ``out`` ``[N, G, OCg, OD, OH, OW]``, ``bias``
    ``[G, OCg]``. K runs over the shifts, the rows and the channels. The first
    ``main_end`` outputs are the span ``main``, those from ``last_start`` on, if any,
    ``last``: a whole register block too, so it starts with outputs of ``main``."""
    n, g, _, od, oh, _ = out.shape
    for tn, tg, td, th in hl.tile([n, g, od, oh], block_size=[1, 1, 1, 1]):
        d, h = td.begin * stride_d, th.begin * stride_h
        if by_row:
            # Pairs of channels: each row is packed straight from the input.
            packed = torch.stack(
                [
                    _vnni(
                        F.pad(x[tn.begin, tg.begin, :, d + r[0], h + r[1], :], row_pad),
                        channels // 2,
                    )
                    for r in rows
                ]
            ).reshape(pairs, cols, 2)
        else:
            # Columns of a stride apart are adjacent: ``phases`` rows of each input
            # row, one per first column.
            split = torch.stack(
                [
                    _columns(
                        F.pad(x[tn.begin, tg.begin, :, d + r[0], h + r[1], :], row_pad),
                        channels,
                        cols,
                        phases,
                    )
                    for r in rows
                ],
                dim=rows_dim,
            )
            if x.dtype == torch.bfloat16:
                # Pairs over the rows and channels.
                flat = F.pad(split.reshape(flat_shape), odd_pad)
                packed = _vnni_phases(flat, pairs, cols, phases)
            else:
                packed = split.reshape(flat_shape)
        if x.dtype == torch.bfloat16:
            wg = w[tg.begin, :, :, :, :]
        else:
            wg = w[tg.begin, :, :, :]
        y = _shifted_product(packed, wg, main, product)
        if bias is not None:
            y = y + bias[tg.begin, :, None]
        y = F.pad(y, main_crop)
        out[tn.begin, tg.begin, :, td.begin, th.begin, 0:main_end] = y.to(x.dtype)
        if last_start < ow:
            z = _shifted_product(packed, wg, last, product)
            if bias is not None:
                z = z + bias[tg.begin, :, None]
            z = F.pad(z, last_crop)
            out[tn.begin, tg.begin, :, td.begin, th.begin, last_start:ow] = z.to(
                x.dtype
            )
    return out


def taps_layout(weight: Tensor) -> tuple[int | None, ...]:
    """How :func:`pack_taps` lays out tap weights ``[G, T, OCg, ICg]``: blocks of K,
    AMX K pairs of a block, elements of K, and the zeros padding it, ``None`` if a
    block is a tap; ``()`` for f32. Static in the kernels.

    K runs over the taps and their channels. A block is a tap if its channels are
    whole AMX steps, else one step, with zeros past the last tap.
    """
    if weight.dtype != torch.bfloat16:
        return ()
    _, t, _, ic = map(int, weight.shape)
    if ic % _STEP == 0:
        return t, ic // 2, t * ic, None
    blocks = -(-t * ic // _STEP)
    return blocks, _STEP // 2, t * ic, blocks * _STEP - t * ic


def pack_taps(weight: Tensor) -> Tensor:
    """Tap weights ``[G, T, OCg, ICg]`` as the kernels' A: for bf16 blocks of K
    pairs ``[G, B, OCg, P, 2]`` (:func:`taps_layout`), for f32 the weights
    themselves, contiguous."""
    layout = taps_layout(weight)
    if not layout:
        return weight.contiguous()
    g, _, oc, _ = weight.shape
    blocks, pairs, k, pad = layout
    flat = weight.transpose(1, 2).reshape(g, oc, k)
    flat = F.pad(flat, (0, pad or 0))
    return flat.reshape(g, oc, blocks, pairs, 2).transpose(1, 2).contiguous()


def run_tile(ow: int, stride: int = 1) -> int:
    """Positions of a run: whole register blocks, at most 128; the largest whose
    runs cover ``ow`` positions with the fewest past the end. One block with a
    ``stride``: a partial run is then packed element by element, and the thread
    that gets it holds up the others."""
    if stride > 1:
        return _BLOCK_N
    sizes = [size for size in (128, 96, 64, 32) if size <= ow]
    return min(sizes or [_BLOCK_N], key=lambda size: -(-ow // size) * size)


class _Taps(NamedTuple):
    """Taps as all pairs of ``rows`` and ``shifts``, their weights ``[G, shifts,
    OCg, rows, ICg]``."""

    rows: tuple[tuple[int, int], ...]
    shifts: tuple[int, ...]
    weight: Tensor


def _split_taps(
    weight: Tensor, offsets: tuple[tuple[int, int, int], ...]
) -> _Taps | None:
    """``offsets`` as rows and shifts, if they are all pairs of them."""
    rows = tuple(sorted({(d, h) for d, h, _ in offsets}))
    shifts = tuple(sorted({w for _, _, w in offsets}))
    index = {tap: i for i, tap in enumerate(offsets)}
    if len(index) != len(offsets) or len(offsets) != len(rows) * len(shifts):
        return None
    order = [index[(*row, shift)] for shift in shifts for row in rows]
    g, t, oc, ic = weight.shape
    split = weight[:, order].reshape(g, len(shifts), len(rows), oc, ic)
    return _Taps(rows, shifts, split.transpose(2, 3))


def _row_values(
    taps: _Taps,
    ow: int,
    width: int,
    stride: tuple[int, int, int],
    last_pad: int,
    m_pad: int,
) -> tuple[dict[str, object], Tensor]:
    """The constexpr arguments of :func:`_correlate_rows` for inputs ``width`` long
    and ``ow`` outputs of a row, and its packed weights."""
    rows, shifts, weight = taps
    g, q, oc, r, ic = weight.shape
    bf16 = weight.dtype == torch.bfloat16
    phases = stride[2]
    # Whole register blocks; the last one overlaps, so that nothing is padded or
    # cropped (but for rows shorter than a block).
    main_n = max(ow // _BLOCK_N * _BLOCK_N, _BLOCK_N)
    last_start = ow if ow <= main_n else ow - _BLOCK_N
    cols = max(s // phases for s in shifts) + max(ow, main_n)
    cols = max(cols, -(-(width + last_pad) // phases))
    by_row = bf16 and ic % 2 == 0 and phases == 1
    if not by_row or (width + last_pad) % _BLOCK_N:
        cols = -(-cols // _BLOCK_N) * _BLOCK_N
    row_pad = (last_pad, cols * phases - width - last_pad)

    # The channels of all rows, in whole pairs.
    even = r * ic + (r * ic) % 2 if bf16 else r * ic

    def crop(start: int, n: int, shift: int) -> tuple[int, ...]:
        first, phase = divmod(shift, phases)
        first += start
        sides = (-first, first + n - cols)
        sides = (0, 0, *sides) if bf16 else sides
        return sides if phases == 1 else (*sides, 0, 0, -phase, phase + 1 - phases)

    k = q * even
    flat = F.pad(weight.reshape(g, q, oc, r * ic), (0, even - r * ic))
    if bf16:
        # A block is a shift if that is whole AMX steps: nothing to merge or pad.
        block_k = even if even % _STEP == 0 else _STEP
        # At least two steps: a part of a single one, of one block of output channels,
        # isn't rewritten to AMX.
        blocks = max(-(-k // block_k), 2 if block_k == _STEP else 1)
        k_pad = blocks * block_k - k
        flat = F.pad(flat.transpose(1, 2).reshape(g, oc, k), (0, k_pad))
        w = flat.reshape(g, oc, blocks, block_k // 2, 2).transpose(1, 2).contiguous()
    else:
        blocks, block_k, k_pad, w = q, even, 0, flat.contiguous()
    flat_shape = (r * ic, cols) if phases == 1 else (phases, r * ic, cols)

    def span(start: int, n: int) -> tuple[int, tuple[tuple[int, ...], ...]]:
        return n, tuple(crop(start, n, shift) for shift in shifts)

    values = {
        "rows": rows,
        "stride_d": stride[0],
        "stride_h": stride[1],
        "phases": phases,
        "row_pad": row_pad,
        "cols": cols,
        "by_row": by_row,
        "channels": ic,
        "flat_shape": flat_shape,
        "odd_pad": (0, 0, 0, even - r * ic),
        "pairs": even // 2,
        "rows_dim": 0 if phases == 1 else 1,
        "product": (k, k_pad, blocks, block_k),
        "main": span(0, main_n),
        "main_end": min(main_n, ow),
        "main_crop": (0, min(0, ow - main_n), 0, -m_pad),
        "last": span(last_start, _BLOCK_N) if last_start < ow else (),
        "last_start": last_start,
        "last_crop": (0, 0, 0, -m_pad),
        "ow": ow,
    }
    return values, w


def correlation(
    weight: Tensor,
    taps: Sequence[Sequence[int]],
    out_sizes: Sequence[int],
    bias: Tensor | None = None,
    stride: Sequence[int] | None = None,
    last_pad: int = 0,
) -> Callable[[Tensor], Tensor]:
    """A callable computing the sum over ``taps`` of an input ``[N, G * ICg, *S]``
    in the module docstring's interface, ``[N, G * OCg, *out_sizes]``, with the
    weights packed here, once. ``last_pad`` zeros go before the first element of
    the last dim; the offsets count them."""
    spatial = len(out_sizes)
    unit = (1,) * (3 - spatial)
    stride = unit + tuple(stride or (1,) * spatial)
    out3 = unit + tuple(map(int, out_sizes))
    offsets = tuple((0,) * (3 - spatial) + tuple(map(int, t)) for t in taps)
    g, t, oc, ic = map(int, weight.shape)
    assert t == len(offsets), "one offset per tap"
    m_pad = 0
    m_block = _BLOCK_M if oc > _BLOCK_M // 2 else _BLOCK_M // 2
    if weight.dtype == torch.bfloat16 and oc % m_block:
        # Rows of zero weights, not stored.
        m_pad = -oc % m_block
        weight = F.pad(weight, (0, 0, 0, m_pad))
        if bias is not None:
            bias = F.pad(bias.reshape(g, oc), (0, m_pad))
    bias2 = None if bias is None else bias.reshape(g, oc + m_pad).float().contiguous()
    n_out = -(-out3[2] // _BLOCK_N) * _BLOCK_N
    tile_bytes = max((oc + m_pad) * n_out * 4, t * ic * n_out * 2)
    # A run can't be shorter than a register block.
    fits = tile_bytes <= _MAX_ROW_BYTES and out3[2] <= _MAX_ROW
    by_rows = fits or out3[2] <= _BLOCK_N
    split = _split_taps(weight, offsets) if by_rows else None

    def runs_plan(width: int) -> tuple[object, tuple[object, ...]]:
        layout = taps_layout(weight)
        k_pad = layout[3] or 0 if layout else 0
        values = (offsets, *stride, run_tile(out3[2], stride[2]))
        values += (layout, k_pad, m_pad)
        return _correlate_runs, pack_taps(weight), values

    def rows_plan(width: int) -> tuple[object, tuple[object, ...]]:
        values, w = _row_values(split, out3[2], width, stride, last_pad, m_pad)
        return _correlate_rows, w, tuple(values.values())

    # Elements along the last dim that the taps read, the padding before it included.
    read = (out3[2] - 1) * stride[2] + max(w for _, _, w in offsets) + 1
    plans: dict[int, tuple[object, Tensor, tuple[object, ...]]] = {}

    def call(x: Tensor) -> Tensor:
        if split is None:
            # Runs are read in place: the padding, and whole strides, as a copy.
            width = int(x.shape[-1]) + last_pad
            whole = -(-max(width, read) // stride[2]) * stride[2]
            zeros = (0,) * (spatial - 1)
            x = pad_nd(x, (*zeros, last_pad), (*zeros, whole - width))
        n, width = int(x.shape[0]), int(x.shape[-1])
        x6 = x.contiguous().view(n, g, ic, *unit, *x.shape[2:])
        if split is None and stride[2] > 1:
            x6 = x6.unflatten(-1, (-1, stride[2]))
        out = output_pool.empty((n, g, oc, *out3), dtype=x.dtype, device=x.device)
        if width not in plans:
            plan = (runs_plan if split is None else rows_plan)(width)
            plans[width] = (*plan, tuple(map(hl.constexpr, plan[2])))
        kernel, w, values, consts = plans[width]
        key = (kernel, x6.shape, w.shape, out.shape, bias2 is None, x.dtype, x.device)
        bound = bound_kernel(
            (*key, *values), lambda: kernel.bind((x6, w, bias2, *consts, out))
        )
        bound(x6, w, bias2, *consts, out)
        return out.view(n, g * oc, *out3[3 - spatial :])

    return call


class ConvCache(NamedTuple):
    key: tuple
    call: Callable[[Tensor], Tensor]
    """The convolution of inputs of the key's shape, weights packed."""
    sources: tuple[object, ...] = ()
    """``_storage_refs`` of the parameters, for the key."""


def _convolution(
    x_shape: Sequence[int],
    weight: Tensor,
    bias: Tensor | None,
    stride: tuple[int, ...],
    padding: tuple[int, ...],
    dilation: tuple[int, ...],
    groups: int,
) -> Callable[[Tensor], Tensor]:
    """The convolution of inputs of ``x_shape``."""
    n, channels, *lengths = map(int, x_shape)
    oc, ic, *sizes = map(int, weight.shape)
    out_sizes = [
        (length + 2 * p - d * (k - 1) - 1) // s + 1
        for length, p, d, k, s in zip(
            lengths, padding, dilation, sizes, stride, strict=True
        )
    ]
    # The last dim is padded by the kernel, in its packed rows.
    leading = (*padding[:-1], 0)
    last_pad = padding[-1]
    viewed = [length + 2 * p for length, p in zip(lengths, leading, strict=True)]
    out, stride, dilation = list(out_sizes), list(stride), list(dilation)
    # A last dim of kernel size 1 is part of the rows of the dim before it.
    while (
        len(sizes) > 1 and last_pad == 0 and sizes[-1] == stride[-1] == stride[-2] == 1
    ):
        length = viewed.pop()
        for per_dim in (sizes, stride, dilation, out):
            per_dim.pop()
        viewed[-1] *= length
        out[-1] *= length
        dilation[-1] *= length
    taps = [
        [i * d for i, d in zip(position, dilation, strict=True)]
        for position in itertools.product(*map(range, sizes))
    ]
    tap_weights = (
        weight.reshape(groups, oc // groups, ic, math.prod(sizes))
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    run = correlation(tap_weights, taps, out, bias, stride, last_pad)

    def call(x: Tensor) -> Tensor:
        if any(leading):
            x = pad_nd(x, leading, leading)
        return run(x.contiguous().view(n, channels, *viewed)).view(n, oc, *out_sizes)

    return call


def conv_nd(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    dilation: int | Sequence[int] = 1,
    groups: int = 1,
    cache: ConvCache | None = None,
) -> tuple[Tensor, ConvCache | None]:
    """``F.conv1d/2d/3d`` of a bf16, f32 or (computed in f32) f16 ``x`` ``[N, C, *S]``,
    and the cache to pass to the next call: the weights are packed once and reused until the
    parameters, the input's shape or the config change, as :func:`~.linear.linear`
    does; ``HELION_MLIR_CACHE_PREPACKED_WEIGHTS=0`` packs them on every call."""
    if x.dtype == torch.float16:
        config = (stride, padding, dilation, groups)
        out, cache = conv_nd(x.float(), weight, bias, *config, cache)
        return out.to(x.dtype), cache
    spatial = weight.dim() - 2
    key = (
        _parameter_key(weight),
        _parameter_key(bias),
        tuple(x.shape),
        x.dtype,
        x.device,
        stride,
        padding,
        dilation,
        groups,
        os.environ.get("OMP_NUM_THREADS"),
    )
    if cache is None or cache.key != key:
        if x.dtype not in _DTYPES or spatial not in (1, 2, 3):
            raise ValueError(
                f"conv_nd() expects a floating-point type of 16 or 32 bits and 1 to 3 spatial dims, "
                f"got {x.dtype} and a weight {tuple(weight.shape)}"
            )
        call = _convolution(
            tuple(map(int, x.shape)),
            weight.detach().to(dtype=x.dtype, device=x.device),
            None if bias is None else bias.detach().to(dtype=x.dtype, device=x.device),
            per_axis(stride, spatial),
            per_axis(padding, spatial),
            per_axis(dilation, spatial),
            groups,
        )
        cache = ConvCache(key, call, _storage_refs(weight, bias))
    out = cache.call(x)
    return out, cache if cache_prepacked_weights() else None


def conv_layer(
    x: Tensor, layer: nn.Conv1d | nn.Conv2d | nn.Conv3d, cache: ConvCache | None = None
) -> tuple[Tensor, ConvCache | None]:
    """``layer(x)`` by :func:`conv_nd`, and the cache to pass to the next call. Calls
    the layer itself for what it doesn't cover: other dtypes and devices, inputs
    without a batch dim or elements, padding other than a number of zeros."""
    if (
        x.dtype not in (*_DTYPES, torch.float16)
        or x.dtype != layer.weight.dtype
        or x.device.type != "cpu"
        or x.dim() != layer.weight.dim()
        or x.shape[1] != layer.in_channels
        or x.numel() == 0
        or isinstance(layer.padding, str)
        or layer.padding_mode != "zeros"
    ):
        return layer(x), cache
    axes = x.dim() - 2
    stride, padding, dilation = (
        per_axis(v, axes) for v in (layer.stride, layer.padding, layer.dilation)
    )
    sizes = zip(x.shape[2:], padding, dilation, layer.kernel_size, strict=True)
    if any(n + 2 * p <= d * (k - 1) for n, p, d, k in sizes):
        return layer(x), cache  # raises
    out, cache = conv_nd(
        x, layer.weight, layer.bias, stride, padding, dilation, layer.groups, cache
    )
    if x.dim() > 3 and not x.is_contiguous():
        # As torch: a channels-last input gives a channels-last output.
        last = torch.channels_last if x.dim() == 4 else torch.channels_last_3d
        if x.is_contiguous(memory_format=last):
            out = out.contiguous(memory_format=last)
    return out, cache
