"""Convolutions on AMX: a GEMM per run of output positions.

:func:`conv_nd` is a convolution of 1 to 3 spatial dims as
``torch.nn.functional`` defines it. It is built on :func:`correlation`, a sum over
taps at explicit offsets into an input that is already padded:

    out[n, g, :, o] = bias[g] + sum over taps t of w[g, t] @ x[n, g, :, o * stride + offset_t]

Per output tile (all of a group's output channels by a run of positions along the
last spatial dim) the weights are GEMM's A and the input is its B. The input tile
of every tap is packed into AMX's VNNI layout and stacked in a private buffer, so
that all taps are one contraction, whose accumulator stays in AMX tiles over all
of K. Rows of the result are output channels and its columns contiguous positions:
the tile is stored as it is.

Interface of :func:`correlation` and its parts, in index order:

- input: a contiguous ``[N, G * ICg, D, H, W]`` (or fewer spatial dims), padded: no
  tap reads past its end;
- ``taps``: one offset per spatial dim and tap, all static and at least 0, with
  the dilation multiplied in, in any order and spacing;
- tap weights: ``[G, T, OCg, ICg]``, in the order of the taps; :func:`pack_taps`
  makes them the kernels' A;
- output: a contiguous ``[N, G * OCg, *O]``; ``bias`` is ``[G * OCg]``.

Other kernels that read their taps this way use the same device code for a tile's
accumulator ``[OCg, run]``: :func:`stack_taps`, then ``F.pad`` by the layout's
zeros as a statement of the kernel's own (inside a helper, it fixes the run's
symbolic size), then :func:`tap_product` (see :func:`_correlate`).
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
import torch.nn.functional as F

from .linear import _parameter_key
from .linear import cache_prepacked_weights
from .window import bound_kernel
from .window import pad_nd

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
) -> Tensor:
    """The tiles of ``x`` ``[N, G, ICg, D, H, W]`` that ``taps`` read for a run of
    output positions, stacked: at batch ``n``, group ``g``, plane ``d``, row ``h``
    (strides multiplied in) and the tile ``run``, each plus the tap's offsets;
    ``layout`` from :func:`taps_layout`. B of :func:`tap_product`, once padded."""
    tiles = [
        hl.load(x, [n, g, slice(None), d + t[0], h + t[1], run.index + t[2]])
        for t in taps
    ]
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
def _correlate(
    x: Tensor,
    w: Tensor,
    bias: Tensor | None,
    taps: hl.constexpr,
    stride_d: hl.constexpr,
    stride_h: hl.constexpr,
    run_size: hl.constexpr,
    layout: hl.constexpr,
    k_pad: hl.constexpr,
    m_pad: hl.constexpr,
    out: Tensor,
) -> Tensor:
    """:func:`correlation` of stride 1 along the run: ``x`` ``[N, G, ICg, D, H, W]``,
    ``out`` ``[N, G, OCg, OD, OH, OW]``, ``bias`` ``[G, OCg]``."""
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


def run_tile(ow: int) -> int:
    """Positions of a run: whole register blocks, at most 128."""
    return min(128, max(ow // _BLOCK_N * _BLOCK_N, _BLOCK_N))


def correlation(
    weight: Tensor,
    taps: Sequence[Sequence[int]],
    out_sizes: Sequence[int],
    bias: Tensor | None = None,
    stride: Sequence[int] | None = None,
) -> Callable[[Tensor], Tensor]:
    """A callable computing the sum over ``taps`` of an input ``[N, G * ICg, *S]``
    in the module docstring's interface, ``[N, G * OCg, *out_sizes]``, with the
    weights packed here, once."""
    spatial = len(out_sizes)
    unit = (1,) * (3 - spatial)
    stride = unit + tuple(stride or (1,) * spatial)
    out3 = unit + tuple(map(int, out_sizes))
    offsets = tuple((0,) * (3 - spatial) + tuple(map(int, t)) for t in taps)
    g, t, oc, ic = map(int, weight.shape)
    assert t == len(offsets), "one offset per tap"
    m_pad = 0
    rows = _BLOCK_M if oc > _BLOCK_M // 2 else _BLOCK_M // 2
    if weight.dtype == torch.bfloat16 and oc % rows:
        # Rows of zero weights, not stored.
        m_pad = -oc % rows
        weight = F.pad(weight, (0, 0, 0, m_pad))
        if bias is not None:
            bias = F.pad(bias.reshape(g, oc), (0, m_pad))
    if stride[2] != 1:
        raise NotImplementedError("a stride along the last spatial dim")
    w = pack_taps(weight)
    bias2 = None if bias is None else bias.reshape(g, oc + m_pad).float().contiguous()
    layout = taps_layout(weight)
    k_pad = layout[3] or 0 if layout else 0
    values = (offsets, stride[0], stride[1], run_tile(out3[2]), layout, k_pad, m_pad)
    consts = tuple(map(hl.constexpr, values))

    def call(x: Tensor) -> Tensor:
        n = int(x.shape[0])
        x6 = x.contiguous().view(n, g, ic, *unit, *x.shape[2:])
        out = output_pool.empty((n, g, oc, *out3), dtype=x.dtype, device=x.device)
        key = (_correlate, x6.shape, w.shape, bias2 is None, x.dtype, x.device)
        key += (out3, *values)
        kernel = bound_kernel(
            key, lambda: _correlate.bind((x6, w, bias2, *consts, out))
        )
        kernel(x6, w, bias2, *consts, out)
        return out.view(n, g * oc, *out3[3 - spatial :])

    return call


class ConvCache(NamedTuple):
    key: tuple
    call: Callable[[Tensor], Tensor]
    """The convolution of inputs of the key's shape, weights packed."""


def _per_dim(value: int | Sequence[int], dims: int) -> tuple[int, ...]:
    return (int(value),) * dims if isinstance(value, int) else tuple(map(int, value))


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
    oc, ic, *sizes = map(int, weight.shape)
    spatial = len(sizes)
    padded = [s + 2 * p for s, p in zip(x_shape[2:], padding, strict=True)]
    out = [
        (s - d * (k - 1) - 1) // st + 1
        for s, k, st, d in zip(padded, sizes, stride, dilation, strict=True)
    ]
    out_sizes = tuple(out)
    stride, dilation = list(stride), list(dilation)
    # A last dim of kernel size 1 is part of the run of the dim before it.
    while len(sizes) > 1 and sizes[-1] == stride[-1] == stride[-2] == 1:
        last = padded.pop()
        sizes.pop(), stride.pop(), out.pop(), dilation.pop()
        padded[-1] *= last
        out[-1] *= last
        dilation[-1] *= last
    taps = [
        [i * d for i, d in zip(position, dilation, strict=True)]
        for position in itertools.product(*map(range, sizes))
    ]
    tap_weights = (
        weight.reshape(groups, oc // groups, ic, math.prod(sizes))
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    run = correlation(tap_weights, taps, out, bias, stride)
    n, channels = x_shape[0], x_shape[1]

    def call(x: Tensor) -> Tensor:
        if any(padding):
            x = pad_nd(x, padding, padding)
        x = x.contiguous().view(n, channels, *padded)
        return run(x).view(n, oc, *out_sizes)

    assert spatial == len(out_sizes)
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
    """``F.conv1d/2d/3d`` of a bf16 or f32 ``x`` ``[N, C, *S]``, and the cache to
    pass to the next call: the weights are packed once and reused until the
    parameters, the input's shape or the config change, as :func:`~.linear.linear`
    does; ``HELION_MLIR_CACHE_PREPACKED_WEIGHTS=0`` packs them on every call."""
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
                f"conv_nd() expects float32 or bfloat16 and 1 to 3 spatial dims, "
                f"got {x.dtype} and a weight {tuple(weight.shape)}"
            )
        call = _convolution(
            tuple(map(int, x.shape)),
            weight.detach().to(dtype=x.dtype, device=x.device),
            None if bias is None else bias.detach().to(dtype=x.dtype, device=x.device),
            _per_dim(stride, spatial),
            _per_dim(padding, spatial),
            _per_dim(dilation, spatial),
            groups,
        )
        cache = ConvCache(key, call)
    out = cache.call(x)
    return out, cache if cache_prepacked_weights() else None
