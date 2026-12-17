"""Matmul on Helion's MLIR backend: AMX-friendly kernels with fused epilogues.

bf16 runs :func:`_matmul_fused_pack`: each output tile packs the B chunk it
needs per K step (``[K, N]`` or, with ``trans_b``, ``[N, K]``) into AMX's VNNI
layout in a private buffer; A is read in place or, with ``trans_a`` (``[K, M]``),
packed per tile too. Partial edge tiles are padded by the compiler; full tiles
run unpadded.
:func:`matmul_prepacked_b` with a weight packed once by :func:`pack_b_vnni_t`
skips the per-call pack: AMX reads both operands in place.

f32 GEMMs of whole tiles run :func:`_matmul_f32_fused_pack`: each output tile
packs the A and B chunks it needs per K step into 32x32 blocks in private
buffers and accumulates in blocks. Other f32 shapes (and f32 with a bias,
scale or shift) pack both operands into the blocked (mmt4d-style) layout by
separate kernels and run :func:`_matmul_blocked_kernel`:

    A = [M/BM, K/BK, BM, BK]
    B = [N/BN, K/BK, BK, BN]
    C = [M/BM, BM, N/BN, BN]   <- a free view of row-major [M, N]

Each packing kernel copies one 32x32 block per loop iteration and pads in the
same pass: a load past the end of the operand reads zeros. Storing C as
``[M/BM, BM, N/BN, BN]`` removes a separate unpack pass.

Packing is *not* hoisted out of :func:`matmul`: the work matches what an eager
``torch.matmul`` does with plain row-major inputs. An optional bias and epilogue
are fused into the accumulator before the store, so a fused linear+activation
costs one kernel instead of a matmul kernel followed by an elementwise one.
"""

from __future__ import annotations

from collections import OrderedDict
import functools
import math
import os
import sys
import threading
from typing import TYPE_CHECKING
from typing import Callable

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
from helion_mlir_backend import output_pool
import torch
from torch import Tensor

from .kernels import l2_bytes
from .kernels import omp_threads
from .kernels import per_config

# Helion flags the host-side `out is None` check as an unfused tensor operation.
_OUT_CHECK_WARNINGS = [helion.exc.TensorOperationInWrapper]

if TYPE_CHECKING:
    from collections.abc import Sequence

    from helion.runtime.kernel import BoundKernel

try:
    from helion_mlir_backend import prepared_call as _prepared_call
except ImportError:  # a backend without native calls
    _prepared_call = None

# AMX bf16 register tile. All three extents must divide by this to use the
# blocked path.
BLOCK_M = 32
BLOCK_N = 32
BLOCK_K = 32

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)


def identity_epilogue(x: Tensor) -> Tensor:
    return x


# Block sizes are literals in the packing loops: Helion cannot resolve a block
# size from a global name.
_PACK_CONFIG = helion.Config(block_sizes=[])


@helion.kernel(backend="mlir", config=_PACK_CONFIG)
def _pad_kernel(x: Tensor, rows: hl.constexpr, cols: hl.constexpr) -> Tensor:
    """``x`` zero-padded to ``[rows, cols]``: tiles past its end read zeros."""
    out = output_pool.empty((int(rows), int(cols)), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([int(rows), int(cols)], block_size=[32, 32]):
        out[tr, tc] = x[tr, tc]
    return out


def pad_2d(x: Tensor, rows: int, cols: int) -> Tensor:
    """Contiguous ``x`` zero-padded to ``[rows, cols]``."""
    return _pad_kernel(x, hl.constexpr(rows), hl.constexpr(cols))


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[32, 32]))
def _stage_kernel(x: Tensor, stage: Tensor) -> Tensor:
    """``x`` copied into the top-left corner of ``stage``; the rest of
    ``stage`` is left as it is."""
    rows, cols = x.shape
    for tr, tc in hl.tile([rows, cols]):
        stage[tr, tc] = x[tr, tc]
    return stage


@helion.kernel(
    backend="mlir", static_shapes=False, config=helion.Config(block_sizes=[32, 32])
)
def stage_rows_kernel(x: Tensor, stage: Tensor) -> None:
    """:func:`_stage_kernel` with the row count a runtime size (``x`` and
    ``stage`` of the same rows; the columns fixed)."""
    rows, cols = x.shape
    cols = hl.specialize(cols)
    hl.specialize(stage.size(1))
    for tr, tc in hl.tile([rows, cols]):
        stage[tr, tc] = x[tr, tc]


def _stage_copy(x: Tensor, stage: Tensor) -> Callable[[Tensor], object]:
    """A call copying an activation like ``x`` into ``stage``'s corner: on
    this thread if the corner is contiguous rows, else (an odd K) by
    :func:`_stage_kernel`, natively where the backend allows it: the kernel
    writes the stage in parallel tiles, as the GEMM after it reads it, not
    all of it from this thread."""
    m, k = map(int, x.shape)
    corner = stage[:m, :k]
    if corner.is_contiguous():
        return corner.copy_
    bound = _stage_kernel.bind((x, stage))

    def call(v: Tensor) -> Tensor:
        return bound(v, stage)

    if _prepared_call is None:
        return call
    call(x)  # the native run is recorded by a first call
    native = _prepared_call(bound, (x, stage), [0, 1], lambda v, st: bound(v, st))
    if native is None:
        return call

    def native_call(v: Tensor) -> object:
        return native(v, stage)

    return native_call


@helion.kernel(backend="mlir", config=_PACK_CONFIG)
def _pack_a_kernel(a: Tensor, m_pad: hl.constexpr, k_pad: hl.constexpr) -> Tensor:
    """Pack row-major ``[M, K]`` into ``[M_pad/BM, K_pad/BK, BM, BK]``."""
    mb, kb = int(m_pad) // 32, int(k_pad) // 32
    out = output_pool.empty((mb, kb, 32, 32), dtype=a.dtype, device=a.device)
    for tm, tk in hl.tile([mb * 32, kb * 32], block_size=[32, 32]):
        out[tm.id, tk.id, :, :] = a[tm, tk]
    return out


@helion.kernel(backend="mlir", config=_PACK_CONFIG)
def _pack_a_kernel_t(a_t: Tensor, m_pad: hl.constexpr, k_pad: hl.constexpr) -> Tensor:
    """Pack transposed ``[K, M]`` into ``[M_pad/BM, K_pad/BK, BM, BK]``."""
    mb, kb = int(m_pad) // 32, int(k_pad) // 32
    out = output_pool.empty((mb, kb, 32, 32), dtype=a_t.dtype, device=a_t.device)
    for tm, tk in hl.tile([mb * 32, kb * 32], block_size=[32, 32]):
        out[tm.id, tk.id, :, :] = a_t[tk, tm].permute(1, 0)
    return out


@helion.kernel(backend="mlir", config=_PACK_CONFIG)
def _pack_b_kernel(b: Tensor, k_pad: hl.constexpr, n_pad: hl.constexpr) -> Tensor:
    """Pack row-major ``[K, N]`` into ``[N_pad/BN, K_pad/BK, BK, BN]``."""
    kb, nb = int(k_pad) // 32, int(n_pad) // 32
    out = output_pool.empty((nb, kb, 32, 32), dtype=b.dtype, device=b.device)
    for tn, tk in hl.tile([nb * 32, kb * 32], block_size=[32, 32]):
        out[tn.id, tk.id, :, :] = b[tk, tn]
    return out


@helion.kernel(backend="mlir", config=_PACK_CONFIG)
def _pack_b_kernel_t(b_t: Tensor, k_pad: hl.constexpr, n_pad: hl.constexpr) -> Tensor:
    """Pack transposed ``[N, K]`` into ``[N_pad/BN, K_pad/BK, BK, BN]``."""
    kb, nb = int(k_pad) // 32, int(n_pad) // 32
    out = output_pool.empty((nb, kb, 32, 32), dtype=b_t.dtype, device=b_t.device)
    for tn, tk in hl.tile([nb * 32, kb * 32], block_size=[32, 32]):
        out[tn.id, tk.id, :, :] = b_t[tn, tk].permute(1, 0)
    return out


@helion.kernel(backend="mlir", config=_PACK_CONFIG)
def _pack_b_vnni_kernel(b: Tensor, k_pad: hl.constexpr, n_pad: hl.constexpr) -> Tensor:
    """Pack row-major ``[K, N]`` into ``[N_pad/BN, K_pad/BK, BK/2, BN, 2]``."""
    kb, nb = int(k_pad) // 32, int(n_pad) // 32
    out = output_pool.empty((nb, kb, 16, 32, 2), dtype=b.dtype, device=b.device)
    for tn, tk in hl.tile([nb * 32, kb * 32], block_size=[32, 32]):
        pairs = b[tk, tn].reshape(tk.block_size // 2, 2, tn.block_size)
        out[tn.id, tk.id, :, :, :] = pairs.permute(0, 2, 1)
    return out


@helion.kernel(backend="mlir", config=_PACK_CONFIG)
def _pack_b_vnni_kernel_t(
    b_t: Tensor, k_pad: hl.constexpr, n_pad: hl.constexpr
) -> Tensor:
    """Pack transposed ``[N, K]`` into ``[N_pad/BN, K_pad/BK, BK/2, BN, 2]``."""
    kb, nb = int(k_pad) // 32, int(n_pad) // 32
    out = output_pool.empty((nb, kb, 16, 32, 2), dtype=b_t.dtype, device=b_t.device)
    for tn, tk in hl.tile([nb * 32, kb * 32], block_size=[32, 32]):
        pairs = b_t[tn, tk].reshape(tn.block_size, tk.block_size // 2, 2)
        out[tn.id, tk.id, :, :, :] = pairs.permute(1, 0, 2)
    return out


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1, 1]))
def _matmul_blocked_kernel(
    a4: Tensor, b4: Tensor, epilogue: Callable[[Tensor], Tensor]
) -> Tensor:
    """``[MB, KB, BM, BK] x [NB, KB, BK, BN] -> [MB, BM, NB, BN]``, epilogue fused in."""
    blocks_m, blocks_k, block_m, block_k = a4.shape
    blocks_n, blocks_k2, block_k2, block_n = b4.shape
    assert blocks_k == blocks_k2, "major K mismatch"
    assert block_k == block_k2, "minor K mismatch"
    # Static under dynamic shapes: the accumulator's block dims and K.
    block_m = hl.specialize(block_m)
    block_n = hl.specialize(block_n)
    hl.specialize(blocks_k)
    hl.specialize(block_k)

    out = output_pool.empty(
        (blocks_m, block_m, blocks_n, block_n),
        dtype=a4.dtype,
        device=a4.device,
    )
    for tile_blocks_m, tile_blocks_n in hl.tile([blocks_m, blocks_n]):
        acc = hl.zeros(
            [tile_blocks_m, tile_blocks_n, block_m, block_n], dtype=torch.float32
        )
        acc = acc + torch.einsum(
            "akmc,bkcn->abmn",
            a4[tile_blocks_m, :, :, :],
            b4[tile_blocks_n, :, :, :],
        )
        y = epilogue(acc)
        out[tile_blocks_m, :, tile_blocks_n, :] = y.permute(0, 2, 1, 3).to(a4.dtype)
    return out


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1, 1]))
def _matmul_blocked_kernel_bias(
    a4: Tensor, b4: Tensor, bias3: Tensor, epilogue: Callable[[Tensor], Tensor]
) -> Tensor:
    """Like ``_matmul_blocked_kernel``, plus a ``[NB, 1, BN]`` bias fused before the epilogue.

    ``bias3`` must stay an explicit kernel argument, not folded into a
    closure captured by ``epilogue``: a closure-captured tensor traces
    incorrectly on this backend (produced garbage, not just stale values, in
    testing) since it never becomes a real kernel input/memref.
    """
    blocks_m, blocks_k, block_m, block_k = a4.shape
    blocks_n, blocks_k2, block_k2, block_n = b4.shape
    assert blocks_k == blocks_k2, "major K mismatch"
    assert block_k == block_k2, "minor K mismatch"
    # Static under dynamic shapes: the accumulator's block dims and K.
    block_m = hl.specialize(block_m)
    block_n = hl.specialize(block_n)
    hl.specialize(blocks_k)
    hl.specialize(block_k)
    hl.specialize(bias3.size(1))

    out = output_pool.empty(
        (blocks_m, block_m, blocks_n, block_n),
        dtype=a4.dtype,
        device=a4.device,
    )
    for tile_blocks_m, tile_blocks_n in hl.tile([blocks_m, blocks_n]):
        acc = hl.zeros(
            [tile_blocks_m, tile_blocks_n, block_m, block_n], dtype=torch.float32
        )
        acc = acc + torch.einsum(
            "akmc,bkcn->abmn",
            a4[tile_blocks_m, :, :, :],
            b4[tile_blocks_n, :, :, :],
        )
        y = epilogue(acc + bias3[tile_blocks_n, :, :])
        out[tile_blocks_m, :, tile_blocks_n, :] = y.permute(0, 2, 1, 3).to(a4.dtype)
    return out


def _chunk_dot(
    a: Tensor,
    b: Tensor,
    tile_m: object,
    tile_n: object,
    tile_k: object,
    trans_a: bool,
    trans_b: bool,
) -> Tensor:
    """``a @ b`` of bf16 ``[M, K]`` and ``[K, N]`` (``a`` ``[K, M]`` with
    ``trans_a``, ``b`` ``[N, K]`` with ``trans_b``) on one tile and K chunk,
    each operand packed into the VNNI layout of AMX tiles: ``[M, K/2, 2]``
    and ``[K/2, N, 2]``."""
    if trans_a:
        a_tile = a[tile_k, tile_m]
        a3 = a_tile.reshape(a_tile.size(0) // 2, 2, a_tile.size(1)).permute(2, 0, 1)
    else:
        a_tile = a[tile_m, tile_k]
        a3 = a_tile.reshape(a_tile.size(0), a_tile.size(1) // 2, 2)
    if trans_b:
        b_tile = b[tile_n, tile_k]
        b3 = b_tile.reshape(b_tile.size(0), b_tile.size(1) // 2, 2).permute(1, 0, 2)
    else:
        b_tile = b[tile_k, tile_n]
        b3 = b_tile.reshape(b_tile.size(0) // 2, 2, b_tile.size(1)).permute(0, 2, 1)
    return torch.einsum("mcv,cnv->mn", a3, b3)


@per_config(backend="mlir", ignore_warnings=_OUT_CHECK_WARNINGS)
def _matmul_fused_pack(
    a: Tensor,
    b: Tensor,
    bias: Tensor | None,
    scale: Tensor | None,
    shift: Tensor | None,
    epilogue: Callable[[Tensor], Tensor],
    k_chunked: hl.constexpr,
    k_even: hl.constexpr,
    trans_a: hl.constexpr,
    trans_b: hl.constexpr,
    out: Tensor | None = None,
) -> Tensor:
    """``epilogue((a @ b + bias) * scale + shift)`` of bf16 row-major ``[M, K]``
    and ``[K, N]`` (``[K, M]`` with ``trans_a``, ``[N, K]`` with ``trans_b``);
    ``bias``, ``scale`` and ``shift`` are ``[N]`` or ``None``; written into
    ``out`` if given.

    Each output tile packs the chunks it needs per K step into AMX's layouts,
    in private buffers: B's chunk always (VNNI), reused for all its rows; A's
    with ``trans_a``, reused for all its columns. Packed operands never leave
    the core (a separate pack kernel's output is read by many cores, and
    rewriting those lines on the next call costs more than the GEMM saves).

    Tiles past the end of M or N are partial (zero-padded loads, masked
    stores); the compiler runs full tiles without padding. K runs in chunks up
    to ``k_chunked``, one chunk of the rest up to ``k_even`` (a multiple of 64:
    whole AMX steps), then a partial chunk of 64 for the remaining columns.
    """
    if trans_a:
        k, m = a.shape
    else:
        m, k = a.shape
    if trans_b:
        n, k2 = b.shape
    else:
        k2, n = b.shape
    assert k == k2, "K mismatch"
    # With dynamic shapes, a static K keeps the K chunks unmasked.
    k = hl.specialize(k)
    hl.specialize(k2)

    if out is None:
        result = output_pool.empty((m, n), dtype=a.dtype, device=a.device)
    else:
        result = out
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k_chunked):
            acc = acc + _chunk_dot(a, b, tile_m, tile_n, tile_k, trans_a, trans_b)
        if k_even > k_chunked:
            for tile_rest in hl.tile(k_chunked, k_even):
                acc = acc + _chunk_dot(
                    a, b, tile_m, tile_n, tile_rest, trans_a, trans_b
                )
        if k > k_even:
            # A tile as wide as the loop; past K, both operands read zeros.
            for tile_tail in hl.tile(k_even, k_even + 64, block_size=64):
                acc = acc + _chunk_dot(
                    a, b, tile_m, tile_n, tile_tail, trans_a, trans_b
                )
        if bias is not None:
            acc = acc + bias[tile_n]
        if scale is not None:
            acc = acc * scale[tile_n]
        if shift is not None:
            acc = acc + shift[tile_n]
        result[tile_m, tile_n] = epilogue(acc).to(a.dtype)
    return result


# LRU: epilogues created per call must not pile up (each entry pins its epilogue).
_FUSED_PACK_BOUND: OrderedDict[
    tuple[object, ...], tuple[BoundKernel, tuple[hl.constexpr, ...]]
] = OrderedDict()
_FUSED_PACK_BOUND_SIZE = 64
# K elements per chunk of a 128-column tile: its packed B chunk stays within 512 KiB.
_MAX_K_CHUNK = 2048
# K elements of a 128-column tile run as one chunk (768 KiB of packed B).
_MAX_K_SINGLE = 3072
# bf16 elements of a cache line.
_LINE_ELEMENTS = 32
# Bytes of a tile's f32 accumulator, a per-thread buffer that K chunks reload
# and store: half of the 2 MiB per-core L2 of SPR/EMR, so that it stays in L2
# next to a chunk of the operands it accumulates.
_ACC_BYTES = 1 << 20
_ACC_ELEMENTS = _ACC_BYTES // 4
# Rows of a tile below which packing its B chunks costs more than sharing them.
_MIN_SHARED_ROWS = 256
# Rows below which :func:`_prepacked_tile_m` does not shorten a tile to balance
# the threads' rounds of tiles (each row tile reads its panels once more).
_MIN_BALANCED_TILE_ROWS = 128
# Few-row tiles keep all rows (each panel read by one thread) while their panels
# give at least a 1/_WHOLE_ROW_THREAD_SHARE share of the threads a tile. A weight
# read once per call comes from DRAM, whose bandwidth a part of a socket's cores
# reach; tiles that split a panel's rows read it once per row tile, at the same
# time (k2's model-shape page). A quarter: not timed at its boundary.
_WHOLE_ROW_THREAD_SHARE = 4
# A dividing tile replaces the default one where it finishes at least
# 1/_FINISH_MARGIN sooner: the estimate (rounds of tiles times their rows)
# leaves out that shorter tiles read their panels once more per row tile, so
# a smaller gain is within its error.
_FINISH_MARGIN = 8
# Columns of a VNNI panel of :func:`pack_b_vnni_t` (literal in its pack kernel).
_VNNI_PANEL = 64
# K pairs per tile of :func:`pack_b_vnni_t` (literal in its pack kernel).
_PANEL_PAIRS = 16
# A prepacked VNNI GEMM runs K as one chunk while its packed B panel is at most
# _SINGLE_CHUNK_PANEL_BYTES and K at most _SINGLE_CHUNK_K. One chunk keeps each
# 32x32 register block's accumulator in AMX tiles over the whole K and applies
# the epilogue from there; chunks keep a whole-tile f32 accumulator in memory,
# zeroed, reloaded and stored per chunk and read again by the epilogue. Per
# register block the K loop streams a 32-row A strip (32 x K x 2 B) and the
# panel's column block; the panel and the strip stay in the 2 MiB L2. Measured on
# EMR: a panel past 1 MiB loses, and so does K = 8192 even at a 1 MiB panel.
_SINGLE_CHUNK_PANEL_BYTES = 1 << 20
_SINGLE_CHUNK_K = 4096


def _single_k_chunk(panel: int, k: int) -> bool:
    """Whether a bf16 VNNI panel of ``panel`` columns runs ``k`` as one chunk,
    apart from a padded tail: K as :func:`pack_b_vnni_t` pads it, in whole
    pairs of AMX steps."""
    k = _round_up(k, 2 * _PANEL_PAIRS) // (2 * BLOCK_K) * (2 * BLOCK_K)
    return k <= _SINGLE_CHUNK_K and panel * k * 2 <= _SINGLE_CHUNK_PANEL_BYTES


def _fused_pack_tiles(
    m: int,
    n: int,
    k: int,
    trans_a: bool = False,
    tiles: Sequence[int] | None = None,
) -> tuple[list[int], int, int]:
    """Block sizes of :func:`_matmul_fused_pack` (rows, columns, K chunk, rest
    chunk), and its ``k_chunked`` and ``k_even``; ``tiles`` (rows, columns, K
    chunk) overrides the choice below.

    Tiles are columns of up to 128 (fewest B chunk packs), as tall as one tile
    per thread allows (512x128 best at 2K, 2048x128 at 4K); narrower columns
    when that leaves tiles of fewer than ``_MIN_SHARED_ROWS`` rows. With
    ``trans_a``, A chunks are packed per tile too: columns widen until tiles
    are about square, which balances the two packs. Rows of tiles are evened
    out: a ragged M leaves no near-empty last row of tiles, which would run
    whole register tiles of padding. The f32 accumulator stays within 1 MiB,
    the stack promotion limit of ``pipeline.yaml``: heap buffers per tile cost
    malloc and page faults. K runs in the fewest chunks whose packed operands
    stay within 512 KiB each. A K of one AMX step (32) is one chunk.
    """
    k_even = k if k == BLOCK_K else k // (2 * BLOCK_K) * 2 * BLOCK_K
    if tiles is not None:
        tile_m, tile_n, tile_k = tiles
    else:
        tile_m, tile_n, tile_k = _fused_pack_heuristic(m, n, k, k_even, trans_a)
    if k == BLOCK_K:
        tile_k = k
    k_chunked = k_even // tile_k * tile_k
    rest = max(k_even - k_chunked, 2 * BLOCK_K)
    return [tile_m, tile_n, tile_k, rest], k_chunked, k_even


def _fused_pack_heuristic(
    m: int, n: int, k: int, k_even: int, trans_a: bool
) -> tuple[int, int, int]:
    threads = omp_threads()

    def rows(tile_n: int) -> tuple[int, int]:
        tiles_m = max(1, threads // -(-n // tile_n))
        tile_m = min(
            _round_up(-(-m // tiles_m), BLOCK_M),
            m // BLOCK_M * BLOCK_M,
            _ACC_ELEMENTS // tile_n,
        )
        return tiles_m, tile_m

    tile_n = min(4 * BLOCK_N, n // BLOCK_N * BLOCK_N)
    tiles_m, tile_m = rows(tile_n)
    # Few rows: narrower columns, each B chunk packed by one tile, not several.
    while tiles_m > 1 and tile_m < _MIN_SHARED_ROWS and tile_n > BLOCK_N:
        tile_n = max(tile_n // 2 // BLOCK_N * BLOCK_N, BLOCK_N)
        tiles_m, tile_m = rows(tile_n)
    # All rows in one tile: no B chunk is shared, more columns of tiles balance
    # the threads (128x32768x32768: 15% faster at 64 columns than 128); K
    # chunks stay those of the wider tile.
    chunk_cols = tile_n
    if not trans_a and tiles_m == 1 and tile_m < _MIN_SHARED_ROWS:
        tile_n = min(tile_n, 2 * BLOCK_N)
        tiles_m, tile_m = rows(tile_n)
    while trans_a and tile_n < tile_m and 2 * tile_n <= n:
        tile_n *= 2
        tiles_m, tile_m = rows(tile_n)
        chunk_cols = tile_n
    tile_m = _balanced_rows(m, -(-n // tile_n), tile_m, threads)
    packed = max(chunk_cols, tile_m if trans_a else 0)
    max_chunk = _MAX_K_CHUNK * 4 * BLOCK_N // packed
    # A read in place from aligned rows: one chunk while its packed B fits
    # 768 KiB (8192x5888x2944: 16% faster than two; 4096^3: 16% slower).
    if (
        not trans_a
        and not k % _LINE_ELEMENTS
        and k_even <= _MAX_K_SINGLE * 4 * BLOCK_N // chunk_cols
    ):
        max_chunk = max(max_chunk, k_even)
    chunks = -(-k_even // max_chunk)
    tile_k = _round_up(-(-k_even // chunks), 2 * BLOCK_K)
    return tile_m, tile_n, tile_k


def _balanced_rows(m: int, cols: int, tile_m: int, threads: int) -> int:
    """Rows of tiles at most ``tile_m`` (and, if it is, at least
    ``_MIN_SHARED_ROWS``) whose busiest thread computes the fewest rows: tiles
    in waves of ``threads``, the last wave as long as the others. Ties go to
    the fewest tiles. E.g. 8205 rows by 47 columns of tiles on 64 threads:
    8 rows of tiles of 1056 (6 waves), not 5 of 1664 (4 waves, 8% slower)."""
    fewest = -(-m // tile_m)
    smallest = min(_MIN_SHARED_ROWS, tile_m)

    def rows(count: int) -> int:
        return _round_up(-(-m // count), BLOCK_M)

    counts = [fewest] + [
        count for count in range(fewest + 1, 4 * fewest + 1) if rows(count) >= smallest
    ]
    best = min(
        counts, key=lambda count: (-(-count * cols // threads) * rows(count), count)
    )
    return rows(best)


def _matmul_fused_pack_bound(
    a: Tensor,
    b: Tensor,
    bias: Tensor | None,
    epilogue: Callable[[Tensor], Tensor],
    trans_a: bool,
    trans_b: bool,
    out: Tensor | None = None,
    tiles: Sequence[int] | None = None,
    scale: Tensor | None = None,
    shift: Tensor | None = None,
) -> tuple[BoundKernel, tuple[hl.constexpr, ...]]:
    """The fused-pack kernel bound to contiguous ``a``, ``b``, ``bias``,
    ``scale``, ``shift``, ``epilogue`` and ``out``, with its constexpr
    arguments; ``tiles`` as in :func:`_fused_pack_tiles`. Call it as
    ``bound(a, b, bias, scale, shift, epilogue, *consts, out)``.

    Cached by problem size and epilogue: the tile choice and Helion's
    specialization lookup (no fast path for callable arguments) cost tens of
    microseconds per call.
    """
    m, k = a.shape[::-1] if trans_a else a.shape
    n = b.shape[0] if trans_b else b.shape[1]
    key = (
        m,
        n,
        k,
        trans_a,
        trans_b,
        bias is None,
        scale is None,
        shift is None,
        out is None,
        None if tiles is None else tuple(tiles),
        os.environ.get("OMP_NUM_THREADS"),
        epilogue,
    )
    if (cached := _FUSED_PACK_BOUND.get(key)) is not None:
        _FUSED_PACK_BOUND.move_to_end(key)
        return cached
    block_sizes, k_chunked, k_even = _fused_pack_tiles(m, n, k, trans_a, tiles)
    consts = (
        hl.constexpr(k_chunked),
        hl.constexpr(k_even),
        hl.constexpr(trans_a),
        hl.constexpr(trans_b),
    )
    bound = _matmul_fused_pack(tuple(block_sizes)).bind(
        (a, b, bias, scale, shift, epilogue, *consts, out)
    )
    cached = _FUSED_PACK_BOUND[key] = (bound, consts)
    if len(_FUSED_PACK_BOUND) > _FUSED_PACK_BOUND_SIZE:
        _FUSED_PACK_BOUND.popitem(last=False)
    return cached


def _panel_dot(
    a3: Tensor, b4: Tensor, tile_m: object, tile_p: object, tile_kp: object
) -> Tensor:
    return torch.einsum(
        "mcv,bcnv->mbn", a3[tile_m, tile_kp, :], b4[tile_p, tile_kp, :, :]
    )


@per_config(backend="mlir", ignore_warnings=_OUT_CHECK_WARNINGS)
def _matmul_prepacked_vnni(
    a3: Tensor,
    b4: Tensor,
    bias2: Tensor | None,
    scale2: Tensor | None,
    shift2: Tensor | None,
    epilogue: Callable[[Tensor], Tensor],
    pairs_chunked: hl.constexpr,
    pairs_even: hl.constexpr,
    out: Tensor | None = None,
) -> Tensor:
    """``epilogue((a @ b + bias) * scale + shift)`` of ``a3``, row-major
    ``[M, K]`` viewed as K pairs ``[M, K/2, 2]``, and ``b4``, B in contiguous
    column panels of AMX's VNNI layout ``[N/P, K/2, P, 2]``
    (:func:`pack_b_vnni_t`); ``bias2``, ``scale2`` and ``shift2`` are
    ``[N/P, P]`` or ``None``. Tiles are one panel wide; written into ``out``
    (``[M, N/P, P]``) if given.

    AMX loads both operands' tiles in place: nothing is packed per call. K
    pairs run in chunks up to ``pairs_chunked``, one chunk of the rest up to
    ``pairs_even`` (whole pairs of AMX steps), then a padded chunk of 32 for
    the remaining pairs: a ragged chunk would leave masked AMX steps, which
    lower to per-element code.
    """
    m, pairs, _ = a3.shape
    panels, _, panel, _ = b4.shape
    # With dynamic shapes, static K pairs keep the K chunks unmasked.
    pairs = hl.specialize(pairs)
    panel = hl.specialize(panel)
    hl.specialize(b4.size(1))
    hl.specialize(a3.size(2))
    hl.specialize(b4.size(3))

    if out is None:
        result = output_pool.empty((m, panels, panel), dtype=a3.dtype, device=a3.device)
    else:
        result = out
    for tile_m, tile_p in hl.tile([m, panels]):
        acc = hl.zeros([tile_m, tile_p, panel], dtype=torch.float32)
        if pairs_chunked > 0:
            for tile_kp in hl.tile(pairs_chunked):
                acc = acc + _panel_dot(a3, b4, tile_m, tile_p, tile_kp)
        if pairs_even > pairs_chunked:
            for tile_rest in hl.tile(pairs_chunked, pairs_even):
                acc = acc + _panel_dot(a3, b4, tile_m, tile_p, tile_rest)
        if pairs > pairs_even:
            for tile_tail in hl.tile(pairs_even, pairs_even + 32, block_size=32):
                acc = acc + _panel_dot(a3, b4, tile_m, tile_p, tile_tail)
        if bias2 is not None:
            acc = acc + bias2[tile_p, :]
        if scale2 is not None:
            acc = acc * scale2[tile_p, :]
        if shift2 is not None:
            acc = acc + shift2[tile_p, :]
        result[tile_m, tile_p, :] = epilogue(acc).to(a3.dtype)
    return result


@per_config(backend="mlir", ignore_warnings=_OUT_CHECK_WARNINGS)
def _matmul_prepacked_rows(
    a: Tensor,
    b3: Tensor,
    bias2: Tensor | None,
    epilogue: Callable[[Tensor], Tensor],
    out: Tensor | None = None,
) -> Tensor:
    """``epilogue(a @ b + bias)`` of row-major ``a`` ``[M, K]``, read in place,
    and ``b3``, B in contiguous column panels ``[N/BN, K, BN]`` (the layout of
    :func:`pack_b_blocked_t`, viewed); ``bias2`` is ``[N/BN, BN]`` or ``None``.
    Written into ``out`` (``[M, N/BN, BN]``) if given.

    K runs in chunks (the last block size) small enough that a register tile's
    panel chunk stays in L1 across the rows of the tile.
    """
    m, k = a.shape
    panels, _, panel = b3.shape
    k = hl.specialize(k)
    panel = hl.specialize(panel)
    hl.specialize(b3.size(1))
    if out is None:
        result = output_pool.empty((m, panels, panel), dtype=a.dtype, device=a.device)
    else:
        result = out
    for tile_m, tile_p in hl.tile([m, panels]):
        acc = hl.zeros([tile_m, tile_p, panel], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + torch.einsum(
                "mk,bkn->mbn", a[tile_m, tile_k], b3[tile_p, tile_k, :]
            )
        if bias2 is not None:
            acc = acc + bias2[tile_p, :]
        result[tile_m, tile_p, :] = epilogue(acc).to(a.dtype)
    return result


# K elements per chunk of :func:`_matmul_prepacked_rows`: a 256 x 32 f32 panel
# chunk is 32 KiB, within the 48 KiB L1D, so it serves every 8-row register tile
# of a 32-row tile from L1; at 512 the chunk no longer fits.
_ROWS_K_CHUNK = 256


def _rows_bound(
    a: Tensor,
    b3: Tensor,
    bias2: Tensor | None,
    epilogue: Callable[[Tensor], Tensor],
    out: Tensor | None = None,
) -> BoundKernel:
    """:func:`_matmul_prepacked_rows` of 32-row, one-panel tiles bound to the
    operands (and ``out`` if given); cached like the fused kernel."""
    m, k = map(int, a.shape)
    panels, _, panel = map(int, b3.shape)
    key = (
        "rows",
        m,
        k,
        panels * panel,
        a.dtype,
        a.device,
        out is None,
        bias2 is None,
        epilogue,
    )
    if (cached := _FUSED_PACK_BOUND.get(key)) is None:
        # The largest multiple of BK up to _ROWS_K_CHUNK dividing K: a ragged
        # chunk would be masked.
        chunk = next(c for c in range(_ROWS_K_CHUNK, 0, -BLOCK_K) if k % c == 0)
        cached = _FUSED_PACK_BOUND[key] = (
            _matmul_prepacked_rows((BLOCK_M, 1, chunk)).bind(
                (a, b3, bias2, epilogue, out)
            ),
            (),
        )
        if len(_FUSED_PACK_BOUND) > _FUSED_PACK_BOUND_SIZE:
            _FUSED_PACK_BOUND.popitem(last=False)
    else:
        _FUSED_PACK_BOUND.move_to_end(key)
    return cached[0]


def _rows_operands(
    b4: Tensor, n: int, bias: Tensor | None
) -> tuple[Tensor, Tensor | None]:
    """``b4`` (:func:`pack_b_blocked_t`) as panels and ``bias`` as ``[N/BN, BN]``."""
    blocks_n, blocks_k, _, _ = map(int, b4.shape)
    n_pad = blocks_n * BLOCK_N
    b3 = b4.view(blocks_n, blocks_k * BLOCK_K, BLOCK_N)
    if bias is None:
        return b3, None
    row = bias.reshape(1, n)
    return b3, (row if n == n_pad else pad_2d(row, 1, n_pad)).view(blocks_n, BLOCK_N)


def _matmul_prepacked_rows_call(
    a: Tensor,
    b4: Tensor,
    n: int,
    bias: Tensor | None,
    epilogue: Callable[[Tensor], Tensor],
) -> Tensor:
    """:func:`matmul_prepacked_b` of an f32 RHS packed by :func:`pack_b_blocked_t`
    and an activation whose K is a whole number of blocks.

    Rows past the last whole 32-row tile run as a second call, zero-padded to
    a whole tile: a partial row tile would be masked.
    """
    m, k = map(int, a.shape)
    b3, bias2 = _rows_operands(b4, n, bias)
    n_pad = int(b3.shape[0]) * BLOCK_N
    a = a.contiguous()
    bulk = m // BLOCK_M * BLOCK_M
    if bulk == m:
        out = _rows_bound(a, b3, bias2, epilogue)(a, b3, bias2, epilogue)
        out = out.view(m, n_pad)
        return out if n == n_pad else out[:, :n]
    out3 = output_pool.empty(
        (bulk + BLOCK_M, int(b3.shape[0]), BLOCK_N), dtype=a.dtype, device=a.device
    )
    for rows, out_rows in (
        (a[:bulk], out3[:bulk]),
        (pad_2d(a[bulk:].contiguous(), BLOCK_M, k), out3[bulk:]),
    ):
        if rows.shape[0]:
            bound = _rows_bound(rows, b3, bias2, epilogue, out_rows)
            bound(rows, b3, bias2, epilogue, out_rows)
    out = out3[:m].view(m, n_pad)
    return out if n == n_pad else out[:, :n]


def _matmul_prepacked_vnni_call(
    a: Tensor,
    b4: Tensor,
    n: int,
    bias: Tensor | None,
    epilogue: Callable[[Tensor], Tensor],
    scale: Tensor | None = None,
    shift: Tensor | None = None,
) -> Tensor:
    """:func:`matmul_prepacked_b` of a RHS packed by :func:`pack_b_vnni_t`.

    Rows past the last whole row tile run as a second call, zero-padded to
    whole register tiles: a partial row tile lowers to per-element code, far slower
    than the whole GEMM.
    """
    panels, pairs_b, panel, vnni = map(int, b4.shape)
    m, k = map(int, a.shape)
    n_pad = panels * panel
    if k % 2 and a.dtype == torch.bfloat16:
        # A weight packed with a zero K column (linear's _pack_weight).
        a = pad_2d(a.contiguous(), m, k + 1)
        k += 1
    if (
        a.dtype != torch.bfloat16
        or b4.dtype != a.dtype
        or vnni != 2
        or panel % BLOCK_N
        or k % 2
        or 2 * pairs_b != _round_up(k, 2 * _PANEL_PAIRS)
        or _round_up(n, panel) != n_pad
    ):
        raise ValueError(
            f"VNNI-packed RHS {tuple(b4.shape)} {b4.dtype} is incompatible with "
            f"a.shape={tuple(a.shape)} {a.dtype} and n={n}"
        )
    if m == 0:
        # No rows: no tile (a row tile of 0 rows divides by zero below).
        return torch.empty((0, n), dtype=a.dtype, device=a.device)
    a3 = a.contiguous().view(m, k // 2, 2)

    def panels2(vector: Tensor | None) -> Tensor | None:
        if vector is None:
            return None
        row = vector.reshape(1, n)
        return (row if n == n_pad else pad_2d(row, 1, n_pad)).view(panels, panel)

    bias2, scale2, shift2 = panels2(bias), panels2(scale), panels2(shift)
    operands = (b4, bias2, scale2, shift2, epilogue)
    tile_m = _prepacked_tile_m(m, panels, panel)
    bulk = m // tile_m * tile_m
    if bulk == m:
        bound, consts = _prepacked_bound(a3, *operands, tile_m)
        out = bound(a3, *operands, *consts).view(m, n_pad)
        return out if n == n_pad else out[:, :n]

    rest = _round_up(m - bulk, BLOCK_M)
    out3 = output_pool.empty(
        (bulk + rest, panels, panel), dtype=a.dtype, device=a.device
    )
    if bulk:
        bound, consts = _prepacked_bound(a3[:bulk], *operands, tile_m, out3[:bulk])
        bound(a3[:bulk], *operands, *consts, out3[:bulk])
    a_rest = a[bulk:]
    if rest != m - bulk:
        a_rest = pad_2d(a_rest.contiguous(), rest, k)
    a3_rest = a_rest.contiguous().view(rest, k // 2, 2)
    bound, consts = _prepacked_bound(a3_rest, *operands, rest, out3[bulk:])
    bound(a3_rest, *operands, *consts, out3[bulk:])
    out = out3[:m].view(m, n_pad)
    return out if n == n_pad else out[:, :n]


def _prepacked_tile_m(m: int, panels: int, panel: int) -> int:
    """Rows of a :func:`_matmul_prepacked_vnni` tile: every thread a tile, the
    f32 accumulator within 1 MiB, whole register tiles (a ragged row tile loses
    AMX: 768-column panels gave 341 rows); for rows of whole register tiles,
    one that divides them and leaves no round of tiles mostly idle."""
    threads = omp_threads()
    tiles_m = max(1, threads // panels)
    if m < _MIN_SHARED_ROWS and panels >= threads // _WHOLE_ROW_THREAD_SHARE:
        # Few rows: tiles of all rows, so each panel is read by one thread
        # (see _whole_row_panel), while the panels keep enough threads busy.
        tiles_m = 1
    limit = max(_ACC_ELEMENTS // panel // BLOCK_M * BLOCK_M, BLOCK_M)
    tile_m = min(
        _round_up(-(-m // tiles_m), BLOCK_M),
        max(m // BLOCK_M * BLOCK_M, BLOCK_M),
        limit,
    )
    if m % BLOCK_M:
        return tile_m

    # Rows of whole register tiles: rows past the last whole tile would run as
    # a second kernel of one row of tiles after the bulk, and a last round of
    # tiles that leaves most threads idle costs a whole round. So a tile that
    # divides the rows replaces a tile that does not, and one that finishes
    # _FINISH_MARGIN's share sooner replaces one that does: finishing time is the rounds of
    # tiles over the threads times the tile's rows; the taller tile of a tie.
    def finish(rows: int) -> int:
        return -(-(m // rows) * panels // threads) * rows

    low = min(tile_m, _MIN_BALANCED_TILE_ROWS)
    divisors = [r for r in range(low, min(m, limit) + 1, BLOCK_M) if not m % r]
    if not divisors:
        # No dividing tile of at least that many rows within the accumulator
        # limit (e.g. 1184 = 32 x 37 rows on 256-column panels).
        return tile_m
    best = min(divisors, key=lambda rows: (finish(rows), -rows))
    if m % tile_m or _FINISH_MARGIN * finish(best) < (_FINISH_MARGIN - 1) * finish(
        tile_m
    ):
        return best
    return tile_m


def _prepacked_k_chunk(pairs_even: int, panel: int, tile_m: int) -> int:
    """K pairs per chunk of :func:`_matmul_prepacked_vnni` for ``pairs_even``
    pairs (a multiple of ``BLOCK_K``) of a ``panel``-column bf16 panel and
    ``tile_m``-row tiles: all of them while :func:`_single_k_chunk` allows,
    else the fewest even chunks whose packed B stays within 512 KiB, 256 KiB
    for tiles of few rows, which stream the weight."""
    if pairs_even and _single_k_chunk(panel, 2 * pairs_even):
        return pairs_even
    chunk_bytes = (256 if tile_m < _MIN_SHARED_ROWS else 512) << 10
    max_pairs = max(chunk_bytes // (panel * 2 * 2), BLOCK_K)
    chunks = max(1, -(-pairs_even // max_pairs))
    return max(_round_up(-(-pairs_even // chunks), BLOCK_K), BLOCK_K)


def _prepacked_bound(
    a3: Tensor,
    b4: Tensor,
    bias2: Tensor | None,
    scale2: Tensor | None,
    shift2: Tensor | None,
    epilogue: Callable[[Tensor], Tensor],
    tile_m: int,
    out: Tensor | None = None,
) -> tuple[BoundKernel, tuple[hl.constexpr, ...]]:
    """:func:`_matmul_prepacked_vnni` of ``tile_m``-row tiles bound to the
    operands (and ``out`` if given), with its constexpr arguments; cached like
    the fused kernel."""
    m, pairs, _ = map(int, a3.shape)
    panels, _, panel, _ = map(int, b4.shape)
    key = (
        "prepacked",
        m,
        panels * panel,
        panel,
        pairs,
        tile_m,
        out is None,
        bias2 is None,
        scale2 is None,
        shift2 is None,
        os.environ.get("OMP_NUM_THREADS"),
        epilogue,
    )
    if (cached := _FUSED_PACK_BOUND.get(key)) is None:
        pairs_even = pairs // BLOCK_K * BLOCK_K
        chunk = _prepacked_k_chunk(pairs_even, panel, tile_m)
        pairs_chunked = pairs_even // chunk * chunk
        tiles = (tile_m, 1, chunk, max(pairs_even - pairs_chunked, BLOCK_K))
        consts = (hl.constexpr(pairs_chunked), hl.constexpr(pairs_even))
        bound = _matmul_prepacked_vnni(tiles).bind(
            (a3, b4, bias2, scale2, shift2, epilogue, *consts, out)
        )
        cached = _FUSED_PACK_BOUND[key] = (bound, consts)
        if len(_FUSED_PACK_BOUND) > _FUSED_PACK_BOUND_SIZE:
            _FUSED_PACK_BOUND.popitem(last=False)
    else:
        _FUSED_PACK_BOUND.move_to_end(key)
    return cached


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1, 1]))
def _matmul_blocked_kernel_affine(
    a4: Tensor,
    b4: Tensor,
    bias3: Tensor,
    scale3: Tensor,
    post_bias3: Tensor,
    epilogue: Callable[[Tensor], Tensor],
) -> Tensor:
    """Blocked matmul with ``(acc + bias) * scale + post_bias`` epilogue."""
    blocks_m, blocks_k, block_m, block_k = a4.shape
    blocks_n, blocks_k2, block_k2, block_n = b4.shape
    assert blocks_k == blocks_k2, "major K mismatch"
    assert block_k == block_k2, "minor K mismatch"
    # Static under dynamic shapes: the accumulator's block dims and K.
    block_m = hl.specialize(block_m)
    block_n = hl.specialize(block_n)
    hl.specialize(blocks_k)
    hl.specialize(block_k)
    hl.specialize(bias3.size(1))
    hl.specialize(scale3.size(1))
    hl.specialize(post_bias3.size(1))

    out = output_pool.empty(
        (blocks_m, block_m, blocks_n, block_n),
        dtype=a4.dtype,
        device=a4.device,
    )
    for tile_blocks_m, tile_blocks_n in hl.tile([blocks_m, blocks_n]):
        acc = hl.zeros(
            [tile_blocks_m, tile_blocks_n, block_m, block_n], dtype=torch.float32
        )
        acc = acc + torch.einsum(
            "akmc,bkcn->abmn",
            a4[tile_blocks_m, :, :, :],
            b4[tile_blocks_n, :, :, :],
        )
        y = epilogue(
            (acc + bias3[tile_blocks_n, :, :]) * scale3[tile_blocks_n, :, :]
            + post_bias3[tile_blocks_n, :, :]
        )
        out[tile_blocks_m, :, tile_blocks_n, :] = y.permute(0, 2, 1, 3).to(a4.dtype)
    return out


def pack_a_blocked(
    a: Tensor, m_pad: int | None = None, k_pad: int | None = None
) -> Tensor:
    """Pack row-major ``[M, K]`` into ``[M/BM, K/BK, BM, BK]`` with optional padding."""
    m, k = int(a.shape[0]), int(a.shape[1])
    m_target = _round_up(m, BLOCK_M) if m_pad is None else m_pad
    k_target = _round_up(k, BLOCK_K) if k_pad is None else k_pad
    return _pack_a_kernel(a, hl.constexpr(m_target), hl.constexpr(k_target))


def pack_a_blocked_t(
    a_t: Tensor, m_pad: int | None = None, k_pad: int | None = None
) -> Tensor:
    """Pack transposed-layout ``[K, M]`` into ``[M/BM, K/BK, BM, BK]`` with optional padding."""
    k, m = int(a_t.shape[0]), int(a_t.shape[1])
    m_target = _round_up(m, BLOCK_M) if m_pad is None else m_pad
    k_target = _round_up(k, BLOCK_K) if k_pad is None else k_pad
    return _pack_a_kernel_t(a_t, hl.constexpr(m_target), hl.constexpr(k_target))


def pack_b_blocked(
    b: Tensor, k_pad: int | None = None, n_pad: int | None = None
) -> Tensor:
    """Pack row-major ``[K, N]`` into ``[N/BN, K/BK, BK, BN]`` with optional padding."""
    k, n = int(b.shape[0]), int(b.shape[1])
    k_target = _round_up(k, BLOCK_K) if k_pad is None else k_pad
    n_target = _round_up(n, BLOCK_N) if n_pad is None else n_pad
    return _pack_b_kernel(b, hl.constexpr(k_target), hl.constexpr(n_target))


def pack_b_blocked_t(
    b_t: Tensor, k_pad: int | None = None, n_pad: int | None = None
) -> Tensor:
    """Pack transposed-layout ``[N, K]`` into ``[N_pad/BN, K_pad/BK, BK, BN]`` with optional padding."""
    n, k = int(b_t.shape[0]), int(b_t.shape[1])
    k_target = _round_up(k, BLOCK_K) if k_pad is None else k_pad
    n_target = _round_up(n, BLOCK_N) if n_pad is None else n_pad
    return _pack_b_kernel_t(b_t, hl.constexpr(k_target), hl.constexpr(n_target))


def pack_b_blocked_vnni(
    b: Tensor, k_pad: int | None = None, n_pad: int | None = None
) -> Tensor:
    """Pack row-major ``[K, N]`` into VNNI blocks ``[N/BN, K/BK, BK/2, BN, 2]``.

    Block ``(j, i)`` is the ``[16, 64]`` bf16 AMX tile of
    ``B[32i:32i+32, 32j:32j+32]``: ``out[j, i, r, n, p] = B[32i + 2r + p, 32j + n]``.
    """
    k, n = int(b.shape[0]), int(b.shape[1])
    k_target = _round_up(k, BLOCK_K) if k_pad is None else k_pad
    n_target = _round_up(n, BLOCK_N) if n_pad is None else n_pad
    return _pack_b_vnni_kernel(b, hl.constexpr(k_target), hl.constexpr(n_target))


def pack_b_blocked_vnni_t(
    b_t: Tensor, k_pad: int | None = None, n_pad: int | None = None
) -> Tensor:
    """Pack transposed-layout ``[N, K]`` (e.g. ``nn.Linear`` weights) into the
    layout of :func:`pack_b_blocked_vnni` of ``b_t.T``."""
    n, k = int(b_t.shape[0]), int(b_t.shape[1])
    k_target = _round_up(k, BLOCK_K) if k_pad is None else k_pad
    n_target = _round_up(n, BLOCK_N) if n_pad is None else n_pad
    return _pack_b_vnni_kernel_t(b_t, hl.constexpr(k_target), hl.constexpr(n_target))


@per_config(backend="mlir")
def _pack_b_vnni_panels_kernel_t(b3_t: Tensor, panel: hl.constexpr) -> Tensor:
    """``[N, K/2, 2]`` K pairs of transposed B (N a multiple of ``panel``) into
    VNNI panels ``[N/panel, K/2, panel, 2]``."""
    n, pairs, vnni = b3_t.shape
    panel = int(panel)
    out = output_pool.empty(
        (n // panel, pairs, panel, vnni), dtype=b3_t.dtype, device=b3_t.device
    )
    for tp, tn in hl.tile([pairs, n]):
        out[tn.id, tp, :, :] = b3_t[tn, tp, :].permute(1, 0, 2)
    return out


# A GEMM of few rows runs one tile per thread from this K and these bytes of A
# (bf16: M x K x 2). A smaller A stays in or near L2 across a thread's tiles, so
# there is little to save and the wider tile can lose. Both limits are where the
# wider tile starts to win on EMR, with the GEMM timed alone.
_ONE_TILE_PER_THREAD_MIN_K = 6144
_ONE_TILE_PER_THREAD_MIN_A_BYTES = 3 << 19


def _one_tile_per_thread_panel(n: int, threads: int) -> int | None:
    """The widest panel, up to 512 columns, that gives each of ``threads`` an
    even share of whole-row tiles of ``n`` columns (at most 1/8 above even), if
    one wider than ``_VNNI_PANEL`` does.

    Every tile of few rows reads all of A's K for those rows, and an A beyond
    L2 streams from L3 again for each tile a thread runs. One tile per thread
    keeps most of those reads out of L3, with DRAM reads unchanged."""
    for panel in (512, 256, 128):
        panels = -(-n // panel)
        if panels >= threads and -(-panels // threads) * panel * threads * 8 <= n * 9:
            return panel
    return None


def _whole_row_panel(m: int, n: int, threads: int, panel: int) -> int | None:
    """For tiles of few rows on ``panel`` columns that leave threads without a
    tile or split the rows of a panel between threads: the widest panel, down
    to ``BLOCK_N`` columns, of at least one tile of all ``m`` rows per thread,
    if one exists; else, for one row of tiles, ``BLOCK_N`` columns.

    Tiles that split the rows of a panel read that panel once per row tile, at
    the same time on different cores; with a weight not in cache (each layer's
    weight is read once per forward pass) one tile of all rows reads it from
    memory once instead. Idle threads leave their share of the memory
    bandwidth unused."""
    panels = -(-n // panel)
    row_tiles = -(-m // _prepacked_tile_m(m, panels, panel))
    if panels * row_tiles >= threads and row_tiles == 1:
        return None
    for wide in (256, 128, _VNNI_PANEL, BLOCK_N):
        if (
            -(-n // wide) >= threads
            and _round_up(m, BLOCK_M) * wide <= _ACC_ELEMENTS
            and -(-m // _prepacked_tile_m(m, -(-n // wide), wide)) == 1
        ):
            return wide
    # No panel gives every thread a tile: tiles of all rows on the narrowest
    # panel keep the most threads busy, where its panels are enough for
    # _prepacked_tile_m to keep rows whole or there is one row of tiles. A
    # single tile stays one: two tiles of half its columns each read all of A
    # (k2's model-shape page).
    narrow = -(-n // BLOCK_N)
    if narrow >= threads // _WHOLE_ROW_THREAD_SHARE or (
        row_tiles == 1 and 1 < panels < narrow
    ):
        return BLOCK_N
    return None


def _fallback_panel(
    m: int, n: int, k: int | None, threads: int, cost: Callable[[int], int]
) -> int:
    """:func:`vnni_panel` where no panel gives every thread tiles of
    ``_MIN_SHARED_ROWS`` rows: ``_VNNI_PANEL``, unless a wider panel saves a
    quarter of its operand bytes per tile (``cost``) or removes its rest rows.

    A wider panel must not add rest rows (a second kernel after the bulk, each
    with few tiles) or padding (a strided view for the next layer's input):
    those cost more than operand bytes save, as inferred from forced panels.
    Among the rest: no rest rows, the fewest K chunks, the fewest bytes, the widest.
    Nor does K in chunks pay when 64 columns run it as one and already give the
    threads even tiles; with uneven tiles it can.
    """

    def rest(panel: int) -> bool:
        return m % _prepacked_tile_m(m, -(-n // panel), panel) != 0

    def chunks(panel: int) -> int:
        if k is None:
            return 1
        pairs = max(k // 2 // BLOCK_K * BLOCK_K, BLOCK_K)
        tile_m = _prepacked_tile_m(m, -(-n // panel), panel)
        return -(-pairs // _prepacked_k_chunk(pairs, panel, tile_m))

    narrow_rest, narrow_pad = rest(_VNNI_PANEL), n % _VNNI_PANEL != 0
    wider = [
        panel
        for panel in (256, 128)
        if (narrow_rest or not rest(panel))
        and (narrow_pad or not n % panel)
        and (
            (narrow_rest and not rest(panel))
            or 4 * cost(panel) <= 3 * cost(_VNNI_PANEL)
        )
    ]
    if not wider:
        return _VNNI_PANEL
    best = min(wider, key=lambda p: (rest(p), chunks(p), cost(p), -p))
    tile_m = _prepacked_tile_m(m, -(-n // _VNNI_PANEL), _VNNI_PANEL)
    even_tiles = not (-(-n // _VNNI_PANEL) * -(-m // tile_m)) % threads
    if even_tiles and chunks(_VNNI_PANEL) == 1 < chunks(best):
        return _VNNI_PANEL
    return best


def even_panel(n: int, threads: int | None = None, widest: int = 128) -> int | None:
    """Columns of the packed panels of ``n`` output columns that ``threads``
    (default: OpenMP's) share evenly, for tiles of one panel and all rows: of
    the multiples of ``BLOCK_N`` up to ``widest`` that give every thread a
    panel, and that divide ``n`` if it is one too (any other ``n`` is padded by
    every width), the widest whose busiest thread finishes within
    1/_FINISH_MARGIN of the soonest; ``None`` if ``n`` has none (fewer than
    ``BLOCK_N`` columns per thread). Up to 128 columns the f32 accumulator of
    2048 rows stays within ``_ACC_BYTES``, so a tile takes all of them.

    The choice does not depend on the rows, so one packed weight serves all row
    counts. Each thread streams its panels of the weight once, whatever the
    rows, and its share of the columns sets the finishing time: 96 panels of 64
    columns on 64 threads take two rounds, the second half idle, 64 panels of
    96 columns one. Of even shares the widest panels read the rows of A the
    fewest times. A padded ``n`` would make the result a strided view."""
    threads = omp_threads() if threads is None else threads
    finish = {
        panel: -(-(-(-n // panel)) // threads) * panel
        for panel in range(BLOCK_N, widest + 1, BLOCK_N)
        if -(-n // panel) >= threads and (n % panel == 0 or n % BLOCK_N)
    }
    if not finish:
        return None
    most = min(finish.values()) * (_FINISH_MARGIN + 1)
    return max(p for p, cols in finish.items() if _FINISH_MARGIN * cols <= most)


def vnni_panel(m: int, n: int, k: int | None = None) -> int:
    """Columns of :func:`pack_b_vnni_t` panels for ``m`` rows: the widest (up to
    256) that still gives every thread a tile of at least ``_MIN_SHARED_ROWS``
    rows, or one of all rows. Wider panels reuse each A row over more columns.
    Given ``k``, the widest of those whose K runs as one chunk
    (:func:`_single_k_chunk`) comes first.
    Few rows with a large K and at least 1.5 MiB of A: one tile per thread
    (:func:`_one_tile_per_thread_panel`); other few rows whose tiles would
    leave threads idle or split a panel's rows: :func:`_whole_row_panel`.
    Where no panel gives every thread tiles of ``_MIN_SHARED_ROWS`` rows: 64
    columns, unless a wider panel that
    adds no rest rows and no padding saves a quarter of the operand bytes per
    tile, or removes 64 columns' rest rows."""
    threads = omp_threads()

    # Each tile reads all K of its rows of A and of its panel, so its operand
    # bytes grow with rows + columns; rows count twice, as A is read by every
    # tile of its rows and is usually the previous layer's output, still in
    # other cores' caches.
    def cost(panel: int) -> int:
        return 2 * _prepacked_tile_m(m, -(-n // panel), panel) + panel

    if m < _MIN_SHARED_ROWS:
        # 2 bytes per element: these panels are bf16 VNNI by construction.
        if (
            k is not None
            and k >= _ONE_TILE_PER_THREAD_MIN_K
            and m * k * 2 >= _ONE_TILE_PER_THREAD_MIN_A_BYTES
        ):
            panel = _one_tile_per_thread_panel(n, threads)
            if panel is not None:
                return panel
        # One row tile does not give every thread a tile, so the threads split
        # the rows too.
        panel = min((_VNNI_PANEL, 128, 256), key=cost)
        return _whole_row_panel(m, n, threads, panel) or panel
    row_tiles = max(1, m // _MIN_SHARED_ROWS)
    fits = [panel for panel in (256, 128) if -(-n // panel) * row_tiles >= threads]
    single = [panel for panel in fits if k is not None and _single_k_chunk(panel, k)]
    if single or fits:
        return (single or fits)[0]
    return _fallback_panel(m, n, k, threads, cost)


def tall_output_tiles(m: int, n: int, k: int) -> tuple[int, int, int] | None:
    """``block_sizes`` of :func:`matmul` for an output of many short rows: one K
    chunk, whole rows per tile, as many rows as a power of two allows with the f32
    accumulator within 1 MiB. ``None`` (the default choice) unless the rows make
    whole tiles of at least ``_MIN_SHARED_ROWS`` for every thread, the columns
    whole register tiles, and the packed B chunk at most 1 MiB.

    The default tiles are as tall and narrow as the accumulator allows, and each
    column of tiles reads A's rows again from L3 or DRAM; whole rows read it once."""
    threads = omp_threads()
    if n <= 0 or n % BLOCK_N or k <= 0 or k % (2 * BLOCK_K) or n * k * 2 > 1 << 20:
        return None
    rows = 1 << ((_ACC_ELEMENTS // n).bit_length() - 1) if n <= _ACC_ELEMENTS else 0
    if rows < _MIN_SHARED_ROWS or m % rows or m // rows < threads:
        return None
    return rows, n, k


def whole_row_tiles(m: int, n: int, panel: int | None = None) -> tuple[int, int] | None:
    """``(rows, columns)`` of bf16 VNNI tiles with which each thread computes
    whole rows of an ``[m, n]`` output: one row of tiles per thread, every
    panel of it (the static schedule gives a thread consecutive tiles, panels
    innermost), so each row of A is read by one core. ``None`` unless the rows
    split evenly into tiles of at least ``_MIN_SHARED_ROWS`` and a panel of 256,
    128 or 64 columns (of ``panel`` columns, if given) divides ``n``, with the
    f32 accumulator within ``_ACC_BYTES``.

    For an A that a later kernel rewrites: lines that several cores cached
    while reading it make that rewrite slow, as when a layer's output is the
    next layer's input on every call. Whole rows keep readers per row few."""
    threads = omp_threads()
    rows = m // threads
    if m % threads or rows % BLOCK_M or rows < _MIN_SHARED_ROWS:
        return None
    for columns in (256, 128, 64) if panel is None else (panel,):
        if not n % columns and rows * columns <= _ACC_ELEMENTS:
            return rows, columns
    return None


def pack_b_vnni_t(b_t: Tensor, panel: int = _VNNI_PANEL) -> Tensor:
    """Pack transposed-layout ``[N, K]`` (e.g. ``nn.Linear`` weights, K even) into
    contiguous column panels of AMX's bf16 VNNI layout of ``b_t.T``,
    ``[N_pad/P, K_pad/2, P, 2]`` with ``P = panel`` (a multiple of 32), for
    :func:`matmul_prepacked_b`: each output tile streams one panel. N and K are
    zero-padded to whole panels first: a pack tile ragged in both would compile
    to per-element code."""
    n, k = int(b_t.shape[0]), int(b_t.shape[1])
    if k % 2 or panel % BLOCK_N:
        raise ValueError(
            f"pack_b_vnni_t() needs an even K and a panel of a multiple of "
            f"{BLOCK_N} columns, got b_t.shape={(n, k)}, panel={panel}"
        )
    n_pad, k_pad = _round_up(n, panel), _round_up(k, 2 * _PANEL_PAIRS)
    b_t = b_t.contiguous()
    if (n_pad, k_pad) != (n, k):
        b_t = pad_2d(b_t, n_pad, k_pad)
    return _pack_b_vnni_panels_kernel_t((_PANEL_PAIRS, panel))(
        b_t.view(n_pad, k_pad // 2, 2), hl.constexpr(panel)
    )


def supports(
    a: Tensor, b: Tensor, trans_a: bool = False, trans_b: bool = False
) -> bool:
    """Whether :func:`matmul` can handle this pair of operands.

    Any 2-D cpu tensor pair of matching dtype/contracted-dim is supported --
    shapes that aren't multiples of the AMX block size are zero-padded up
    to the next multiple internally (lighthouse's own non-Helion matmul
    pipeline handles arbitrary shapes the same way; this mirrors that rather
    than rejecting them).
    """
    if a.dtype != b.dtype or a.dtype not in _SUPPORTED_DTYPES:
        return False
    if a.device.type != "cpu" or b.device.type != "cpu":
        return False
    if a.dim() != 2 or b.dim() != 2:
        return False
    k_a = a.shape[0] if trans_a else a.shape[1]
    k_b = b.shape[1] if trans_b else b.shape[0]
    return k_a == k_b


def _round_up(value: int, block: int) -> int:
    return (value + block - 1) // block * block


def _pad_to(t: Tensor, shape: tuple[int, int]) -> Tensor:
    """Zero-pad a 2-D tensor up to ``shape`` (a no-op if already that shape)."""
    if tuple(t.shape) == shape:
        return t
    padded = torch.zeros(shape, dtype=t.dtype, device=t.device)
    padded[: t.shape[0], : t.shape[1]] = t
    return padded


def _split_k_partials(a3: Tensor, b3: Tensor) -> Tensor:
    """f32 partial products ``[S, M, N]`` of ``a3`` ``[M, S, C]`` and ``b3``
    ``[S, C, N]``: row-major ``A`` ``[M, K]`` and ``B`` ``[K, N]`` viewed with
    ``K = S * C``, read in place (no packing)."""
    m, splits, chunk = a3.shape
    n = b3.size(2)
    chunk = hl.specialize(chunk)
    hl.specialize(b3.size(1))
    out = output_pool.empty((splits, m, n), dtype=torch.float32, device=a3.device)
    for tile_s, tile_m, tile_n in hl.tile([splits, m, n]):
        acc = hl.zeros([tile_s, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(chunk):
            acc = acc + torch.einsum(
                "msc,scn->smn", a3[tile_m, tile_s, tile_k], b3[tile_s, tile_k, tile_n]
            )
        out[tile_s, tile_m, tile_n] = acc
    return out


def _sum_partials(partials: Tensor, dtype: torch.dtype) -> Tensor:
    """``partials`` ``[S, M, N]`` summed over S, as ``dtype``."""
    splits, m, n = partials.shape
    hl.specialize(splits)
    out = output_pool.empty((m, n), dtype=dtype, device=partials.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = partials[:, tile_m, tile_n].sum(0).to(dtype)
    return out


# Split-K tiles (rows, columns, K step): 64x128 f32 accumulators reuse each
# loaded A and B element 128 and 64 times (32x32 tiles: 32), so a K split of a
# few output tiles beats more, smaller tiles.
_SPLIT_K_TILE_M = 64
_SPLIT_K_TILE_N = 128
_SPLIT_K_STEP = 256
# K elements per split at least: shorter chunks make the partial sums (S x M x
# N f32, written and read again) cost more than the parallelism gains.
_SPLIT_K_MIN_CHUNK = 512
_SPLIT_K_PARTIALS = helion.kernel(
    _split_k_partials,
    backend="mlir",
    static_shapes=True,
    config=helion.Config(
        block_sizes=[1, _SPLIT_K_TILE_M, _SPLIT_K_TILE_N, _SPLIT_K_STEP]
    ),
)
_SPLIT_K_SUM = helion.kernel(
    _sum_partials,
    backend="mlir",
    static_shapes=True,
    config=helion.Config(block_sizes=[32, 256]),
)


@per_config(backend="mlir", static_shapes=True)
def _split_k_partials_vnni(a3: Tensor, b3: Tensor) -> Tensor:
    """:func:`_split_k_partials` of bf16 operands: each tile packs its K chunks into
    AMX's VNNI layouts, as :func:`_matmul_fused_pack`."""
    m, splits, chunk = a3.shape
    n = b3.size(2)
    chunk = hl.specialize(chunk)
    hl.specialize(b3.size(1))
    out = output_pool.empty((splits, m, n), dtype=torch.float32, device=a3.device)
    for tile_s, tile_m, tile_n in hl.tile([splits, m, n]):
        acc = hl.zeros([tile_s, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(chunk):
            a, b = a3[tile_m, tile_s, tile_k], b3[tile_s, tile_k, tile_n]
            a4 = a.reshape(a.size(0), a.size(1), a.size(2) // 2, 2)
            b4 = b.reshape(b.size(0), b.size(1) // 2, 2, b.size(2)).permute(0, 1, 3, 2)
            acc = acc + torch.einsum("mscv,scnv->smn", a4, b4)
        out[tile_s, tile_m, tile_n] = acc
    return out


# K elements per split of a bf16 split-K GEMM, and per chunk of one: a tile's packed
# operands then stay in L2, with those of the rest of the tile's K.
_SPLIT_K_VNNI_CHUNK = 2048
# Smallest K of a bf16 split-K GEMM and, per unit of K, its most output elements: the
# partial sums take S x M x N f32, the operands (M + N) x K bf16.
_SPLIT_K_VNNI_MIN_K = 8192
_SPLIT_K_VNNI_MAX_OUTPUT = 16


def _split_k_vnni_tiles(m: int, n: int, k: int) -> tuple[int, int, int] | None:
    """Splits and tile (rows, columns) of :func:`_split_k_partials_vnni` for a bf16
    GEMM of few output elements for its K, or ``None``. Tiles are columns of up to
    128, as tall as one tile per thread allows, narrower when that leaves less
    than 64 rows (:func:`_matmul_fused_pack`'s tiles of such outputs are so small
    that each operand element is read by many of them)."""
    if (
        k < _SPLIT_K_VNNI_MIN_K
        or m * n > _SPLIT_K_VNNI_MAX_OUTPUT * k
        or m % BLOCK_M
        or n % BLOCK_N
    ):
        return None
    threads = omp_threads()
    splits = min(threads, k // _SPLIT_K_VNNI_CHUNK)
    while splits > 1 and k % (splits * 2 * BLOCK_K):
        splits -= 1
    if splits < 2:
        return None
    tile_m, tile_n = m, next(c for c in (4 * BLOCK_N, 64, BLOCK_N) if n % c == 0)

    def short() -> bool:
        idle = (m // tile_m) * (n // tile_n) * splits < threads
        return idle or tile_m * tile_n > _ACC_ELEMENTS

    while short() and tile_m % 64 == 0 and tile_m > 64:
        tile_m //= 2
    while short() and tile_n > BLOCK_N:
        tile_n //= 2
    while short() and tile_m % 64 == 0:
        tile_m //= 2
    return splits, tile_m, tile_n


def _split_k_vnni_call(
    a: Tensor, b: Tensor, tiles: tuple[int, int, int]
) -> Callable[[Tensor, Tensor], Tensor]:
    """``a @ b`` as :func:`_matmul_split_k`, of bf16 operands on
    :func:`_split_k_vnni_tiles`, with its host work done once where the backend
    has native calls."""
    splits, tile_m, tile_n = tiles
    m, k = map(int, a.shape)
    n, part = int(b.shape[1]), k // splits
    chunk = _SPLIT_K_VNNI_CHUNK if part % _SPLIT_K_VNNI_CHUNK == 0 else part
    kernel = _split_k_partials_vnni((1, tile_m, tile_n, chunk))

    def partials(a: Tensor, b: Tensor) -> Tensor:
        a, b = a.contiguous(), b.contiguous()
        return kernel(a.view(m, splits, part), b.view(splits, part, n))

    def total(parts: Tensor) -> Tensor:
        return _SPLIT_K_SUM(parts, a.dtype)

    if _prepared_call is not None and a.is_contiguous() and b.is_contiguous():
        args = (a.view(m, splits, part), b.view(splits, part, n))
        partials = (
            _prepared_call(
                kernel.bind(args), args, [0, 1], partials, views=[(m, k), (k, n)]
            )
            or partials
        )
        args = (partials(a, b), a.dtype)
        total = _prepared_call(_SPLIT_K_SUM.bind(args), args, [0], total) or total
    return lambda a, b: total(partials(a, b))


def _split_k(
    m: int,
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    bias: Tensor | None,
    scale: Tensor | None,
    shift: Tensor | None,
    epilogue: Callable[[Tensor], Tensor],
) -> int:
    """K splits of an f32 GEMM with fewer 64x128 output tiles than threads,
    whole tiles and a K of whole chunks (0: run it unsplit). The splits fill
    the threads: e.g. 256x256x8192 on 64 threads, 8 tiles x 8 splits."""
    if trans_a or trans_b or bias is not None or scale is not None or shift is not None:
        return 0
    if epilogue is not identity_epilogue:
        return 0
    if m % _SPLIT_K_TILE_M or n % _SPLIT_K_TILE_N:
        return 0
    threads = omp_threads()
    tiles = (m // _SPLIT_K_TILE_M) * (n // _SPLIT_K_TILE_N)
    splits = 1
    while (
        tiles * splits * 2 <= threads
        and k % (splits * 2 * _SPLIT_K_STEP) == 0
        and k // (splits * 2) >= _SPLIT_K_MIN_CHUNK
    ):
        splits *= 2
    return splits if splits > 1 else 0


def _matmul_split_k(a: Tensor, b: Tensor, splits: int) -> Tensor:
    """``a @ b`` (f32 row-major) as ``splits`` K chunks read in place, then a
    sum of the partial products: both are Helion kernels, so no other
    runtime's threads run between them."""
    m, k = map(int, a.shape)
    n = int(b.shape[1])
    a, b = a.contiguous(), b.contiguous()
    partials = _SPLIT_K_PARTIALS(
        a.view(m, splits, k // splits), b.view(splits, k // splits, n)
    )
    return _SPLIT_K_SUM(partials, a.dtype)


def _f32_chunk_dot(
    a: Tensor,
    b: Tensor,
    tile_m: object,
    tile_n: object,
    tile_k: object,
    trans_a: bool,
    trans_b: bool,
) -> Tensor:
    """``a @ b`` of f32 ``[M, K]`` and ``[K, N]`` (``a`` ``[K, M]`` with
    ``trans_a``, ``b`` ``[N, K]`` with ``trans_b``) on one tile and K chunk,
    each operand packed into 32x32 blocks: ``[TM/32, TK/32, 32, 32]`` and
    ``[TN/32, TK/32, 32, 32]``, the blocked layout of :func:`pack_a_blocked`
    and :func:`pack_b_blocked`. The packs land in private buffers."""
    bm, bn, bk = (
        tile_m.block_size // 32,
        tile_n.block_size // 32,
        tile_k.block_size // 32,
    )
    if trans_a:
        a4 = a[tile_k, tile_m].reshape(bk, 32, bm, 32).permute(2, 0, 3, 1)
    else:
        a4 = a[tile_m, tile_k].reshape(bm, 32, bk, 32).permute(0, 2, 1, 3)
    if trans_b:
        b4 = b[tile_n, tile_k].reshape(bn, 32, bk, 32).permute(0, 2, 3, 1)
    else:
        b4 = b[tile_k, tile_n].reshape(bk, 32, bn, 32).permute(2, 0, 1, 3)
    return torch.einsum("akmc,bkcn->abmn", a4, b4)


def _matmul_f32_fused_pack(
    a: Tensor,
    b: Tensor,
    epilogue: Callable[[Tensor], Tensor],
    trans_a: hl.constexpr,
    trans_b: hl.constexpr,
) -> Tensor:
    """``epilogue(a @ b)`` of f32 row-major ``[M, K]`` and ``[K, N]`` (``[K, M]``
    with ``trans_a``, ``[N, K]`` with ``trans_b``), all extents whole tiles and
    K chunks (:func:`_f32_fused_tiles`).

    Each tile packs the A and B chunks it needs per K step into 32x32 blocks in
    private buffers (:func:`_f32_chunk_dot`) and accumulates in blocks
    ``[TM/32, TN/32, 32, 32]``, whose last two dims get the 8x32 FMA register
    tile; the accumulator is stored straight into row-major C. Separate pack
    kernels cost more: their output blocks are read by many cores, so
    rewriting those lines on the next call invalidates copies in other cores'
    caches.
    """
    if trans_a:
        k, m = a.shape
    else:
        m, k = a.shape
    n = b.shape[0] if trans_b else b.shape[1]
    out = output_pool.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros(
            [tile_m.block_size // 32, tile_n.block_size // 32, 32, 32],
            dtype=torch.float32,
        )
        for tile_k in hl.tile(k):
            acc = acc + _f32_chunk_dot(a, b, tile_m, tile_n, tile_k, trans_a, trans_b)
        y = epilogue(acc).permute(0, 2, 1, 3)
        out[tile_m, tile_n] = y.reshape(tile_m.block_size, tile_n.block_size).to(
            a.dtype
        )
    return out


# Tiles of :func:`_matmul_f32_fused_pack`: 256x256 tiles reuse each packed A and B
# element 256 times per 8x32 register tile pass; a 128-deep K chunk keeps a block
# column of the packed B chunk (128 x 32 x 4 B = 16 KiB) in L1 across the tile's
# row blocks.
_F32_TILE = 256
_F32_MIN_TILE = 64
_F32_K_CHUNK = 128
_F32_FUSED_KERNELS: dict[tuple[int, ...], helion.Kernel] = {}


def _f32_fused_tiles(m: int, n: int, k: int) -> tuple[int, int, int] | None:
    """Tiles (rows, columns, K chunk) of :func:`_matmul_f32_fused_pack`, or
    ``None`` unless the extents are whole tiles and chunks (the kernel has no
    partial tiles; other shapes take the blocked path). Starts from
    ``_F32_TILE`` squares and halves the longer side, down to
    ``_F32_MIN_TILE``, while there are fewer tiles than threads."""
    tile_k = next((c for c in (_F32_K_CHUNK, 64, 32) if k % c == 0), None)
    if tile_k is None:
        return None

    def side(extent: int) -> int | None:
        return next(
            (t for t in (_F32_TILE, 128, _F32_MIN_TILE) if extent % t == 0), None
        )

    tile_m, tile_n = side(m), side(n)
    if tile_m is None or tile_n is None:
        return None
    threads = omp_threads()
    while (m // tile_m) * (n // tile_n) < threads:
        if tile_m >= tile_n and tile_m > _F32_MIN_TILE:
            tile_m //= 2
        elif tile_n > _F32_MIN_TILE:
            tile_n //= 2
        else:
            break
    return tile_m, tile_n, tile_k


def _matmul_f32_fused(
    a: Tensor,
    b: Tensor,
    trans_a: bool,
    trans_b: bool,
    epilogue: Callable[[Tensor], Tensor],
) -> Tensor | None:
    """:func:`_matmul_f32_fused_pack` of ``a`` and ``b``, or ``None`` if their
    shape does not fit it. Bound kernels are cached like the bf16 ones."""
    m = int(a.shape[1]) if trans_a else int(a.shape[0])
    n = int(b.shape[0]) if trans_b else int(b.shape[1])
    k = int(a.shape[0]) if trans_a else int(a.shape[1])
    key = ("f32", m, n, k, trans_a, trans_b, omp_threads(), epilogue)
    if (cached := _FUSED_PACK_BOUND.get(key)) is None:
        tiles = _f32_fused_tiles(m, n, k)
        if tiles is None:
            return None
        if tiles not in _F32_FUSED_KERNELS:
            _F32_FUSED_KERNELS[tiles] = helion.kernel(
                _matmul_f32_fused_pack,
                backend="mlir",
                static_shapes=True,
                config=helion.Config(block_sizes=list(tiles)),
            )
        a, b = a.contiguous(), b.contiguous()
        consts = (hl.constexpr(trans_a), hl.constexpr(trans_b))
        bound = _F32_FUSED_KERNELS[tiles].bind((a, b, epilogue, *consts))
        cached = _FUSED_PACK_BOUND[key] = (bound, consts)
        if len(_FUSED_PACK_BOUND) > _FUSED_PACK_BOUND_SIZE:
            _FUSED_PACK_BOUND.popitem(last=False)
    else:
        _FUSED_PACK_BOUND.move_to_end(key)
    bound, consts = cached
    return bound(a.contiguous(), b.contiguous(), epilogue, *consts)


def matmul(
    a: Tensor,
    b: Tensor,
    trans_a: bool = False,
    trans_b: bool = False,
    bias: Tensor | None = None,
    epilogue: Callable[[Tensor], Tensor] = identity_epilogue,
    block_sizes: Sequence[int] | None = None,
    scale: Tensor | None = None,
    shift: Tensor | None = None,
) -> Tensor:
    """``epilogue((op(A) @ op(B) + bias) * scale + shift)``, ``op`` transposing
    with ``trans_a``/``trans_b``.

    No pre-packing. bf16 runs the fused kernel (:func:`_matmul_fused_pack`): B
    is packed per output tile, A read in place (with ``trans_a``, packed per
    tile too), partial edge tiles handle any shape, and operands smaller than
    one tile are zero-padded to one; ``block_sizes`` (tile rows, columns, K
    chunk) overrides its tile choice. f32 without bias, scale or shift runs
    :func:`_matmul_f32_fused_pack` when M, N and K are whole tiles and K
    chunks (:func:`_f32_fused_tiles`; ``block_sizes`` is ignored), else both
    operands are packed into 32x32 blocks by separate kernels, zero-padded to
    block multiples (:func:`_matmul_blocked_kernel`). ``bias``, ``scale`` and
    ``shift`` are ``[N]`` (``scale``/``shift`` also ``[1]``), broadcast over
    rows. ``epilogue`` is fused into the same kernel as the contraction (see
    module docstring), not a separate pass.

    Raises ``ValueError`` if the operands aren't otherwise compatible (mismatched
    dtype/device/rank/contracted-dim -- see :func:`supports`) instead of
    silently falling back to eager PyTorch -- a silent fallback would benchmark
    eager while looking like it benchmarked the Helion kernel. Callers that
    need a fallback must check :func:`supports` themselves and choose one
    explicitly.
    """
    if not supports(a, b, trans_a=trans_a, trans_b=trans_b):
        raise ValueError(
            f"matmul() does not support these operands (trans_a={trans_a}, "
            f"trans_b={trans_b}): a.shape={tuple(a.shape)} a.dtype={a.dtype} "
            f"a.device={a.device}, b.shape={tuple(b.shape)} b.dtype={b.dtype} "
            f"b.device={b.device}. dtype must be one of {_SUPPORTED_DTYPES}, "
            "both tensors must be 2-D on cpu with a matching contracted dim. "
            "Check supports() before calling, or use torch.matmul directly "
            "for unsupported cases."
        )

    m = int(a.shape[1]) if trans_a else int(a.shape[0])
    n = int(b.shape[0]) if trans_b else int(b.shape[1])
    k = int(a.shape[0]) if trans_a else int(a.shape[1])

    m_pad = _round_up(m, BLOCK_M)
    n_pad = _round_up(n, BLOCK_N)
    k_pad = _round_up(k, BLOCK_K)

    if a.dtype == torch.bfloat16:
        if (
            bias is None
            and scale is None
            and shift is None
            and epilogue is identity_epilogue
            and block_sizes is None
            and not (trans_a or trans_b)
            and m * n <= _SPLIT_K_VNNI_MAX_OUTPUT * k
        ):
            key = ("split_k", m, n, k, omp_threads())
            if (cached := _FUSED_PACK_BOUND.get(key)) is not None:
                _FUSED_PACK_BOUND.move_to_end(key)
                return cached[0](a, b)
            if (split := _split_k_vnni_tiles(m, n, k)) is not None:
                cached = _FUSED_PACK_BOUND[key] = (_split_k_vnni_call(a, b, split), ())
                if len(_FUSED_PACK_BOUND) > _FUSED_PACK_BOUND_SIZE:
                    _FUSED_PACK_BOUND.popitem(last=False)
                return cached[0](a, b)
        scale = _affine_vector(scale, n, n, a)
        shift = _affine_vector(shift, n, n, a)
        if min(m, n) >= BLOCK_M and (k == BLOCK_K or k >= 2 * BLOCK_K):
            bound, consts = _matmul_fused_pack_bound(
                a,
                b,
                bias,
                epilogue,
                trans_a,
                trans_b,
                tiles=block_sizes,
                scale=scale,
                shift=shift,
            )
            return bound(a, b, bias, scale, shift, epilogue, *consts)
        # Smaller than one tile: padded to one (K to one AMX step of 32, or pairs).
        k_fused = k_pad if k_pad == BLOCK_K else _round_up(k, 2 * BLOCK_K)
        a_p = pad_2d(a, k_fused, m_pad) if trans_a else pad_2d(a, m_pad, k_fused)
        b_p = pad_2d(b, n_pad, k_fused) if trans_b else pad_2d(b, k_fused, n_pad)
        bias_p, scale_p, shift_p = (
            None if v is None else pad_2d(v.reshape(1, n), 1, n_pad)[0]
            for v in (bias, scale, shift)
        )
        bound, consts = _matmul_fused_pack_bound(
            a_p,
            b_p,
            bias_p,
            epilogue,
            trans_a,
            trans_b,
            tiles=block_sizes,
            scale=scale_p,
            shift=shift_p,
        )
        return bound(a_p, b_p, bias_p, scale_p, shift_p, epilogue, *consts)[:m, :n]

    splits = _split_k(m, n, k, trans_a, trans_b, bias, scale, shift, epilogue)
    if splits:
        return _matmul_split_k(a, b, splits)
    if bias is None and scale is None and shift is None:
        fused = _matmul_f32_fused(a, b, trans_a, trans_b, epilogue)
        if fused is not None:
            return fused
    a4 = (
        pack_a_blocked_t(a, m_pad=m_pad, k_pad=k_pad)
        if trans_a
        else pack_a_blocked(a, m_pad=m_pad, k_pad=k_pad)
    )
    b4 = (
        pack_b_blocked_t(b, k_pad=k_pad, n_pad=n_pad)
        if trans_b
        else pack_b_blocked(b, k_pad=k_pad, n_pad=n_pad)
    )
    if scale is not None or shift is not None:
        blocks = (n_pad // BLOCK_N, 1, BLOCK_N)
        out4 = _matmul_blocked_kernel_affine(
            a4,
            b4,
            _affine_vector(bias, n, n_pad, a, 0.0).reshape(blocks),
            _affine_vector(scale, n, n_pad, a, 1.0).reshape(blocks),
            _affine_vector(shift, n, n_pad, a, 0.0).reshape(blocks),
            epilogue,
        )
    elif bias is None:
        out4 = _matmul_blocked_kernel(a4, b4, epilogue)
    else:
        bias_padded = _pad_to(bias.reshape(1, -1), (1, n_pad)).reshape(-1)
        bias3 = bias_padded.reshape(n_pad // BLOCK_N, 1, BLOCK_N)
        out4 = _matmul_blocked_kernel_bias(a4, b4, bias3, epilogue)
    out = out4.reshape(m_pad, n_pad)
    return out[:m, :n]


def _affine_vector(
    vector: Tensor | None, n: int, n_pad: int, like: Tensor, fill: float | None = None
) -> Tensor | None:
    """``vector`` (``[1]`` or ``[n]``) as a contiguous ``[n_pad]`` in ``like``'s
    dtype; ``None`` stays ``None`` unless ``fill`` is given."""
    if vector is None:
        if fill is None:
            return None
        return torch.full((n_pad,), fill, dtype=like.dtype, device=like.device)
    if vector.numel() not in (1, n) or vector.dim() > 1:
        raise ValueError(
            f"affine vector must be scalar or have shape (1,) or ({n},), "
            f"got {tuple(vector.shape)}"
        )
    vector = vector.to(dtype=like.dtype, device=like.device).reshape(-1)
    if vector.numel() == 1:
        return vector.expand(n_pad).contiguous()
    return _pad_to(vector.reshape(1, -1), (1, n_pad)).reshape(-1)


def matmul_prepacked_b(
    a: Tensor,
    b4: Tensor,
    n: int,
    bias: Tensor | None = None,
    epilogue: Callable[[Tensor], Tensor] = identity_epilogue,
    scale: Tensor | None = None,
    shift: Tensor | None = None,
) -> Tensor:
    """Multiply row-major ``a`` by a RHS produced by ``pack_b_blocked_t`` or, for
    bf16, :func:`pack_b_vnni_t`; ``scale``/``shift`` as in :func:`matmul`.

    Only the runtime activation is packed on each call (not even that for a
    VNNI-packed RHS). ``n`` is the original output width before padding;
    callers own the lifetime and invalidation of ``b4`` and must repack it when
    the source weight changes.
    """
    if a.dim() == 2 and b4.dim() == 4 and b4.shape[-1] == 2:
        return _matmul_prepacked_vnni_call(
            a,
            b4,
            n,
            bias,
            epilogue,
            _affine_vector(scale, n, n, a),
            _affine_vector(shift, n, n, a),
        )
    if scale is not None or shift is not None:
        return matmul_prepacked_b_affine(
            a, b4, n, bias, _affine_vector(scale, n, n, a, 1.0), shift, epilogue
        )
    if a.dim() != 2 or b4.dim() != 4:
        raise ValueError(
            f"matmul_prepacked_b() expects rank-2 a and rank-4 b4, got "
            f"a.shape={tuple(a.shape)} and b4.shape={tuple(b4.shape)}"
        )
    if a.dtype != b4.dtype or a.device != b4.device:
        raise ValueError(
            "matmul_prepacked_b() requires matching dtype and device: "
            f"a=({a.dtype}, {a.device}), b4=({b4.dtype}, {b4.device})"
        )

    blocks_n, blocks_k, block_k, block_n = map(int, b4.shape)
    if block_k != BLOCK_K or block_n != BLOCK_N:
        raise ValueError(
            f"invalid packed RHS block shape {tuple(b4.shape)}; "
            f"expected trailing dimensions ({BLOCK_K}, {BLOCK_N})"
        )

    m, k = map(int, a.shape)
    m_pad = _round_up(m, BLOCK_M)
    k_pad = _round_up(k, BLOCK_K)
    n_pad = blocks_n * BLOCK_N
    if (
        blocks_k * BLOCK_K != k_pad
        or not 0 < n <= n_pad
        or _round_up(n, BLOCK_N) != n_pad
    ):
        raise ValueError(
            f"packed RHS shape {tuple(b4.shape)} is incompatible with "
            f"a.shape={tuple(a.shape)} and n={n}"
        )

    if a.dtype == torch.float32 and k == k_pad:
        if bias is not None and (bias.dim() != 1 or int(bias.shape[0]) != n):
            raise ValueError(f"bias must have shape ({n},), got {tuple(bias.shape)}")
        # A read in place: packing it per call costs a kernel, and most right
        # after the GEMM that wrote its buffer.
        return _matmul_prepacked_rows_call(a, b4, n, bias, epilogue)
    a4 = pack_a_blocked(a, m_pad=m_pad, k_pad=k_pad)
    if bias is None:
        out4 = _matmul_blocked_kernel(a4, b4, epilogue)
    else:
        if bias.dim() != 1 or int(bias.shape[0]) != n:
            raise ValueError(f"bias must have shape ({n},), got {tuple(bias.shape)}")
        bias_padded = _pad_to(bias.reshape(1, -1), (1, n_pad)).reshape(-1)
        bias3 = bias_padded.reshape(blocks_n, 1, BLOCK_N)
        out4 = _matmul_blocked_kernel_bias(a4, b4, bias3, epilogue)
    return out4.reshape(m_pad, n_pad)[:m, :n]


# Rows of one AMX tile register (TMUL's maximum; a BLOCK_M register tile is two):
# activations of fewer than 2 * _HALF_TILE_ROWS rows run in one tile of their
# rows (the backend pads a rest of rows to a whole AMX tile); one row is staged
# into this many.
_HALF_TILE_ROWS = 16
# Bytes of x up to which a prepared call stages it (copies it into a buffer of
# whole row tiles, kept with the call) on every call; larger x take the general
# path, which pads only the rest rows. An eighth of the 2 MiB L2: the copy and
# the GEMM's reads of it stay in the calling core's L2 next to the panels.
_MAX_STAGE_BYTES = 256 << 10


def prepacked_b_call(
    a: Tensor,
    b4: Tensor,
    n: int,
    bias: Tensor | None = None,
    epilogue: Callable[[Tensor], Tensor] = identity_epilogue,
    scale: Tensor | None = None,
    shift: Tensor | None = None,
    tile_m: int | None = None,
) -> Callable[[Tensor], Tensor]:
    """``lambda x: matmul_prepacked_b(x, b4, n, bias, epilogue, scale, shift)``
    with the host work of a call (operand views, tile choice, kernel lookup)
    done once, for activations like ``a``: the same shape and dtype,
    contiguous; others, and cases with partial row tiles, take
    :func:`matmul_prepacked_b`. ``bias``, ``scale`` and ``shift`` are
    constants of the prepared call: the caller rebuilds it when they change
    (:func:`~.linear.linear_affine` keys them by storage and
    ``_version``, so ``load_state_dict`` and in-place ops are seen; an
    in-place change through ``.data``, which leaves ``_version`` unchanged,
    is not seen in every layout). Valid while ``OMP_NUM_THREADS`` stays the
    same. ``tile_m`` sets the rows of a bf16 VNNI tile (a multiple of
    ``BLOCK_M`` dividing ``a``'s rows; e.g. from :func:`whole_row_tiles`).

    Without ``tile_m``, activations of 2 to 31 rows run in one tile of their
    rows. bf16 activations of up to ``_MAX_STAGE_BYTES`` of one row, of rows
    that aren't whole tiles, or of an odd K, are staged: each call copies
    ``x`` into a zeroed buffer of whole tiles of rows (16 for one row) and
    even K, owned by the prepared call, and the result is a view of the
    first rows of the result. Calls on one prepared call are
    serialized by a lock around the copy and the GEMM; the buffer is a normal
    tensor, so calls in and out of ``torch.inference_mode()`` both work."""

    def general(x: Tensor) -> Tensor:
        return matmul_prepacked_b(x, b4, n, bias, epilogue, scale, shift)

    # Operands matmul_prepacked_b rejects (or handles specially) take it.
    if (
        a.dim() != 2
        or b4.dim() != 4
        or a.dtype != b4.dtype
        or a.device != b4.device
        or (
            bias is not None
            and (bias.dim() != 1 or int(bias.shape[0]) != n or bias.device != a.device)
        )
    ):
        return general
    m, k = map(int, a.shape)
    if m == 0:  # no rows: no tile to prepare; the general path returns [0, n]
        return general
    shape, dtype = a.shape, a.dtype
    a = a.contiguous()
    stage = None
    if b4.shape[-1] == 2:
        panels, pairs_b, panel, _ = map(int, b4.shape)
        n_pad = panels * panel
        if tile_m is None:
            tile_m = _prepacked_tile_m(m, panels, panel)
            if 1 < m < 2 * _HALF_TILE_ROWS:
                # Few rows in one tile of their rows, read in place. A single
                # row is a rank-reduced product the backend keeps off AMX, so
                # it is staged into one tile of rows below.
                tile_m = m
            if (m % tile_m or k % 2) and m * k * a.element_size() <= _MAX_STAGE_BYTES:
                # One row, rows past 32 short of a whole tile, or an odd K (a
                # weight packed with a zero K column, see linear's
                # _pack_weight): each call copies x into a zeroed buffer,
                # kept with the call, and runs on that: one row into 16 rows,
                # 2-31 rows as they are (odd K only), more rows into whole
                # 32-row tiles; K made even. A partial row tile of a grid
                # would be masked; the general path pads and splits the rows
                # on every call.
                if m == 1:
                    m_stage = tile_m = _HALF_TILE_ROWS
                elif m < 2 * _HALF_TILE_ROWS:
                    m_stage = tile_m = m
                else:
                    m_stage = _round_up(m, BLOCK_M)
                    tile_m = _prepacked_tile_m(m_stage, panels, panel)
                if m_stage % tile_m == 0 and dtype == torch.bfloat16:
                    # Not an inference tensor, so that calls in and out of
                    # torch.inference_mode() may write it.
                    with torch.inference_mode(False):
                        stage = torch.zeros(
                            (m_stage, k + k % 2), dtype=dtype, device=a.device
                        )
        elif tile_m <= 0 or tile_m % BLOCK_M:
            raise ValueError(f"tile_m must be a positive multiple of {BLOCK_M}")
        k_even = k + k % 2 if stage is not None else k
        m_run = int(stage.shape[0]) if stage is not None else m
        if (
            dtype != torch.bfloat16
            or k_even % 2
            or panel % BLOCK_N
            or m_run % tile_m
            or (tile_m % BLOCK_M and tile_m != m_run)
            or 2 * pairs_b != _round_up(k_even, 2 * _PANEL_PAIRS)
            or _round_up(n, panel) != n_pad
        ):
            return general

        def panels2(vector: Tensor | None) -> Tensor | None:
            # As _matmul_prepacked_vnni_call lays them out.
            if vector is None:
                return None
            row = vector.reshape(1, n)
            return (row if n == n_pad else pad_2d(row, 1, n_pad)).view(panels, panel)

        bias2 = panels2(bias)
        scale2 = panels2(_affine_vector(scale, n, n, a))
        shift2 = panels2(_affine_vector(shift, n, n, a))
        if stage is not None:
            with torch.inference_mode(False):
                stage3 = stage.view(m_run, k_even // 2, 2)
            bound, consts = _prepacked_bound(
                stage3, b4, bias2, scale2, shift2, epilogue, tile_m
            )
            args = (stage3, b4, bias2, scale2, shift2, epilogue, *consts)

            def gemm(staged3: Tensor) -> Tensor:
                return bound(staged3, *args[1:])

            if _prepared_call is not None:
                gemm(stage3)  # the native run is recorded by a first call
                gemm = _prepared_call(bound, args, [0], gemm) or gemm
            with torch.inference_mode(False):
                copy_in = _stage_copy(a, stage)
            # The stage is shared by every call of this prepared call: one
            # call at a time writes and reads it.
            lock = threading.Lock()

            def staged(x: Tensor) -> Tensor:
                if x.shape != shape or x.dtype is not dtype or not x.is_contiguous():
                    return general(x)
                with lock:
                    copy_in(x)
                    out = gemm(stage3)
                # The first m rows of a result of whole row tiles: the view
                # keeps all of them alive.
                return out.view(m_run, n_pad)[:m, :n]

            return staged
        pairs = (m, k // 2, 2)
        bound, consts = _prepacked_bound(
            a.view(pairs), b4, bias2, scale2, shift2, epilogue, tile_m
        )
        bound_args = (a.view(pairs), b4, bias2, scale2, shift2, epilogue, *consts)

        def run(x: Tensor) -> Tensor:
            return bound(x.view(pairs), b4, bias2, scale2, shift2, epilogue, *consts)

    elif scale is not None or shift is not None:
        # The affine blocked path keeps its per-call staging.
        return general
    else:
        blocks_n, blocks_k, block_k, block_n = map(int, b4.shape)
        n_pad = blocks_n * BLOCK_N
        if (
            dtype != torch.float32
            or (block_k, block_n) != (BLOCK_K, BLOCK_N)
            or blocks_k * BLOCK_K != k
            or m % BLOCK_M
            or _round_up(n, BLOCK_N) != n_pad
        ):
            return general
        b3, bias2 = _rows_operands(b4, n, bias)
        bound = _rows_bound(a, b3, bias2, epilogue)
        bound_args = (a, b3, bias2, epilogue)

        def run(x: Tensor) -> Tensor:
            return bound(x, b3, bias2, epilogue)

    def call(x: Tensor) -> Tensor:
        if x.shape != shape or x.dtype is not dtype or not x.is_contiguous():
            return general(x)
        out = run(x).view(m, n_pad)
        return out if n == n_pad else out[:, :n]

    if n != n_pad or _prepared_call is None:
        return call
    # The same call natively: x (contiguous, this shape and dtype) as the
    # kernel's operand view, the result as [M, N]; anything else takes call.
    prepared = _prepared_call(
        bound, bound_args, [0], call, views=[tuple(shape)], result_shape=(m, n_pad)
    )
    return call if prepared is None else prepared


def matmul_prepacked_b_affine(
    a: Tensor,
    b4: Tensor,
    n: int,
    bias: Tensor | None,
    post_scale: Tensor,
    post_bias: Tensor | None = None,
    epilogue: Callable[[Tensor], Tensor] = identity_epilogue,
) -> Tensor:
    """Prepacked RHS matmul with a per-output affine post-op."""
    blocks_n, blocks_k, block_k, block_n = map(int, b4.shape)
    m, k = map(int, a.shape)
    m_pad = _round_up(m, BLOCK_M)
    k_pad = _round_up(k, BLOCK_K)
    n_pad = blocks_n * BLOCK_N
    if (
        a.dim() != 2
        or b4.dim() != 4
        or a.dtype != b4.dtype
        or a.device != b4.device
        or block_k != BLOCK_K
        or block_n != BLOCK_N
        or blocks_k * BLOCK_K != k_pad
        or not 0 < n <= n_pad
        or _round_up(n, BLOCK_N) != n_pad
    ):
        raise ValueError(
            f"packed RHS shape {tuple(b4.shape)} is incompatible with "
            f"a.shape={tuple(a.shape)} and n={n}"
        )

    def prepare(vector: Tensor | None, fill: float) -> Tensor:
        if vector is None:
            return torch.full((n_pad,), fill, dtype=a.dtype, device=a.device)
        if vector.dim() > 1 or (
            vector.dim() == 1 and int(vector.shape[0]) not in (1, n)
        ):
            raise ValueError(
                f"affine vector must be scalar or have shape (1,) or ({n},), "
                f"got {tuple(vector.shape)}"
            )
        vector = vector.to(dtype=a.dtype, device=a.device)
        if vector.numel() == 1:
            return vector.expand(n_pad).contiguous()
        return _pad_to(vector.reshape(1, -1), (1, n_pad)).reshape(-1)

    a4 = pack_a_blocked(a, m_pad=m_pad, k_pad=k_pad)
    bias3 = prepare(bias, 0.0).reshape(blocks_n, 1, BLOCK_N)
    scale3 = prepare(post_scale, 1.0).reshape(blocks_n, 1, BLOCK_N)
    post_bias3 = prepare(post_bias, 0.0).reshape(blocks_n, 1, BLOCK_N)
    out4 = _matmul_blocked_kernel_affine(a4, b4, bias3, scale3, post_bias3, epilogue)
    return out4.reshape(m_pad, n_pad)[:m, :n]


def _bmm_direct(a: Tensor, b: Tensor) -> Tensor:
    """Batched f32 ``a @ b``, the batch a grid dim: one kernel, A and B read in
    place (no packing), output tiles of all batches shared by the threads."""
    batch, m, k = a.shape
    n = b.size(2)
    k = hl.specialize(k)
    hl.specialize(b.size(1))
    out = output_pool.empty((batch, m, n), dtype=a.dtype, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + torch.bmm(a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n])
        out[tile_b, tile_m, tile_n] = acc.to(a.dtype)
    return out


# Tiles of _bmm_direct (batch, rows, columns, K step): 128x256 f32 tiles with
# 128-deep K steps (a 128 KiB B chunk, in L2) were the fastest of the configs tried.
_BMM_TILES = (1, 128, 256, 128)
_BMM_KERNELS: dict[tuple[int, ...], helion.Kernel] = {}


def _bmm_batched(a: Tensor, b: Tensor, out: Tensor) -> Tensor:
    """Batched bf16 ``a @ b`` with the batch a grid dim, into ``out``: each tile packs its
    K chunks into AMX's VNNI layouts, as :func:`_matmul_fused_pack`."""
    batch, m, k = a.shape
    n = b.size(2)
    k = hl.specialize(k)
    hl.specialize(b.size(1))
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a_tile = a[tile_b, tile_m, tile_k]
            b_tile = b[tile_b, tile_k, tile_n]
            a4 = a_tile.reshape(a_tile.size(0), a_tile.size(1), a_tile.size(2) // 2, 2)
            b4 = b_tile.reshape(
                b_tile.size(0), b_tile.size(1) // 2, 2, b_tile.size(2)
            ).permute(0, 1, 3, 2)
            acc = acc + torch.einsum("bmcv,bcnv->bmn", a4, b4)
        out[tile_b, tile_m, tile_n] = acc.to(a.dtype)
    return out


_BMM_MAX_K_CHUNK = 512
"""K elements per chunk of :func:`_bmm_batched`: the best of the chunks tried on EMR."""


_BMM_MAX_ACC_BYTES = _ACC_BYTES
"""Bytes of a tile's f32 accumulator (:data:`_ACC_BYTES`)."""
_BMM_MIN_BATCH = 4
"""Slices below which the per-slice kernels stay: the batched form wins from here on EMR."""


def _bmm_batched_tiles(batch: int, m: int, n: int, k: int) -> tuple[int, ...] | None:
    """Block sizes of :func:`_bmm_batched`: a whole slice per tile, the larger of rows and
    columns halved until each thread has a tile and the accumulator fits
    :data:`_BMM_MAX_ACC_BYTES`, or the tile is one AMX block; K in chunks up to
    :data:`_BMM_MAX_K_CHUNK`. ``None`` for few slices (:data:`_BMM_MIN_BATCH`) or where the
    tiles wouldn't be whole AMX blocks."""
    threads = omp_threads()
    if batch < _BMM_MIN_BATCH or m % BLOCK_M or n % BLOCK_N or k % (2 * BLOCK_K):
        return None
    tile_m, tile_n = m, n
    while (
        batch * (m // tile_m) * (n // tile_n) < threads
        or tile_m * tile_n * 4 > _BMM_MAX_ACC_BYTES
    ):
        if tile_n >= tile_m and tile_n % (2 * BLOCK_N) == 0:
            tile_n //= 2
        elif tile_m % (2 * BLOCK_M) == 0:
            tile_m //= 2
        elif tile_n % (2 * BLOCK_N) == 0:
            tile_n //= 2
        else:
            break  # Idle threads cost less than a parallel kernel per small slice.
    if tile_m == BLOCK_M and tile_n == BLOCK_N:
        # One AMX block accumulates in tile registers over all of K.
        return (1, tile_m, tile_n, k)
    chunk = next(c for c in range(_BMM_MAX_K_CHUNK, 0, -2 * BLOCK_K) if k % c == 0)
    return (1, tile_m, tile_n, chunk)


def _divisor_tile(extent: int, largest: int) -> int | None:
    """The largest of ``largest``, its halves down to 32, that divides ``extent``."""
    tile = largest
    while tile >= BLOCK_M:
        if extent % tile == 0:
            return tile
        tile //= 2
    return None


def _bmm_f32(a: Tensor, b: Tensor) -> Tensor | None:
    """:func:`_bmm_direct` on tiles dividing the problem; ``None`` if none do, and
    the caller takes the per-slice path. On partial tiles, versioned per dim in up
    to four dims, the kernel took far too long to compile, so it never gets them."""
    _, m, k = map(int, a.shape)
    n = int(b.shape[2])
    _, tile_m, tile_n, tile_k = _BMM_TILES
    tiles = (
        1,
        _divisor_tile(m, tile_m),
        _divisor_tile(n, tile_n),
        _divisor_tile(k, tile_k),
    )
    if None in tiles:
        return None
    if tiles not in _BMM_KERNELS:
        _BMM_KERNELS[tiles] = helion.kernel(
            _bmm_direct,
            backend="mlir",
            static_shapes=True,
            config=helion.Config(block_sizes=list(tiles)),
        )
    return _BMM_KERNELS[tiles](a.contiguous(), b.contiguous())


def bmm(a: Tensor, b: Tensor) -> Tensor:
    """Batched ``A @ B``.

    bf16: one kernel with the batch as a grid dim, each tile packing its K chunks
    (:func:`_bmm_batched_tiles`); shapes it can't tile take a fully parallel kernel per
    slice, written in place into the batched result. f32: one kernel with the batch as a
    grid dim, operands read in place (:func:`_bmm_direct`). Tiles that do not divide the problem fall back to the per-slice path.
    """
    batch, m, k = a.shape
    if b.dim() != 3 or b.shape[0] != batch or b.shape[1] != k:
        raise RuntimeError(
            "Expected size for first two dimensions of batch2 tensor to be: "
            f"[{batch}, {k}] but got: {list(b.shape[:2])}."
        )
    n = b.shape[2]
    if a.dtype == torch.bfloat16 and min(m, n) >= BLOCK_M and k >= 2 * BLOCK_K:
        a, b = a.contiguous(), b.contiguous()
        out = output_pool.empty((batch, m, n), dtype=a.dtype, device=a.device)
        tiles = _bmm_batched_tiles(batch, m, n, k)
        if tiles is not None:
            if tiles not in _BMM_KERNELS:
                _BMM_KERNELS[tiles] = helion.kernel(
                    _bmm_batched,
                    backend="mlir",
                    static_shapes=True,
                    config=helion.Config(block_sizes=list(tiles)),
                )
            return _BMM_KERNELS[tiles](a, b, out)
        for i in range(batch):
            bound, consts = _matmul_fused_pack_bound(
                a[i], b[i], None, identity_epilogue, False, False, out[i]
            )
            bound(a[i], b[i], None, None, None, identity_epilogue, *consts, out[i])
        return out
    if a.dtype == torch.float32:
        # One kernel, no per-slice packing or stack. Also no torch op between
        # kernels: with torch on libgomp and the kernels on libomp, torch.stack's
        # threads compete with libomp's still-spinning workers.
        out = _bmm_f32(a, b)
        if out is not None:
            return out
    return torch.stack([matmul(a[i], b[i]) for i in range(a.shape[0])])


def _matmul_prepacked_vnni_bias(
    a3: Tensor,
    b4: Tensor,
    bias2: Tensor,
    pairs_chunked: hl.constexpr,
    pairs_even: hl.constexpr,
    softcap: hl.constexpr,
) -> Tensor:
    """:func:`_matmul_prepacked_vnni` with a bias (zeros for none) and the
    row count a runtime size: every other dim fixed by hl.specialize, with
    no branch in the host code (which keeps its call native). A ``softcap``
    above 0 caps the result as ``softcap * tanh(r / softcap)``, in f32 before
    the one rounding to x's dtype (0: no cap)."""
    m, pairs, _ = a3.shape
    panels, _, panel, _ = b4.shape
    pairs = hl.specialize(pairs)
    panel = hl.specialize(panel)
    hl.specialize(b4.size(1))
    hl.specialize(a3.size(2))
    hl.specialize(b4.size(3))
    hl.specialize(bias2.size(0))
    hl.specialize(bias2.size(1))
    result = output_pool.empty((m, panels, panel), dtype=a3.dtype, device=a3.device)
    for tile_m, tile_p in hl.tile([m, panels]):
        acc = hl.zeros([tile_m, tile_p, panel], dtype=torch.float32)
        if pairs_chunked > 0:
            for tile_kp in hl.tile(pairs_chunked):
                acc = acc + _panel_dot(a3, b4, tile_m, tile_p, tile_kp)
        if pairs_even > pairs_chunked:
            for tile_rest in hl.tile(pairs_chunked, pairs_even):
                acc = acc + _panel_dot(a3, b4, tile_m, tile_p, tile_rest)
        if pairs > pairs_even:
            for tile_tail in hl.tile(pairs_even, pairs_even + 32, block_size=32):
                acc = acc + _panel_dot(a3, b4, tile_m, tile_p, tile_tail)
        acc = acc + bias2[tile_p, :]
        if softcap > 0.0:
            acc = torch.tanh(acc * (1.0 / softcap)) * softcap
        result[tile_m, tile_p, :] = acc.to(a3.dtype)
    return result


def _panels_dot(
    a3: Tensor, b4: Tensor, tile_p: object, tile_m: object, tile_kp: object
) -> Tensor:
    return torch.einsum(
        "mcv,bcnv->bmn", a3[tile_m, tile_kp, :], b4[tile_p, tile_kp, :, :]
    )


def _matmul_prepacked_vnni_panels(
    a3: Tensor,
    b4: Tensor,
    bias2: Tensor,
    pairs_chunked: hl.constexpr,
    pairs_even: hl.constexpr,
    softcap: hl.constexpr,
) -> Tensor:
    """:func:`_matmul_prepacked_vnni_bias` in tiles of several panels, which
    share the tile's K chunk of x. The grid's outer dim is the panels: a
    thread's consecutive tiles are rows of the same panels
    (:func:`shared_panel_rows`). The accumulator is ``[panels, rows,
    columns]``, since register tiles take its last two dims, and the panel
    count is fixed: a partial tile of panels loses AMX."""
    m, pairs, _ = a3.shape
    panels, _, panel, _ = b4.shape
    pairs = hl.specialize(pairs)
    panel = hl.specialize(panel)
    panels = hl.specialize(panels)
    hl.specialize(b4.size(1))
    hl.specialize(a3.size(2))
    hl.specialize(b4.size(3))
    hl.specialize(bias2.size(0))
    hl.specialize(bias2.size(1))
    result = output_pool.empty((m, panels, panel), dtype=a3.dtype, device=a3.device)
    for tile_p, tile_m in hl.tile([panels, m]):
        acc = hl.zeros([tile_p, tile_m, panel], dtype=torch.float32)
        if pairs_chunked > 0:
            for tile_kp in hl.tile(pairs_chunked):
                acc = acc + _panels_dot(a3, b4, tile_p, tile_m, tile_kp)
        if pairs_even > pairs_chunked:
            for tile_rest in hl.tile(pairs_chunked, pairs_even):
                acc = acc + _panels_dot(a3, b4, tile_p, tile_m, tile_rest)
        if pairs > pairs_even:
            for tile_tail in hl.tile(pairs_even, pairs_even + 32, block_size=32):
                acc = acc + _panels_dot(a3, b4, tile_p, tile_m, tile_tail)
        acc = acc + bias2[tile_p, :].unsqueeze(1)
        if softcap > 0.0:
            acc = torch.tanh(acc * (1.0 / softcap)) * softcap
        result[tile_m, tile_p, :] = acc.permute(1, 0, 2).to(a3.dtype)
    return result


# Its kernels per tile config (one compile serves every row count).
@functools.cache
def _matmul_prepacked_vnni_rows(tiles: tuple[int, ...]) -> helion.Kernel:
    return helion.kernel(
        _matmul_prepacked_vnni_bias if tiles[1] == 1 else _matmul_prepacked_vnni_panels,
        backend="mlir",
        static_shapes=False,
        config=helion.Config(block_sizes=list(tiles)),
        ignore_warnings=_OUT_CHECK_WARNINGS,
    )


def shared_panel_rows(m: int, k: int, panel: int) -> tuple[int, int] | None:
    """Rows and K pairs of the tiles of two ``panel``-column panels whose rows
    two threads share, for ``m`` rows and ``k`` (even) columns of x, or
    ``None`` where no height gives the two an even number of tiles: with an
    odd one, threads also run tiles of the next two panels and stream those.

    While two panels of all of K stay within 3/4 of L2 K runs whole in tiles of
    64 or 96 rows, else in chunks of 512 pairs in tiles of 256 or 352 rows; two
    heights each, as every one is a compile. The larger ones fit the rows just
    above a power of 2 (a prompt's 2048 rows and those of a few decode tokens).
    With K in chunks a thread's tile more streams the two panels once more,
    so there the busier thread may compute at most a register tile of rows
    more than a thread with all rows of one panel (whose partial last tile
    computes its rows rounded to a register tile); with K whole a tile more
    only reads its rows of x."""
    whole = _k_whole(k, panel)
    heights = _SHARED_HEIGHTS if whole else (256, 352)
    even = [
        rows
        for rows in heights
        if -(-m // rows) % 2 == 0
        and (whole or -(-m // rows) * rows <= _round_up(m, BLOCK_M) + BLOCK_M)
    ]
    if not even:
        return None
    return min(even, key=lambda rows: (-(-m // rows) * rows, rows)), shared_k_pairs(
        k, panel
    )


def shared_k_pairs(k: int, panel: int) -> int:
    """K pairs per chunk of tiles of two panels (:func:`shared_panel_rows`)."""
    return k // 2 if _k_whole(k, panel) else 512


def _k_whole(k: int, panel: int) -> bool:
    """Whether tiles of two ``panel``-column panels run all ``k`` columns at once:
    while the two panels stay within 3/4 of L2, where they stay for the thread's
    row tiles."""
    return 2 * panel * k * 2 <= 3 * _L2_BYTES // 4


def paired_panel_rows(
    m: int, n: int, k: int, panel: int, threads: int | None = None
) -> int | None:
    """Rows of tiles of two ``panel``-column panels of a product to ``n``
    columns over ``k`` (even) columns of ``m`` rows of x, where every one of
    ``threads`` (default: OpenMP's) has two or more panels of all rows;
    ``None`` elsewhere.

    A thread with all rows per tile reads all of x once per panel. Tiles of
    two panels read it once per two, and with K whole (:func:`_k_whole`) the
    two panels stay in L2 for the thread's next tile of rows: x is read half
    as often for the same weight bytes. The rows split into the fewest tiles
    that give every thread as many tiles, within the accumulator. ``None``
    for an odd panel count, fewer than two panels per thread, a K that
    doesn't run whole or tiles of fewer than ``_MIN_SHARED_ROWS`` rows (few
    rows stream the weight)."""
    threads = omp_threads() if threads is None else threads
    panels = -(-n // panel)
    if panels % 2 or panels < 2 * threads or not _k_whole(k, panel):
        return None
    splits = threads // math.gcd(panels // 2, threads)
    tile_m = _round_up(-(-m // splits), BLOCK_M)
    while 2 * tile_m * panel * 4 > _ACC_BYTES:
        splits *= 2
        tile_m = _round_up(-(-m // splits), BLOCK_M)
    return tile_m if tile_m >= _MIN_SHARED_ROWS else None


def shared_rows_from(n: int, k: int, panel: int, threads: int) -> int:
    """Rows of x from which two threads share the rows of two ``panel``-column
    panels of a product to ``n`` columns over ``k`` (even) columns of x, or
    ``sys.maxsize`` for never: the rule of :class:`~.linear.PrepackedLinear`
    and of the fused kernels' products.

    Only where each thread has about one panel: from ``threads`` panels to
    fewer than twice as many, in pairs. A thread then either keeps its panel
    and reads all rows of x, or shares two panels' rows with another thread
    and reads half of them. Sharing pays where the two panels stay in L2 next
    to a tile of rows and its sums, so x is read half for nothing more, and
    where one panel doesn't stay either, as the weight then streams in both.
    In between, a thread that shares streams its two panels once per tile of
    ``h`` rows, ``2 * panel`` columns' worth of weight per row of x it no longer
    reads: that pays only for tiles taller than ``2 * panel``. E.g. 96-column
    panels of K 4096 in 2 MiB don't share, 32-column panels of K 10240 do."""
    panels = -(-n // panel)
    if not (threads <= panels < 2 * threads and panels % 2 == 0):
        return sys.maxsize
    if (
        _panels_stay(2, k, panel)
        or not _panels_stay(1, k, panel)
        or max(_SHARED_HEIGHTS) > 2 * panel
    ):
        return _SHARED_ROWS_PER_COLUMN * panel
    return sys.maxsize


def _panels_stay(count: int, k: int, panel: int) -> bool:
    """Whether ``count`` bf16 panels of ``panel`` columns and all ``k`` rows stay
    in one core's L2 while a thread runs tiles of rows over them. Two panels
    share it with a tile of the tallest shared height of x (bf16, K whole) and
    its f32 sums; one panel, with all rows per thread, takes half of it, the
    other half being the rows of x that stream past."""
    weight = count * panel * k * 2
    if count == 1:
        return weight <= _L2_BYTES // 2
    rows = max(_SHARED_HEIGHTS)
    return weight + rows * k * 2 + rows * count * panel * 4 <= _L2_BYTES


# The heights of tiles of two panels with K whole (:func:`shared_panel_rows`).
_SHARED_HEIGHTS = (64, 96)
# One core's L2, which :func:`shared_rows_from` and :func:`shared_panel_rows`
# fit panels and tiles of rows into.
_L2_BYTES = l2_bytes()
# Rows per panel column from which threads share two panels' rows
# (:func:`shared_rows_from`). With all rows per thread, every row of x has all
# threads as readers, which slows whoever writes that memory next, and x is most
# of what a thread reads. Two threads that share two panels read half of the
# rows: from here on, 8 bytes or more of x less per byte of the weight more. The
# 16 is measured, not derived: 64-column panels of K 4096 gain from 1024 rows,
# on 64 threads of one socket.
_SHARED_ROWS_PER_COLUMN = 16


# K pairs per chunk of :func:`prepacked_rows_kernel` for tiles of one register tile
# to _MIN_SHARED_ROWS rows.
_FEW_ROWS_K_PAIRS = 128


def _rows_k_chunk(pairs_even: int, panel: int, tile_m: int) -> int:
    """K pairs per chunk of :func:`prepacked_rows_kernel`: for tiles of few rows
    the fewest even chunks of at most ``_FEW_ROWS_K_PAIRS``, else
    :func:`_prepacked_k_chunk`. Few rows stream the weight, and a chunk is how
    far the stream runs in one 32-column strip of the panel before it returns
    for the next."""
    if not BLOCK_M <= tile_m <= _MIN_SHARED_ROWS:
        return _prepacked_k_chunk(pairs_even, panel, tile_m)
    chunks = max(1, -(-pairs_even // _FEW_ROWS_K_PAIRS))
    return max(_round_up(-(-pairs_even // chunks), BLOCK_K), BLOCK_K)


def prepacked_rows_kernel(
    panel: int, k: int, tile_m: int, shared: int | None = None, softcap: float = 0.0
) -> tuple[helion.Kernel, tuple[hl.constexpr, ...]]:
    """The kernel and constexpr arguments of ``x @ B + bias`` for bf16 ``x``
    ``[M, k]`` (k even, viewed ``[M, k/2, 2]``) of any row count M and B
    packed by :func:`pack_b_vnni_t` in ``panel``-column panels: one
    :func:`_matmul_prepacked_vnni` compile with M a runtime size and tiles of
    ``tile_m`` rows (the last one partial: the backend pads AMX rests of
    rows), called as ``kernel(x3, b4, bias2, *consts)`` with ``bias2``
    ``[N_pad/P, P]`` (zeros for none). K is chunked by
    :func:`_rows_k_chunk`; with ``shared`` (K pairs per chunk) tiles are two
    panels wide (:func:`shared_panel_rows`). A ``softcap`` above 0 caps the
    result, ``softcap * tanh(r / softcap)`` (vLLM's final logit softcap)."""
    if k % 2:
        raise ValueError(f"the rows kernel needs an even K, got {k}")
    pairs_even = k // 2 // BLOCK_K * BLOCK_K
    chunk = min(shared or _rows_k_chunk(pairs_even, panel, tile_m), pairs_even)
    chunk = max(chunk, BLOCK_K)
    pairs_chunked = pairs_even // chunk * chunk
    rest = max(pairs_even - pairs_chunked, BLOCK_K)
    tiles = (2, tile_m, chunk, rest) if shared else (tile_m, 1, chunk, rest)
    return (
        _matmul_prepacked_vnni_rows(tiles),
        (
            hl.constexpr(pairs_chunked),
            hl.constexpr(pairs_even),
            hl.constexpr(float(softcap)),
        ),
    )
