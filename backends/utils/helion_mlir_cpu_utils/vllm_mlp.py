"""A gated MLP as one kernel: ``down(act(gate(x)) * up(x))`` in bf16, the form
of vLLM's ``LlamaMLP`` (gate and up merged in one weight, then ``SiluAndMul``,
then the down projection).

:func:`_gated_mlp` has two phases in one native call:

1. per tile of intermediate columns and rows, the gate and up products
   into two f32 accumulators, the activation in their epilogue, rounded once
   to bf16 into ``hs``: the gate and up outputs (twice the intermediate size)
   are never written to memory;
2. per tile of output columns and rows, the down product of ``hs``.

Gate, up and down are packed once each, in panels (AMX's VNNI layout) of one
width for every row count: few rows stream them panel by panel, many rows
take tiles of several panels. ``hs`` is a buffer of the module that every
layer's call reuses, so a step touches one activation's memory, not one per
layer.
"""

from __future__ import annotations

import functools
import threading
from typing import TYPE_CHECKING
from typing import Callable
from typing import NamedTuple

import helion
import helion.language as hl
from helion_mlir_backend import output_pool
import torch

from .kernels import omp_threads
from .linear import _HELD_INPUTS
from .linear import row_bucket
from .linear import tile_rows
from .matmul import _FEW_ROWS_K_PAIRS
from .matmul import _MIN_SHARED_ROWS
from .matmul import _OUT_CHECK_WARNINGS
from .matmul import _VNNI_PANEL
from .matmul import BLOCK_K
from .matmul import BLOCK_M
from .matmul import BLOCK_N
from .matmul import _panels_dot
from .matmul import _round_up
from .matmul import pack_b_vnni_t
from .matmul import shared_panel_rows
from .matmul import stage_rows_kernel
from .vllm_attn_block import _Buffer
from .vllm_ops import ACTIVATIONS
from .vllm_paged_attention import ON_CLEAR
from .vllm_paged_attention import clears
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import REFUSED
from .vllm_prepared import Entry
from .vllm_prepared import Form
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import require

if TYPE_CHECKING:
    from torch import Tensor


def _gated_mlp(
    x3: Tensor,
    hs: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    activation: Callable[[Tensor], Tensor],
) -> Tensor:
    """``x3`` ``[M, K/2, 2]``; ``hs`` ``[M, I/P, P/2, 2]``; ``gate`` and ``up``
    ``[I/P, K/2, P, 2]``; ``down`` ``[N/Q, I/2, Q, 2]``; the result ``[M, N/Q,
    Q]``. M is a runtime size, every other dim is fixed by hl.specialize.
    ``hs`` is written as panels of columns and read as K pairs: ``pairs`` is
    its view. The accumulators are ``[panels, rows, columns]``: register tiles
    take the last two dims, so a tile of several panels stays on AMX."""
    m, k_pairs, _ = x3.shape
    k_pairs = hl.specialize(k_pairs)
    hl.specialize(x3.size(2))
    hl.specialize(hs.size(1))
    hl.specialize(hs.size(2))
    hl.specialize(hs.size(3))
    panels = hl.specialize(gate.size(0))
    hl.specialize(gate.size(1))
    panel = hl.specialize(gate.size(2))
    hl.specialize(gate.size(3))
    hl.specialize(up.size(0))
    hl.specialize(up.size(1))
    hl.specialize(up.size(2))
    hl.specialize(up.size(3))
    out_panels = hl.specialize(down.size(0))
    i_pairs = hl.specialize(down.size(1))
    out_panel = hl.specialize(down.size(2))
    hl.specialize(down.size(3))
    pairs = hs.view(hs.size(0), hs.size(1) * hs.size(2), hs.size(3))
    out = output_pool.empty(
        (m, out_panels, out_panel), dtype=x3.dtype, device=x3.device
    )
    for tp, tm in hl.tile([panels, m]):
        g = hl.zeros([tp, tm, panel], dtype=torch.float32)
        u = hl.zeros([tp, tm, panel], dtype=torch.float32)
        for tk in hl.tile(k_pairs):
            g = g + _panels_dot(x3, gate, tp, tm, tk)
            u = u + _panels_dot(x3, up, tp, tm, tk)
        h = (activation(g) * u).to(hs.dtype)
        hs[tm, tp, :, :] = h.permute(1, 0, 2).reshape(tm, tp, panel // 2, 2)
    hl.barrier()
    for tq, tm in hl.tile([out_panels, m]):
        acc = hl.zeros([tq, tm, out_panel], dtype=torch.float32)
        for tk in hl.tile(i_pairs):
            acc = acc + _panels_dot(pairs, down, tq, tm, tk)
        out[tm, tq, :] = acc.permute(1, 0, 2).to(out.dtype)
    return out


class MLPTiles(NamedTuple):
    """The tiles of one row count: gate/up panels (of ``BLOCK_N`` columns),
    rows and K pairs per chunk, then the same of the down phase (panels of
    :func:`_out_panel` columns)."""

    panels: int
    tile_m: int
    k_chunk: int
    out_panels: int
    out_tile_m: int
    i_chunk: int


@functools.cache
def _kernel(tiles: MLPTiles) -> helion.Kernel:
    return helion.kernel(
        _gated_mlp,
        backend="mlir",
        static_shapes=False,
        config=helion.Config(block_sizes=list(tiles)),
        ignore_warnings=_OUT_CHECK_WARNINGS,
    )


def _chunk(pairs: int, most: int) -> int:
    """The largest divisor of ``pairs`` up to ``most`` that is a multiple of an
    AMX step (``BLOCK_K`` / 2 pairs); a ragged chunk would be masked."""
    step = BLOCK_K // 2
    return next(
        c for c in range(min(most, pairs) // step * step, 0, -step) if pairs % c == 0
    )


# Rows and K pairs of a gate/up tile of many rows. A tile reads each chunk of x
# once per panel and each panel's once per tile row block: a panel's (32 KiB) stays
# in L1 and the chunk of x in L2. The height is limited by L2's sets, not its
# size: x's rows are K bf16 values apart (8 KiB for K = 4096), so those of a tall
# tile fall into the same few sets and overfill them. Of 128, 192 and 256 rows,
# 192 was the fastest at every row count measured, also where it leaves a partial
# last tile.
_UP_ROWS = 192
_UP_K_PAIRS = 256


def tiled_rows(rows: int) -> int:
    """The row count that a call of ``rows`` rows takes its tiles from: up to
    two AMX tile registers of rows as :func:`~.linear.row_bucket`, below
    ``_MIN_SHARED_ROWS`` whole register tiles."""
    if rows <= BLOCK_M:
        return row_bucket(rows)
    return _round_up(rows, BLOCK_M) if rows < _MIN_SHARED_ROWS else rows


def run_rows(rows: int) -> int:
    """The rows a call of ``rows`` rows computes. Between one register tile and
    ``_MIN_SHARED_ROWS`` whole tiles: x is copied once into a buffer of them,
    the rest zeros, where a partial tile would pad its rows of x and of the
    activation for each panel. Fewer rows have a tile of exactly their rows;
    of more, the copy and the padded rows cost more than they save."""
    return tiled_rows(rows) if BLOCK_M < rows < _MIN_SHARED_ROWS else rows


def _up_panels(inter: int, threads: int) -> int:
    """Gate/up panels per tile: of the multiples of ``BLOCK_N`` columns up to 256
    that divide the intermediate size, the widest that finishes within an
    eighth of the soonest (e.g. 14336 columns: 224 on 64 threads, one tile
    of columns each, and on 32, two each)."""
    columns = [c for c in range(BLOCK_N, 256 + 1, BLOCK_N) if inter % c == 0]
    finish = {c: -(-(inter // c) // threads) * c for c in columns}
    soonest = min(finish.values())
    return max(c for c in columns if 8 * finish[c] <= 9 * soonest) // BLOCK_N


def _out_panel(n: int) -> int:
    """Columns of down's panels."""
    return _VNNI_PANEL if n % _VNNI_PANEL == 0 else BLOCK_N


# Row tiles of a product of fewer panels than threads: whole register tiles.
_SPLIT_ROWS = (32, 64, 128, 256)


def split_rows(rows: int, panels: int, threads: int) -> int:
    """Rows per tile where ``panels`` panels are too few to give ``threads``
    threads a panel each: the tallest of ``_SPLIT_ROWS`` whose busiest thread
    finishes within an eighth of the soonest. Fixed heights: each is a compile."""

    def finish(height: int) -> int:
        return -(-panels * -(-rows // height) // threads) * height

    soonest = min(map(finish, _SPLIT_ROWS))
    return max(h for h in _SPLIT_ROWS if 8 * finish(h) <= 9 * soonest)


def _down_tiles(rows: int, inter: int, n: int, threads: int) -> tuple[int, int, int]:
    """Panels, rows and K pairs of the down phase's tiles for many rows: two
    panels that two threads share (:func:`~.matmul.shared_panel_rows`) where
    that gives every thread as much, else one: its rows split evenly over the
    threads it has, or by :func:`split_rows` where the threads are no multiple
    of the panels."""
    panel = _out_panel(n)
    panels = n // panel
    if panels < threads and threads % panels:
        return 1, split_rows(rows, panels, threads), 512
    if threads <= panels < 2 * threads and panels % 2 == 0:
        shared = shared_panel_rows(rows, inter, panel)
        if shared is not None:
            return 2, *shared
    parts = max(1, threads // panels)
    return 1, _round_up(-(-tile_rows(rows) // parts), BLOCK_M), 512


def mlp_tiles(rows: int, k: int, inter: int, n: int) -> MLPTiles:
    """The tiles of calls whose :func:`tiled_rows` are ``rows``.

    Few rows stream the weights: one tile of all rows per panel, each panel
    one contiguous pass up to a register tile of rows, then in short K chunks.
    Many rows: wide gate/up tiles that the threads share evenly
    (:func:`_up_panels`), all row tiles of a tile's columns on one thread
    where the tiles do not outnumber the threads unevenly (the grid's outer
    dim is the panels), so a weight panel has one reader whatever the rows."""
    threads = omp_threads()
    panels = out_panels = 1
    tile_m = out_tile_m = rows
    if rows <= BLOCK_M:
        k_most, i_most = 256, 1024
    elif rows < _MIN_SHARED_ROWS:
        k_most = i_most = _FEW_ROWS_K_PAIRS
        down_panels = n // _out_panel(n)
        if down_panels < threads and threads % down_panels:
            out_tile_m = split_rows(rows, down_panels, threads)
    else:
        panels, k_most = _up_panels(inter, threads), _UP_K_PAIRS
        tile_m = _UP_ROWS
        out_panels, out_tile_m, i_most = _down_tiles(rows, inter, n, threads)
    # Two chunks of K at least: without a K loop the contraction loses AMX.
    return MLPTiles(
        panels,
        tile_m,
        _chunk(k // 2, min(k_most, k // 4)),
        out_panels,
        out_tile_m,
        _chunk(inter // 2, min(i_most, inter // 4)),
    )


_LOCK = threading.Lock()
_HS = _Buffer()  # the activation between the phases
_STAGE = _Buffer()  # x in whole tiles


def _free_buffers() -> None:
    """Frees the buffers; the next call allocates them again."""
    with _LOCK:
        for buffer in (_HS, _STAGE):
            buffer.clear()


ON_CLEAR.append(_free_buffers)

# By tiles, sizes and activation.
_PREPARED = Prepared()


# Bytes of x up to which the calling thread stages it; above, a parallel kernel.
_THREAD_STAGE_BYTES = 256 << 10


def _staged(x: Tensor, rows: int) -> Tensor:
    """``x`` and rows of zeros up to ``rows`` (under ``_LOCK``)."""
    m, k = x.shape
    stage = _STAGE.get(rows, k)
    if 2 * m * k <= _THREAD_STAGE_BYTES:
        stage[:m].copy_(x)
    else:
        prime = (
            torch.zeros(PRIME_ROWS, k, dtype=x.dtype),
            torch.zeros(PRIME_ROWS, k, dtype=x.dtype),
        )
        _PREPARED.prepare(("stage", k), stage_rows_kernel, prime).run(x, stage[:m])
    stage[m:].zero_()
    return stage


class GatedMLPWeights:
    """``gate_up`` ``[2 * I, K]`` (gate's rows first) and ``down`` ``[N, I]``
    kept only packed, once each: what a kernel with
    these phases takes, whatever calls it. :meth:`supports` tells the sizes."""

    @staticmethod
    def supports(gate_up: Tensor, down: Tensor) -> bool:
        """Two bf16 matrices ``[2 * I, K]`` and ``[N, I]``, I and N multiples
        of 32, I and K of at least 64 in multiples of 32 (two K chunks of whole
        AMX steps)."""
        if gate_up.dim() != 2 or down.dim() != 2:
            return False
        rows, k = gate_up.shape
        n, inter = down.shape
        return (
            gate_up.dtype == down.dtype == torch.bfloat16
            and rows == 2 * inter
            and min(k, inter) >= 2 * BLOCK_K
            and n > 0
            and not (k % BLOCK_K or inter % BLOCK_N or n % BLOCK_N)
        )

    def __init__(self, gate_up: Tensor, down: Tensor) -> None:
        require(
            self.supports(gate_up, down),
            "GatedMLPWeights",
            "takes bf16 gate_up [2 * I, K] and down [N, I] of multiples of 32, got "
            f"{tuple(gate_up.shape)} and {tuple(down.shape)}",
        )
        self.inter, self.k = gate_up.shape[0] // 2, int(gate_up.shape[1])
        self.n = int(down.shape[0])
        with torch.inference_mode(False):
            self.gate, self.up = pack_b_vnni_t(gate_up.detach(), BLOCK_N).chunk(2)
            self.down = pack_b_vnni_t(down.detach(), _out_panel(self.n))


class PrepackedGatedMLP:
    """The gated MLP of :class:`GatedMLPWeights`, called as ``h(x)`` for
    ``down(act(gate(x)) * up(x))`` of bf16 ``x`` ``[M, K]``, any M. The
    activation works on the unrounded f32 products."""

    supports = staticmethod(GatedMLPWeights.supports)

    def __init__(
        self,
        gate_up: Tensor,
        down: Tensor,
        activation: str = "silu_and_mul",
        tiles: Callable[[int, int, int, int], MLPTiles] = mlp_tiles,
    ) -> None:
        self.weights = GatedMLPWeights(gate_up, down)
        self.k, self.inter, self.n = (
            self.weights.k,
            self.weights.inter,
            self.weights.n,
        )
        self._activation = ACTIVATIONS[activation]
        self._choose = tiles
        # By tiled_rows(): the prepared call and the weights it takes.
        self._entries: dict[int, tuple[Entry, tuple[Tensor, ...]]] = {}
        self._lock = threading.Lock()

    def _entry(self, rows: int) -> tuple[Entry, tuple[Tensor, ...]]:
        with self._lock, torch.inference_mode(False):
            tiles = self._choose(rows, self.k, self.inter, self.n)
            weights = (self.weights.gate, self.weights.up, self.weights.down)
            columns = (self.inter // BLOCK_N, BLOCK_N // 2, 2)
            prime = (
                torch.zeros(PRIME_ROWS, self.k // 2, 2, dtype=torch.bfloat16),
                torch.zeros(PRIME_ROWS, *columns, dtype=torch.bfloat16),
                *weights,
            )
            # The weights vary: every MLP of these sizes shares the entry.
            entry = _PREPARED.prepare(
                (tiles, self.k, self.inter, self.n, self._activation),
                _kernel(tiles),
                prime,
                (self._activation,),
                views=[(-1, self.k), (-1, self.inter), None, None, None],
                result_shape=(-1, self.n),
                consts=columns,
            )
            made = self._entries[rows] = (entry, weights)
        return made

    def form(self, rows: int) -> Form | None:
        """The :class:`~.vllm_prepared.Form` of calls of ``rows`` rows: args
        ``("x", activation, *weights)``, a new result. None where x is staged
        (:func:`run_rows`), or before a call of these rows compiled it."""
        if run_rows(rows) != rows:
            return None
        made = self._entries.get(tiled_rows(rows))
        if made is None or not made[0].native:
            return None
        entry, weights = made
        with _LOCK:
            hs = _HS.get(rows, self.inter)
        return Form(
            ("mlp", rows, id(entry), clears()),
            entry.call,
            ("x", hs, *weights),
            (),
            lambda x, *_: self(x),
        )

    def __call__(self, x: Tensor) -> Tensor:
        if x.dim() != 2 or x.shape[1] != self.k or x.dtype != torch.bfloat16:
            require(
                False,
                "PrepackedGatedMLP",
                f"x must be [M, {self.k}] of torch.bfloat16, got {tuple(x.shape)} of {x.dtype}",
            )
        m = int(x.shape[0])
        if m == 0:
            return torch.empty(0, self.n, dtype=x.dtype)
        top = tiled_rows(m)
        entry, weights = self._entries.get(top) or self._entry(top)
        x = as_dense(x)
        if 2 * m * self.k >= _HELD_INPUTS.min_bytes:
            _HELD_INPUTS.hold(x)
        rows = run_rows(m)
        with _LOCK:
            if rows != m:
                x = _staged(x, rows)
            hs = _HS.get(rows, self.inter)
            out = entry.call(x, hs, *weights)
            if out is REFUSED:
                out = entry.kernel(
                    x.view(rows, self.k // 2, 2),
                    hs.view(rows, *entry.consts),
                    *weights,
                    *entry.bound,
                ).view(rows, self.n)
        return out if rows == m else out[:m]
