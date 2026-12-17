"""Fused MoE experts in bf16 (vLLM's ``cpu_fused_moe``) and the MoE router.

The experts run as four kernels (six above E entries), each a prepared
native call (:mod:`.vllm_prepared`) over buffers of the token count:

1. :func:`_moe_sort`, a counting sort of the flat top-k ids, one expert per
   grid iteration and no atomics: ``lst[e, :cnt[e]]`` holds the expert's
   entries (``t * k + j``) in order, ``rank[e, f]`` the place of entry ``f``
   in its expert's list, ``ntile[e]`` the expert's row tiles (few entries:
   :func:`_moe_sort_one`, all experts in one iteration);
2. the up GEMM: an expert's row tiles of ``x``, gathered through ``lst``,
   times the gate and up weights (AMX, VNNI panels packed at load), the
   activation, rounded to bf16 into ``hs``, an expert's row tiles from
   its offset ``off[e]`` on (``hs`` and ``ys`` are views of storage that
   every handle and token count shares);
3. the down GEMM, the same with the down weight, f32 into ``ys``;
4. :func:`_moe_combine`, per token: the top-k weighted sum of its rows of
   ``ys``, read at ``off[e] * TM + rank[e, t * k + j]``, ``e = tid[t, j]``.

With the task grids the experts' tiles are packed in expert order (the
task table's kernel sums the tile counts into the offsets), so the buffers
hold about T * k rows and a call touches only rows it writes; the other
grids, for at most one entry per expert, give each expert ``cap`` rows (the
token count rounded up to whole row tiles: an expert has at most one entry
per token).

The GEMMs' grids depend on the entries (T * k) per expert:

- very few (at most one per ``_SLOT_SHARE`` experts): a cell per (panel,
  entry), :func:`_moe_up_slots`;
- at most one per expert: a cell per (panel, expert group),
  :func:`_moe_up_grouped`;
- more: vLLM's tasks (an expert and a group of panels), only those with
  work, heaviest first, in a table that :func:`_moe_task_table` (a
  one-thread kernel after the sort) fills, :func:`_moe_up_busy`; each
  thread starts on its own share of them, and threads that run out take
  tasks from the others, so that a router's uneven loads don't leave
  threads idle.

Grouping tokens per expert needs no atomics: each expert's iteration of the
sort scans all T * k ids, a small part of a call even at 512 experts and
2048 tokens.

The grids run in parallel without atomics because no two iterations write
the same element: the sort's and the weighted sum's buffers and the expert
groups' outputs have a dim indexed by each grid index (the expert, the
token, the panel and group); the task table holds each (expert, task) at
most once, and a task writes only its expert's rows of its own panels; in
the entry grids only the expert's first entry (``rank`` 0, one per expert)
writes its rows of the cell's panel, the other entries' cells do nothing. The
down GEMM reads ``hs`` in a call of its own, after the up GEMM's call has
written it. The loops over an expert's row tiles have the bounds the sort
wrote: experts without tokens do nothing and only the last tile of an
expert has rows beyond its count, whose results nobody reads.
"""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import TYPE_CHECKING
from typing import Callable

import helion
import helion.language as hl
import torch

from .kernels import omp_threads
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import check_index_range
from .vllm_prepared import constant
from .vllm_prepared import require

if TYPE_CHECKING:
    from torch import Tensor

ACTIVATIONS = ("silu", "swigluoai", "gelu", "gelu_tanh")


def _moe_sort(
    tid: Tensor,
    lst: Tensor,
    rank: Tensor,
    cnt: Tensor,
    ntile: Tensor,
    tm: hl.constexpr,
    nt: hl.constexpr,
) -> None:
    n = tid.size(0)
    for e in hl.grid(cnt.size(0)):
        c = hl.zeros([], dtype=torch.int32)
        for f in hl.grid(n):
            if tid[f] == e:
                lst[e, c] = f
                rank[e, f] = c
                c = c + 1
        cnt[e] = c
        ntile[e] = torch.clamp((c + (tm - 1)) // tm, max=nt)


def _moe_sort_one(
    tid: Tensor,
    lst: Tensor,
    rank: Tensor,
    cnt: Tensor,
    ntile: Tensor,
    tm: hl.constexpr,
    nt: hl.constexpr,
) -> None:
    """:func:`_moe_sort` in one iteration of one thread, for few entries: a
    parallel region costs more than their work."""
    n = tid.size(0)
    for _ in hl.grid(1):
        for e in hl.grid(cnt.size(0)):
            c = hl.zeros([], dtype=torch.int32)
            for f in hl.grid(n):
                if tid[f] == e:
                    lst[e, c] = f
                    rank[e, f] = c
                    c = c + 1
            cnt[e] = c
            ntile[e] = torch.clamp((c + (tm - 1)) // tm, max=nt)


# Experts times entries (E * T * k) up to which one thread sorts, and
# tokens times H up to which the weighted sum takes whole rows.
_SMALL_SORT = 1 << 12
_SMALL_PREP = 1 << 15
# The (panel, entry) grids (_moe_up_slots) where _slot_grid takes them.
_SLOT_GRID = True
# Entries per expert, as a fraction 1/_SLOT_SHARE, up to which the (panel,
# entry) grids are taken.
_SLOT_SHARE = 8


def _slot_grid(entries: int, experts: int) -> bool:
    """Whether a call of ``entries`` (T * k) over ``experts`` takes the
    (panel, entry) grids: a cell per entry and panel has work only for the
    entry that comes first to its expert, so the grids pay off while
    entries rarely share an expert. With at most one entry per
    ``_SLOT_SHARE`` experts, uniform routing repeats an expert for about one
    entry in ``2 * _SLOT_SHARE``; beyond that, skewed routing leaves too
    many cells idle and the expert groups' grids are better."""
    return entries * _SLOT_SHARE <= experts


def _act(g: Tensor, u: Tensor, act: str) -> Tensor:
    """vLLM's activations of gate ``g`` and up ``u`` in f32 (swigluoai's
    interleaved columns are split at load)."""
    if act == "silu":
        return g * torch.sigmoid(g) * u
    if act == "gelu":
        return 0.5 * g * (1.0 + torch.erf(g * 0.7071067811865476)) * u
    if act == "gelu_tanh":
        inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
        return 0.5 * g * (1.0 + torch.tanh(inner)) * u
    g = torch.clamp(g, max=7.0)
    u = torch.clamp(u, min=-7.0, max=7.0)
    return (u + 1.0) * (g * torch.sigmoid(g * 1.702))


def _moe_up_grouped(
    x3: Tensor,
    lst3: Tensor,
    wg: Tensor,
    wu: Tensor,
    bg: Tensor | None,
    bu: Tensor | None,
    ntile: Tensor,
    hs6: Tensor,
    k: hl.constexpr,
    act: hl.constexpr,
) -> None:
    """Per gate/up panel and expert group ``g`` (of G), for the experts ``j *
    G + g`` in sequence: the expert's row tiles of ``x``, gathered through
    its list, times its gate and up panels, the activation, rounded to bf16
    into ``hs6``. For fewer entries than experts, where most experts have
    none and a grid of one cell per (expert, panel) would leave threads idle
    in blocks of cells without work.

    ``x3`` ``[T, H/2, 2]``; ``lst3`` ``[E, NT', TM]`` (the sort's lists,
    NT' >= NT; rows past an expert's count hold earlier entries, valid rows
    whose results nobody reads); ``wg``/``wu`` ``[E, I/P, H/2, P, 2]``;
    ``bg``/``bu`` f32 ``[E, I/P, P]``; ``hs6`` is ``hs`` ``[E, NT, TM, I/P,
    P]`` viewed as ``[E/G, G, NT, TM, I/P, P]``, so the group indexes it.
    The rows are read from ``x`` in place: no gather kernel before this one
    writes rows that other cores then read."""
    n_exp, _, tm = lst3.shape
    _, pairs, _ = x3.shape
    _, panels, _, panel, _ = wg.shape
    n_j, n_g = hs6.size(0), hs6.size(1)
    for tp, tg in hl.tile([panels, n_g], block_size=[1, 1]):
        g = tg.begin
        for j in hl.grid(n_j):
            e = j * n_g + g
            for i in hl.grid(ntile[e]):
                rows = lst3[e, i, :] // k
                ag = hl.zeros([tm, tp, panel], dtype=torch.float32)
                au = hl.zeros([tm, tp, panel], dtype=torch.float32)
                for tk in hl.tile(pairs):
                    a = x3[rows, tk, :]
                    ag = ag + torch.einsum("mcv,bcnv->mbn", a, wg[e, tp, tk, :, :])
                    au = au + torch.einsum("mcv,bcnv->mbn", a, wu[e, tp, tk, :, :])
                # The bias's broadcast dim is spelled out: with tm equal to the
                # panel, Helion's Triton code otherwise adds it along the rows.
                if bg is not None:
                    ag = ag + bg[e, tp, :][None, :, :]
                if bu is not None:
                    au = au + bu[e, tp, :][None, :, :]
                hs6[j, g, i, :, tp, :] = _act(ag, au, act).to(hs6.dtype)


def _moe_down_grouped(
    hs5: Tensor, w2: Tensor, b2: Tensor | None, ntile: Tensor, ys6: Tensor
) -> None:
    """The down GEMM on the grid of :func:`_moe_up_grouped`: ``hs5`` ``[E,
    NT, TM, I/2, 2]``; ``w2`` ``[E, H/P, I/2, P, 2]``; ``b2`` f32 ``[E, H/P,
    P]``; ``ys6`` is ``ys`` (f32 ``[E, NT, TM, H/P, P]``) viewed as ``[E/G,
    G, NT, TM, H/P, P]``."""
    n_exp, _, tm, pairs, _ = hs5.shape
    _, panels, _, panel, _ = w2.shape
    n_j, n_g = ys6.size(0), ys6.size(1)
    for tp, tg in hl.tile([panels, n_g], block_size=[1, 1]):
        g = tg.begin
        for j in hl.grid(n_j):
            e = j * n_g + g
            for i in hl.grid(ntile[e]):
                acc = hl.zeros([tm, tp, panel], dtype=torch.float32)
                for tk in hl.tile(pairs):
                    acc = acc + torch.einsum(
                        "mcv,bcnv->mbn", hs5[e, i, :, tk, :], w2[e, tp, tk, :, :]
                    )
                if b2 is not None:
                    acc = acc + b2[e, tp, :][None, :, :]
                ys6[j, g, i, :, tp, :] = acc


def _moe_up_slots(
    x3: Tensor,
    tid: Tensor,
    lst3: Tensor,
    wg: Tensor,
    wu: Tensor,
    bg: Tensor | None,
    bu: Tensor | None,
    rank: Tensor,
    ntile: Tensor,
    hs: Tensor,
    k: hl.constexpr,
    act: hl.constexpr,
) -> None:
    """:func:`_moe_up_grouped` with a grid over (panel, entry) for few
    entries: entry ``f`` (of the flat ids ``tid`` ``[T * k]``) does its
    expert's rows if it is the expert's first entry (``rank`` 0), else
    nothing. Every cell of one token's k entries has work, and the cells
    without work are spread over the grid as the routing spreads them, where
    the expert groups' cells carry as uneven work as the routing."""
    _, _, tm = lst3.shape
    _, pairs, _ = x3.shape
    _, panels, _, panel, _ = wg.shape
    n_ent = tid.size(0)
    for tp, tf in hl.tile([panels, n_ent], block_size=[1, 1]):
        f = tf.begin
        for e in hl.grid(tid[f], tid[f] + 1):
            for i in hl.grid(torch.where(rank[e, f] == 0, ntile[e], 0)):
                rows = lst3[e, i, :] // k
                ag = hl.zeros([tm, tp, panel], dtype=torch.float32)
                au = hl.zeros([tm, tp, panel], dtype=torch.float32)
                for tk in hl.tile(pairs):
                    a = x3[rows, tk, :]
                    ag = ag + torch.einsum("mcv,bcnv->mbn", a, wg[e, tp, tk, :, :])
                    au = au + torch.einsum("mcv,bcnv->mbn", a, wu[e, tp, tk, :, :])
                if bg is not None:
                    ag = ag + bg[e, tp, :][None, :, :]
                if bu is not None:
                    au = au + bu[e, tp, :][None, :, :]
                hs[e, i, :, tp, :] = _act(ag, au, act).to(hs.dtype)


def _moe_down_slots(
    tid: Tensor,
    hs5: Tensor,
    w2: Tensor,
    b2: Tensor | None,
    rank: Tensor,
    ntile: Tensor,
    ys: Tensor,
) -> None:
    """:func:`_moe_down_grouped` with the grid of :func:`_moe_up_slots`."""
    _, _, tm, pairs, _ = hs5.shape
    _, panels, _, panel, _ = w2.shape
    n_ent = tid.size(0)
    for tp, tf in hl.tile([panels, n_ent], block_size=[1, 1]):
        f = tf.begin
        for e in hl.grid(tid[f], tid[f] + 1):
            for i in hl.grid(torch.where(rank[e, f] == 0, ntile[e], 0)):
                acc = hl.zeros([tm, tp, panel], dtype=torch.float32)
                for tk in hl.tile(pairs):
                    acc = acc + torch.einsum(
                        "mcv,bcnv->mbn", hs5[e, i, :, tk, :], w2[e, tp, tk, :, :]
                    )
                if b2 is not None:
                    acc = acc + b2[e, tp, :][None, :, :]
                ys[e, i, :, tp, :] = acc


def _moe_task_table(
    ntile: Tensor, tasks: Tensor, off: Tensor, per: hl.constexpr
) -> None:
    """The table of the tasks with work for :func:`_moe_up_busy` and
    :func:`_moe_down_busy`, in one iteration of one thread: ``tasks`` ``[E *
    W, 4]``, slot ``s`` ``= (e, u, tiles, off[e])`` for the expert's ``per``
    (W) tasks, the experts by their row tiles, most first (a counting sort
    over the tile counts), then empty slots (no tiles); ``off`` ``[E]`` the
    experts' first tiles in the packed buffers, the tile counts summed in
    expert order."""
    n_exp = ntile.size(0)
    for _ in hl.grid(1):
        for s0 in hl.grid(tasks.size(0)):
            tasks[s0, 2] = 0
        o = hl.zeros([], dtype=torch.int32)
        for e1 in hl.grid(n_exp):
            off[e1] = o
            o = o + ntile[e1]
        top = hl.zeros([], dtype=torch.int32)
        for e0 in hl.grid(n_exp):
            top = torch.where(ntile[e0] > top, ntile[e0], top)
        n = hl.zeros([], dtype=torch.int32)
        for r in hl.grid(top):
            v = top - r
            for e in hl.grid(n_exp):
                if ntile[e] == v:
                    for u in hl.grid(per):
                        tasks[n, 0] = e
                        tasks[n, 1] = u
                        tasks[n, 2] = v
                        tasks[n, 3] = off[e]
                        n = n + 1


def _moe_up_busy(
    x3: Tensor,
    lst3: Tensor,
    wg: Tensor,
    wu: Tensor,
    bg: Tensor | None,
    bu: Tensor | None,
    tasks: Tensor,
    hs: Tensor,
    k: hl.constexpr,
    act: hl.constexpr,
    group: hl.constexpr,
) -> None:
    """:func:`_moe_up_grouped` over a 1-D grid of tasks, vLLM's form: task
    ``(e, u, tiles, off[e])`` of the table of :func:`_moe_task_table` is
    expert ``e``'s ``group`` neighbouring panels ``u`` over all of its row
    tiles (``hs`` ``[tiles, TM, I/P, P]``, the expert's from tile ``off[e]``
    on), each tile's rows shared by the group's panels: they are gathered
    from ``x`` once per tile, over the whole K, and every panel of the group
    reads them from there (tiles up to ``_STAGE_BYTES``, else
    :func:`_moe_up_busy_chunked`). The table holds the tasks with work,
    heaviest first; with the dynamic schedule each thread starts on its own
    tasks and threads that run out take tasks from the others, so that a
    router's uneven loads don't leave threads idle. Empty slots do
    nothing."""
    n_slots = tasks.size(0)
    _, _, tm = lst3.shape
    _, _, _, panel, _ = wg.shape
    for ts in hl.tile(n_slots, block_size=1):
        s = ts.begin
        for e in hl.grid(tasks[s, 0], tasks[s, 0] + 1):
            for u in hl.grid(tasks[s, 1], tasks[s, 1] + 1):
                # The tile index o + i only in stores here: the down GEMM, which
                # loads by it, loops over [off, off + tiles) instead, the form
                # the valid-kernels check can follow.
                o = tasks[s, 3]
                for i in hl.grid(tasks[s, 2]):
                    a = x3[lst3[e, i, :] // k, :, :]
                    for q in hl.grid(group):
                        p = u * group + q
                        ag = hl.zeros([tm, panel], dtype=torch.float32)
                        au = hl.zeros([tm, panel], dtype=torch.float32)
                        ag = ag + torch.einsum("mcv,cnv->mn", a, wg[e, p, :, :, :])
                        au = au + torch.einsum("mcv,cnv->mn", a, wu[e, p, :, :, :])
                        if bg is not None:
                            ag = ag + bg[e, p, :][None, :]
                        if bu is not None:
                            au = au + bu[e, p, :][None, :]
                        hs[o + i, :, p, :] = _act(ag, au, act).to(hs.dtype)


def _moe_up_busy_chunked(
    x3: Tensor,
    lst3: Tensor,
    wg: Tensor,
    wu: Tensor,
    bg: Tensor | None,
    bu: Tensor | None,
    tasks: Tensor,
    hs: Tensor,
    k: hl.constexpr,
    act: hl.constexpr,
    group: hl.constexpr,
) -> None:
    """:func:`_moe_up_busy` for row tiles too large to stage (see
    :func:`_stage_rows`): each panel gathers the tile's rows again per K
    chunk."""
    n_slots = tasks.size(0)
    _, _, tm = lst3.shape
    _, pairs, _ = x3.shape
    _, _, _, panel, _ = wg.shape
    for ts in hl.tile(n_slots, block_size=1):
        s = ts.begin
        for e in hl.grid(tasks[s, 0], tasks[s, 0] + 1):
            for u in hl.grid(tasks[s, 1], tasks[s, 1] + 1):
                o = tasks[s, 3]
                for i in hl.grid(tasks[s, 2]):
                    rows = lst3[e, i, :] // k
                    for q in hl.grid(group):
                        p = u * group + q
                        ag = hl.zeros([tm, panel], dtype=torch.float32)
                        au = hl.zeros([tm, panel], dtype=torch.float32)
                        for tk in hl.tile(pairs):
                            a = x3[rows, tk, :]
                            ag = ag + torch.einsum("mcv,cnv->mn", a, wg[e, p, tk, :, :])
                            au = au + torch.einsum("mcv,cnv->mn", a, wu[e, p, tk, :, :])
                        if bg is not None:
                            ag = ag + bg[e, p, :][None, :]
                        if bu is not None:
                            au = au + bu[e, p, :][None, :]
                        hs[o + i, :, p, :] = _act(ag, au, act).to(hs.dtype)


# Bytes of a gathered row tile (TM x H bf16) up to which the task grids' up
# GEMM stages it once per tile. The backend promotes buffers up to 1 MiB to
# the stack, so the tile lives on the stack of each thread of the parallel
# region, once per task (not per loop iteration). It must stay well inside
# the smallest thread stack it runs on, assuming the default stack sizes:
# the OpenMP workers' (libomp and libiomp5: 4 MiB on x86-64; vLLM sets no
# KMP_STACKSIZE or OMP_STACKSIZE) and the calling thread's (the process's
# stack limit, 8 MiB by default). It also sits next to the task's weight
# panels in L2 (_task_group counts one row tile there).
_STAGE_BYTES = 512 << 10


def _stage_rows(tm: int, hidden: int) -> bool:
    """Whether the task grids' up GEMM stages a row tile of ``tm`` rows of
    ``hidden`` bf16 (:func:`_moe_up_busy`) or gathers per K chunk
    (:func:`_moe_up_busy_chunked`)."""
    return 2 * tm * hidden <= _STAGE_BYTES


def _moe_down_busy(
    hs5: Tensor,
    w2: Tensor,
    b2: Tensor | None,
    tasks: Tensor,
    ys: Tensor,
    group: hl.constexpr,
) -> None:
    """The down GEMM over the tasks of :func:`_moe_up_busy`: ``hs5``
    ``[tiles, TM, I/2, 2]``, ``ys`` ``[tiles, TM, H/P, P]``, packed as
    ``hs``."""
    n_slots = tasks.size(0)
    _, tm, pairs, _ = hs5.shape
    _, _, _, panel, _ = w2.shape
    for ts in hl.tile(n_slots, block_size=1):
        s = ts.begin
        for e in hl.grid(tasks[s, 0], tasks[s, 0] + 1):
            for u in hl.grid(tasks[s, 1], tasks[s, 1] + 1):
                # (Over the packed tiles: see _moe_up_busy for o + i.)
                for i in hl.grid(tasks[s, 3], tasks[s, 3] + tasks[s, 2]):
                    for q in hl.grid(group):
                        p = u * group + q
                        acc = hl.zeros([tm, panel], dtype=torch.float32)
                        for tk in hl.tile(pairs):
                            acc = acc + torch.einsum(
                                "mcv,cnv->mn", hs5[i, :, tk, :], w2[e, p, tk, :, :]
                            )
                        if b2 is not None:
                            acc = acc + b2[e, p, :][None, :]
                        ys[i, :, p, :] = acc


def _moe_combine(
    tid: Tensor,
    tw: Tensor,
    out: Tensor,
    ys: Tensor,
    rank: Tensor,
    off: Tensor,
    tm: hl.constexpr,
    cap: hl.constexpr,
    bh: hl.constexpr,
) -> None:
    """``out[t] = sum_j tw[t, j] * ys[off[e] * tm + rank[e, t * k + j]]``,
    ``e = tid[t, j]``, in f32, in vLLM's order (j = 0 first); ``ys`` ``[rows,
    H]`` (one row index: Helion's Triton code takes one tensor-valued index
    per load); a rank is clamped to ``cap`` rows (an expert has at most one
    entry per token)."""
    n_tok, k = tid.shape
    n_exp = rank.size(0)
    for tt, th in hl.tile([n_tok, out.size(1)], block_size=[1, bh]):
        t = tt.begin
        acc = hl.zeros([th], dtype=torch.float32)
        for j in hl.grid(k):
            e = torch.clamp(tid[t, j], min=0, max=n_exp - 1)
            r = torch.clamp(rank[e, t * k + j], max=cap - 1)
            acc = acc + tw[t, j] * ys[off[e] * tm + r, th]
        out[t, th] = acc.to(out.dtype)


def _kernel(
    fn: object,
    *block_sizes: int,
    static_shapes: bool = True,
    schedule: str = "static",
) -> helion.Kernel:
    """``schedule``: how the grid's iterations go to the threads (the
    backend's CPU config key; ``static``, the default, gives each thread
    one contiguous share)."""
    extra = {} if schedule == "static" else {"cpu_grid_schedule": schedule}
    return constant(
        ("vllm_moe", fn, block_sizes, static_shapes, schedule),
        lambda: helion.kernel(
            fn,
            backend="mlir",
            static_shapes=static_shapes,
            config=helion.Config(block_sizes=list(block_sizes), **extra),
        ),
    )


def _divisor(n: int, choices: tuple[int, ...]) -> int:
    return next((c for c in choices if n % c == 0), choices[-1])


def _row_tile(tokens: int, topk: int, experts: int) -> int:
    """Rows per tile of an expert: 16 (one AMX row block) while experts
    average at most 32 rows, less padding in their last tiles; else 32 (two
    blocks, each weight chunk serves twice the rows)."""
    return 16 if tokens * topk <= 32 * experts else 32


# Gate/up columns per grid cell: 32 (two AMX column blocks per accumulator;
# two accumulators, gate and up, keep the AMX tiles within the eight
# registers).
_PANEL_UP = 32


def _panel_down(n: int) -> int:
    """Down columns per grid cell: 64 (four AMX column blocks) where they
    divide N, else 32."""
    return 64 if n % 64 == 0 else 32


# L1 data cache per core of SPR/EMR.
_L1D_BYTES = 48 << 10
# K pairs of one AMX step (32 bf16 of K).
_STEP_PAIRS = 16


def _pairs_chunk(
    pairs: int, panel: int, weights: int, tm: int, reused: bool = True
) -> int:
    """K pairs per chunk of a GEMM cell (``weights`` VNNI panels of ``panel``
    columns, ``tm`` rows): the largest multiple of an AMX step dividing
    ``pairs`` (a ragged chunk would be masked) whose chunks of the weights
    and of the rows (4 bytes per pair and column or row) fit the L1D
    together, so each AMX step's operands come from L1; longer chunks pay
    the accumulators' loop overhead less often. Without ``reused`` (fewer
    entries than threads: a cell's tile holds one or few entries, and each
    weight chunk serves those rows once) there is no reuse to keep in L1:
    chunks of two AMX steps."""
    most = max(_L1D_BYTES // (4 * (weights * panel + tm)), _STEP_PAIRS)
    if not reused:
        most = 2 * _STEP_PAIRS
    return next(
        c
        for c in range(most // _STEP_PAIRS * _STEP_PAIRS, 0, -_STEP_PAIRS)
        if pairs % c == 0
    )


# L2 per core of SPR/EMR.
_L2_BYTES = 2 << 20


def _task_group(
    panels: int, panel: int, weights: int, k_dim: int, tm: int, topk: int
) -> int:
    """Panels per task of the task grids, as vLLM sizes its tasks: about
    threads / top-k tasks per expert (a token's k experts then spread over
    all threads), at most as many panels as fit the L2 next to one row tile
    (``weights`` bf16 panels of ``panel`` columns and K ``k_dim``); the
    largest divisor of the panels not above that, so every task is whole."""
    want = panels // max(1, omp_threads() // topk)
    fit = (_L2_BYTES - 2 * tm * k_dim) // (2 * weights * panel * k_dim)
    most = max(1, min(want, fit))
    return next(g for g in range(most, 0, -1) if panels % g == 0)


# Cells per thread the grouped grid aims at: experts with entries are few and
# their tiles uneven, so several cells per thread let the static schedule
# even them out.
_CELLS_PER_THREAD = 3


def _pack_vnni(w: Tensor, panel: int) -> Tensor:
    """``[E, N, K]`` -> AMX VNNI panels ``[E, N/P, K/2, P, 2]``."""
    e, n, k = w.shape
    return (
        w.reshape(e, n // panel, panel, k // 2, 2).permute(0, 1, 3, 2, 4).contiguous()
    )


def _pad_rows(w: Tensor, rows: int) -> Tensor:
    if w.shape[1] == rows:
        return w
    pad = w.new_zeros((w.shape[0], rows - w.shape[1], *w.shape[2:]))
    return torch.cat([w, pad], dim=1)


class _Form:
    """What a handle's calls of one ``(T, k)`` share: the sort's buffers (and
    the task tables), views of the expert storage that every handle shares
    (``hs``, ``ys``) and the kernels' prepared calls, made by the first call
    (under the lock every handle shares, as every call)."""

    def __init__(self, moe: PrepackedMoE, tokens: int, topk: int) -> None:
        e, h, i = moe.experts, moe.hidden, moe.inter
        self.experts = e
        self.tm = tm = _row_tile(tokens, topk, e)
        self.nt = nt = -(-tokens // tm)
        self.cap = cap = nt * tm
        self.k = topk
        self.entries = tokens * topk
        z = torch.zeros
        # An expert's count is at most the token count, so its list fits cap.
        # Wide enough for every entry even if a row repeats an id (not
        # allowed, but then nothing is written outside the buffers), in whole
        # row tiles: ``lst3`` stays a contiguous view, which the backend
        # passes without a copy (the up kernel reads at most nt tiles). Zeros:
        # rows past an expert's count are read (results nobody reads) and
        # must be entries of this token count.
        wide = -(-max(cap, tokens * topk) // tm) * tm
        self.lst = z(e, wide, dtype=torch.int32)
        self.lst3 = self.lst.view(e, wide // tm, tm)
        self.rank = z(e, tokens * topk, dtype=torch.int32)
        self.cnt = z(e, dtype=torch.int32)
        self.ntile = z(e, dtype=torch.int32)
        self.bytes = 4 * (self.lst.numel() + self.rank.numel())
        # More entries than experts: the task grids (vLLM's form).
        packed = _TASK_GRID and self.entries > e
        if packed:
            # The experts' tiles packed in expert order from the offsets the
            # task table's kernel writes: at most one partial tile per expert
            # (and at most nt tiles each, the sort's clamp).
            tiles = min(e * nt, (tokens * topk + e * (tm - 1)) // tm)
            self.off = z(e, dtype=torch.int32)
        else:
            tiles = e * nt
            self.off = torch.arange(0, tiles, nt, dtype=torch.int32)
        hs, ys = moe._storage(tiles * tm * i, tiles * tm * h)
        self.generation = _SCRATCH[2]
        self.hs = hs.view(tiles * tm, i)
        self.ys = ys.view(tiles * tm, h)
        if packed:
            self.hs_up = self.hs.view(tiles, tm, i // _PANEL_UP, _PANEL_UP)
            self.hs5 = self.hs.view(tiles, tm, i // 2, 2)
            self.ys_down = self.ys.view(tiles, tm, h // moe.p_down, moe.p_down)
        else:
            self.hs_up = self.hs.view(e, nt, tm, i // _PANEL_UP, _PANEL_UP)
            self.hs5 = self.hs.view(e, nt, tm, i // 2, 2)
            self.ys_down = self.ys.view(e, nt, tm, h // moe.p_down, moe.p_down)
        self.bh = _divisor(h, (256, 192, 128, 64, 32))
        # The weighted sum of few tokens takes a whole row per iteration:
        # one token is one iteration, with no parallel region.
        self.bh_out = h if tokens * h <= _SMALL_PREP else self.bh
        # Few entries: one thread scans E * T * k entries, no parallel region.
        self.sort_one = e * tokens * topk <= _SMALL_SORT
        # Few entries: the (panel, entry) grids (_moe_up_slots).
        self.slots = _SLOT_GRID and _slot_grid(self.entries, e)
        # The task grids' panels per task, tasks per expert and busy tasks'
        # table, per GEMM.
        self.tasks = None
        if packed:
            self.tasks = []
            for n, panel, weights, k_dim in (
                (i // _PANEL_UP, _PANEL_UP, 2, h),
                (h // moe.p_down, moe.p_down, 1, i),
            ):
                g = _task_group(n, panel, weights, k_dim, tm, topk)
                table = z(e * (n // g), 4, dtype=torch.int32)
                self.tasks.append((g, n // g, table))
                self.bytes += 4 * table.numel()
        # (The entry grids and the task grids take other call arguments.)
        assert not (self.slots and self.tasks is not None)
        self.calls = Prepared()

    def _groups(self, panel: int, n: int) -> int:
        """Expert groups of the (panel, group) grid: the power of two dividing
        E that brings panels x groups nearest to ``_CELLS_PER_THREAD`` cells
        per thread."""
        e = self.experts
        panels, aim = n // panel, _CELLS_PER_THREAD * omp_threads()
        best = 0
        for g in (1, 2, 4, 8, 16, 32, 64):
            if e % g == 0 and (
                best == 0 or abs(panels * g - aim) < abs(panels * best - aim)
            ):
                best = g
        return best

    def kernels(self, moe: PrepackedMoE) -> tuple[tuple, ...]:
        """``(kernel, bound arguments)`` of the kernels, in call order; their
        varying arguments come first: the flat ids, (the task tables: none,)
        x's pairs (and the flat ids for the entry grids), none (the flat ids),
        and (ids, weights, out)."""
        e, h, i = self.experts, moe.hidden, moe.inter
        sort = _kernel(_moe_sort_one if self.sort_one else _moe_sort)
        out = []
        out.append(
            (sort, (self.lst, self.rank, self.cnt, self.ntile, self.tm, self.nt))
        )
        if self.slots:
            for fn, panel, pairs, weights, args in (
                (
                    _moe_up_slots,
                    _PANEL_UP,
                    h // 2,
                    2,
                    (
                        self.lst3,
                        moe.wg,
                        moe.wu,
                        moe.bg,
                        moe.bu,
                        self.rank,
                        self.ntile,
                        self.hs_up,
                        self.k,
                        moe.act,
                    ),
                ),
                (
                    _moe_down_slots,
                    moe.p_down,
                    i // 2,
                    1,
                    (self.hs5, moe.w2, moe.b2, self.rank, self.ntile, self.ys_down),
                ),
            ):
                chunk = _pairs_chunk(pairs, panel, weights, self.tm, False)
                out.append((_kernel(fn, chunk), args))
            out.append(
                (
                    _kernel(_moe_combine),
                    (self.ys, self.rank, self.off, self.tm, self.cap, self.bh_out),
                )
            )
            return tuple(out)
        for _, per, table in self.tasks or ():
            out.append((_kernel(_moe_task_table), (self.ntile, table, self.off, per)))
        for up, busy, grouped, panel, n, pairs, weights, args, at in (
            (
                True,
                _moe_up_busy,
                _moe_up_grouped,
                _PANEL_UP,
                i,
                h // 2,
                2,
                [
                    self.lst3,
                    moe.wg,
                    moe.wu,
                    moe.bg,
                    moe.bu,
                    self.ntile,
                    self.hs_up,
                    self.k,
                    moe.act,
                ],
                6,
            ),
            (
                False,
                _moe_down_busy,
                _moe_down_grouped,
                moe.p_down,
                h,
                i // 2,
                1,
                [self.hs5, moe.w2, moe.b2, self.ntile, self.ys_down],
                4,
            ),
        ):
            chunk = _pairs_chunk(
                pairs, panel, weights, self.tm, self.entries >= omp_threads()
            )
            if self.tasks is not None:
                g, _, table = self.tasks[0 if up else 1]
                args[at - 1] = table
                blocks = (chunk,)
                if up and _stage_rows(self.tm, h):
                    blocks = ()  # (the whole K at once)
                elif up:
                    busy = _moe_up_busy_chunked
                out.append(
                    (_kernel(busy, *blocks, schedule=_TASK_SCHEDULE), (*args, g))
                )
                continue
            g = self._groups(panel, n)
            # The grouped kernel indexes the output by groups.
            args[at] = args[at].view(e // g, g, *args[at].shape[1:])
            out.append((_kernel(grouped, chunk), tuple(args)))
        out.append(
            (
                _kernel(_moe_combine),
                (self.ys, self.rank, self.off, self.tm, self.cap, self.bh_out),
            )
        )
        return tuple(out)


# The task grids for more entries than experts (False: the expert groups'
# grids there too), and their grids' schedule: each thread starts on its own
# tasks, and threads that run out take tasks from the others.
_TASK_GRID = True
_TASK_SCHEDULE = "dynamic"


# The expert buffers hs and ys shared by every handle, and the
# storage's generation (see PrepackedMoE._storage); one lock serializes the
# handles' calls, which share them.
_SCRATCH: list = [
    torch.empty(0, dtype=torch.bfloat16),
    torch.empty(0, dtype=torch.float32),
    0,
]
_SCRATCH_LOCK = threading.Lock()


# Bytes of the sort buffers that forms of past token counts keep; beyond it
# the least recently used forms are dropped (and made again when their token
# count comes back).
_FORM_BYTES = 256 << 20


class PrepackedMoE:
    """bf16 fused MoE experts, the form of vLLM's ``cpu_prepack_moe_weight``
    plus ``cpu_fused_moe``: ``moe(out, x, topk_weights, topk_ids)`` writes
    ``sum_j topk_weights[t, j] * expert_{topk_ids[t, j]}(x[t])`` into ``out``
    and returns it, where ``expert_e(v) = act(v @ w13[e].T + b13[e]) @
    w2[e].T + b2[e]``, the activation's output rounded to bf16 (as vLLM's
    kernel and its test's reference do).

    ``w13`` ``[E, 2I, H]`` (gate rows, then up rows; interleaved for
    ``swigluoai``), ``w2`` ``[E, H, I]``, biases ``[E, 2I]`` and ``[E, H]``
    or ``None``. They are copied and packed at construction: later changes
    of the caller's tensors are not seen. H must be a multiple of 32 (as
    vLLM requires); I is padded with zeros to one.

    ``x`` ``[T, H]`` bf16, ``topk_weights`` ``[T, k]`` f32, ``topk_ids``
    ``[T, k]`` int32 with ids in ``[0, E)`` (checked), distinct per row (not
    checked: vLLM's op doesn't either; repeated ids stay inside the
    buffers), ``out`` ``[T, H]`` bf16. Calls are serialized across all
    handles: they share the expert buffers. Memory: the expert buffers
    ``hs`` bf16 and ``ys`` f32 of ``R`` rows of I and H (``R`` about ``T *
    k + E * TM``, or ``E`` times T rounded up to row tiles where the experts
    have at most one entry each) of the largest call seen by any handle,
    shared by every handle and T (not zeroed: only the tiles of experts with
    entries are touched), plus
    per handle and ``(T, k)`` the sort's buffers (about ``8 E T k`` bytes),
    kept up to ``_FORM_BYTES`` for recent ``(T, k)``.
    """

    def __init__(
        self,
        w13: Tensor,
        w2: Tensor,
        w13_bias: Tensor | None = None,
        w2_bias: Tensor | None = None,
        act: str = "silu",
    ) -> None:
        op = "PrepackedMoE"
        require(
            act in ACTIVATIONS, op, f"act must be one of {ACTIVATIONS}, got {act!r}"
        )
        require(
            w13.dim() == 3 and w2.dim() == 3 and w13.shape[0] == w2.shape[0],
            op,
            "w13 must be [E, 2I, H] and w2 [E, H, I]",
        )
        e, two_i, h = map(int, w13.shape)
        i = two_i // 2
        require(
            two_i % 2 == 0 and tuple(w2.shape) == (e, h, i),
            op,
            f"w2 must be [{e}, {h}, {i}] for w13 {tuple(w13.shape)}, got {tuple(w2.shape)}",
        )
        require(h % 32 == 0, op, f"the hidden size must be a multiple of 32, got {h}")
        require(
            w13.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16,
            op,
            "w13 and w2 must be bf16",
        )
        for b, shape in ((w13_bias, (e, two_i)), (w2_bias, (e, h))):
            require(
                b is None or tuple(b.shape) == shape,
                op,
                f"bias must be {list(shape)}, got {None if b is None else tuple(b.shape)}",
            )
        self.experts, self.hidden, self.act = e, h, act
        self.inter = i_pad = -(-i // 32) * 32
        self.p_down = _panel_down(h)
        with torch.inference_mode(False), torch.no_grad():
            w13 = w13.detach().contiguous()
            if act == "swigluoai":
                wg, wu = w13[:, 0::2], w13[:, 1::2]
            else:
                wg, wu = w13[:, :i], w13[:, i:]
            self.wg = _pack_vnni(_pad_rows(wg.contiguous(), i_pad), _PANEL_UP)
            self.wu = _pack_vnni(_pad_rows(wu.contiguous(), i_pad), _PANEL_UP)
            w2p = w2.detach().contiguous()
            if i_pad != i:
                w2p = torch.cat([w2p, w2p.new_zeros(e, h, i_pad - i)], dim=2)
            self.w2 = _pack_vnni(w2p, self.p_down)
            self.bg = self.bu = self.b2 = None
            if w13_bias is not None:
                b = w13_bias.detach().float()
                bg, bu = (
                    (b[:, 0::2], b[:, 1::2])
                    if act == "swigluoai"
                    else (b[:, :i], b[:, i:])
                )
                self.bg = _pad_rows(bg.contiguous(), i_pad).reshape(e, -1, _PANEL_UP)
                self.bu = _pad_rows(bu.contiguous(), i_pad).reshape(e, -1, _PANEL_UP)
            if w2_bias is not None:
                self.b2 = (
                    w2_bias.detach().float().reshape(e, -1, self.p_down).contiguous()
                )
        self._forms: OrderedDict[tuple[int, int], _Form] = OrderedDict()
        # The storage generation of the forms (see _form).
        self._generation = _SCRATCH[2]
        # The expert storage and the lock are the module's, shared by every
        # handle: a model's MoE layers run one after another, so one set of
        # expert buffers serves them all.
        self._lock = _SCRATCH_LOCK

    def _storage(self, hs_elements: int, ys_elements: int) -> tuple[Tensor, Tensor]:
        """Views of these sizes of the shared expert storage, grown if needed
        to the larger of each buffer's old and new size (a new generation:
        forms of every handle made on the old one are made again at their
        next call; their views keep the old storage until then)."""
        if _SCRATCH[0].numel() < hs_elements or _SCRATCH[1].numel() < ys_elements:
            hs_total = max(hs_elements, _SCRATCH[0].numel())
            ys_total = max(ys_elements, _SCRATCH[1].numel())
            self._forms.clear()
            _SCRATCH[0] = _SCRATCH[1] = None
            # Not zeroed: only the row tiles of experts with entries are
            # written and read, so pages of the others are never touched.
            _SCRATCH[0] = torch.empty(hs_total, dtype=torch.bfloat16)
            _SCRATCH[1] = torch.empty(ys_total, dtype=torch.float32)
            _SCRATCH[2] += 1
        return _SCRATCH[0][:hs_elements], _SCRATCH[1][:ys_elements]

    def _form(self, tokens: int, topk: int) -> _Form:
        """The form of ``(tokens, topk)`` (call under ``_lock``)."""
        key = (tokens, topk)
        if self._generation != _SCRATCH[2]:
            # Another handle grew the storage: every form holds views of the
            # old one, so all of them go (and the old storage with them).
            self._forms.clear()
            self._generation = _SCRATCH[2]
        form = self._forms.get(key)
        if form is not None:
            self._forms.move_to_end(key)
            return form
        with torch.inference_mode(False):
            form = _Form(self, tokens, topk)
        self._generation = form.generation  # (the form may have grown it)
        self._forms[key] = form
        kept = sum(f.bytes for f in self._forms.values())
        while kept > _FORM_BYTES and len(self._forms) > 1:
            kept -= self._forms.popitem(last=False)[1].bytes
        return form

    def __call__(
        self, out: Tensor, x: Tensor, topk_weights: Tensor, topk_ids: Tensor
    ) -> Tensor:
        op, h = "PrepackedMoE", self.hidden
        t = int(x.shape[0]) if x.dim() == 2 else -1
        k = int(topk_ids.shape[1]) if topk_ids.dim() == 2 else -1
        # The messages only on a refusal: formatting them costs per call.
        if not (x.dim() == 2 and x.shape[1] == h and x.dtype == torch.bfloat16):
            require(
                False, op, f"x must be bf16 [T, {h}], got {x.dtype} {tuple(x.shape)}"
            )
        if not (out.shape == x.shape and out.dtype == x.dtype):
            require(
                False,
                op,
                f"out must be bf16 [{t}, {h}], got {out.dtype} {tuple(out.shape)}",
            )
        if not (topk_ids.dim() == 2 and topk_ids.shape[0] == t):
            require(
                False, op, f"topk_ids must be [{t}, k], got {tuple(topk_ids.shape)}"
            )
        if not (
            topk_weights.shape == topk_ids.shape and topk_weights.dtype == torch.float32
        ):
            require(False, op, "topk_weights must be f32 of topk_ids' shape")
        if not (topk_ids.dtype == torch.int32 and 1 <= k <= self.experts):
            require(False, op, f"topk_ids must be int32 with 1 <= k <= {self.experts}")
        if t == 0:
            return out
        dense = (k, 1)
        tid = topk_ids if topk_ids.stride() == dense else as_dense(topk_ids)
        check_index_range("topk_ids", tid, self.experts, op)
        x = x if x.stride() == (h, 1) else as_dense(x)
        tw = topk_weights if topk_weights.stride() == dense else as_dense(topk_weights)
        dst = out if out.is_contiguous() else torch.empty_like(x)
        flat = tid.view(-1)
        with self._lock:
            form = self._form(t, k)
            varying = (
                ((flat,), (x.view(t, h // 2, 2), flat), (flat,), (tid, tw, dst))
                if form.slots
                else ((flat,), (x.view(t, h // 2, 2),), (), (tid, tw, dst))
            )
            if form.tasks is not None:
                varying = (varying[0], (), (), *varying[1:])  # (the task tables)
            entries = [form.calls.get(n) for n in range(len(varying))]
            if entries[-1] is None:  # the first call records the native calls
                for n, (kernel, bound) in enumerate(form.kernels(self)):
                    form.calls.run(n, kernel, varying[n], bound)
            else:
                for entry, args in zip(entries, varying):
                    entry.run(*args)
        if dst is not out:
            out.copy_(dst)
        return out

    def forms(self, tokens: int, topk: int) -> list | None:
        """The :class:`~.vllm_prepared.Form` of each kernel call of a call of
        ``tokens`` tokens and ``topk`` experts each, in order, for a caller
        that runs them with arguments it binds once (a decoder layer's calls
        per step); None before such a call recorded them. Their args name
        ``"ids"`` (the flat ``[T * k]`` view of ``"topk_ids"``), ``"x pairs"``
        (x's ``[T, H / 2, 2]`` view), ``"topk_ids"``, ``"topk_weights"`` and
        ``"out"`` (written by the last one); the rest are this handle's
        weights and the form's buffers, bound in the calls. The routing
        reaches the later calls through those buffers: which kernels run
        depends only on ``(tokens, topk)``. Run them under :attr:`lock` and
        one form's calls at a time; the keys hold the storage generation of
        the handle's forms (:func:`generation`, as :meth:`_form` tracks it):
        forms of an older one bind freed storage. The lock isn't reentrant
        and a caller holds it around all of its calls, so the fallbacks don't
        take it: each runs its kernel on its bound arguments."""
        from .vllm_prepared import Form

        with self._lock:
            if self._generation != _SCRATCH[2]:
                return None
            form = self._forms.get((tokens, topk))
            if form is None:
                return None
            names = (
                (
                    ("ids",),
                    ("x pairs", "ids"),
                    ("ids",),
                    ("topk_ids", "topk_weights", "out"),
                )
                if form.slots
                else (("ids",), ("x pairs",), (), ("topk_ids", "topk_weights", "out"))
            )
            if form.tasks is not None:
                names = (names[0], (), (), *names[1:])
            entries = [form.calls.get(n) for n in range(len(names))]
            if any(e is None or not e.native for e in entries):
                return None
            out = []
            for n, (entry, varying) in enumerate(zip(entries, names)):
                out.append(
                    Form(
                        ("moe", tokens, topk, n, id(entry), self._generation),
                        entry.call,
                        varying,
                        ("out",) if "out" in varying else (),
                        _bound_kernel(entry),
                    )
                )
            return out

    @property
    def lock(self) -> threading.Lock:
        """The lock every handle's calls take (they share the expert storage);
        not reentrant."""
        return self._lock


def _bound_kernel(entry) -> Callable:
    """The kernel of ``entry`` with its bound arguments: a refused call's path."""
    return lambda *args: entry.kernel(*args, *entry.bound)


def generation() -> int:
    """How often the expert storage that every handle shares was made: part of
    the keys of :meth:`PrepackedMoE.forms`."""
    return _SCRATCH[2]


ROUTINGS = ("renormalize", "logsumexp", "softmax")


def _router_topk(
    logits: Tensor, tw: Tensor, tid: Tensor, pos: Tensor, routing: hl.constexpr
) -> None:
    """Per row of ``logits`` ``[T, E]`` (T a runtime size): the top ``k``
    (``tw.size(1)``) in the order of :func:`~.kernels.first_max` (larger
    first, of equal values the lowest expert), k steps each taking the first
    maximum of the experts not yet taken. NaN ranks
    above every number, as in ``torch.topk``, and ``-inf`` entries are taken
    like others, so the ids of a row are always k distinct experts in
    ``[0, E)``; the weights follow the arithmetic (NaN in, NaN out). Weights
    in f32: ``renormalize`` a softmax over the k logits; ``logsumexp``
    ``exp(logit - logsumexp_E)``; ``softmax`` a softmax over E first, then
    the top k of the scores (DeepSeek's grouped top-k with one group).
    ``pos`` is ``arange(E)`` (int32)."""
    n_tok, n_exp = logits.shape
    n_exp = hl.specialize(n_exp)
    k = hl.specialize(tw.size(1))
    hl.specialize(tid.size(1))
    hl.specialize(pos.size(0))
    for tt in hl.tile(n_tok):
        row = logits[tt, :].to(torch.float32)
        idx = pos[None, :]
        mx = torch.amax(row, dim=1, keepdim=True)
        ex = torch.exp(row - mx)
        total = torch.sum(ex, dim=1)
        if routing == "softmax":
            row = ex / total[:, None]
        # NaN as the largest value: the order has no NaN left.
        key = torch.where(row != row, float("inf"), row)
        first = torch.amax(key, dim=1)
        norm = hl.zeros([tt], dtype=torch.float32)
        taken = hl.zeros([tt, n_exp], dtype=torch.float32)
        for j in hl.grid(k):
            # The first maximum of the experts not taken: the next in the
            # order: kernels.first_max(key, idx, mask=taken == 0.0) with the
            # mask computed twice (one mask for both uses lowers to a slower
            # loop).
            cand = torch.where(taken > 0.0, float("-inf"), key)
            m = torch.amax(cand, dim=1)
            hit = torch.logical_and(cand == m[:, None], taken == 0.0)
            at = torch.amin(torch.where(hit, idx, n_exp), dim=1)
            pick = idx == at[:, None]
            v = torch.sum(torch.where(pick, row, 0.0), dim=1)
            tid[tt, j] = at
            if routing == "softmax":
                tw[tt, j] = v
            elif routing == "logsumexp":
                tw[tt, j] = torch.exp(v - first) / total
            else:
                w = torch.exp(v - first)
                norm = norm + w
                tw[tt, j] = w
            taken = torch.where(pick, 1.0, taken)
        if routing == "renormalize":
            for j2 in hl.grid(k):
                tw[tt, j2] = tw[tt, j2] / norm


# The router's prepared calls, by (E, k, logits dtype, routing, one token): one
# compile serves every token count above one.
_ROUTER = Prepared()


class MoERouter:
    """vLLM's CPU MoE router: ``router(x) -> (topk_weights f32, topk_ids
    int32)``, both ``[T, k]`` and new per call. The gate GEMM ``x @ gate.T``
    (bf16 logits, :class:`~.linear.PrepackedLinear`), then
    :func:`_router_topk`: ``renormalize`` (Qwen3-MoE, Qwen3-Next:
    ``_softmax_topk(.., renormalize=True)``), ``logsumexp`` (``False``) or
    ``softmax`` (``_grouped_topk`` with one group, softmax scoring, no
    renormalization or scaling: DeepSeek-V2-Lite). Ties go to the lowest
    expert; ``torch.topk``'s order among ties is unspecified."""

    def __init__(self, gate: Tensor, top_k: int, routing: str = "renormalize") -> None:
        from .linear import PrepackedLinear

        require(gate.dim() == 2, "MoERouter", "gate must be [E, H]")
        experts, hidden = map(int, gate.shape)
        self._init(experts, hidden, top_k, routing, None)
        self.gate = PrepackedLinear(gate)

    @classmethod
    def without_gate(
        cls, experts: int, top_k: int, routing: str = "renormalize"
    ) -> MoERouter:
        """The router's top-k alone, for logits the caller computes
        (:meth:`topk`; calling the router needs a gate)."""
        router = cls.__new__(cls)
        router._init(experts, None, top_k, routing, None)
        return router

    def _init(
        self,
        experts: int,
        hidden: int | None,
        top_k: int,
        routing: str,
        gate: object | None,
    ) -> None:
        """What both constructors set, checked (``gate``: the packed gate or
        None)."""
        op = "MoERouter"
        require(
            routing in ROUTINGS,
            op,
            f"routing must be one of {ROUTINGS}, got {routing!r}",
        )
        require(1 <= top_k <= experts, op, "gate must be [E, H] and 1 <= top_k <= E")
        self.experts, self.hidden = experts, hidden
        self.top_k, self.routing, self.gate = top_k, routing, gate
        self.pos = constant(
            ("vllm_moe-pos", experts),
            lambda: torch.arange(experts, dtype=torch.int32),
        )

    def topk(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        """The top-k of given logits ``[T, E]``."""
        if logits.dim() != 2 or logits.shape[1] != self.experts:
            require(
                False,
                "MoERouter",
                f"logits must be [T, {self.experts}], got {tuple(logits.shape)}",
            )
        t = int(logits.shape[0])
        tw = torch.empty((t, self.top_k), dtype=torch.float32)
        tid = torch.empty((t, self.top_k), dtype=torch.int32)
        if t == 0:
            return tw, tid
        if logits.stride() != (self.experts, 1):
            logits = as_dense(logits)
        # One token (decode of one sequence) has a static compile of its own:
        # a runtime grid of one iteration still enters its parallel region.
        one = t == 1
        key = (self.experts, self.top_k, logits.dtype, self.routing, one)
        entry = _ROUTER.get(key)
        if entry is None:
            rows = 1 if one else PRIME_ROWS
            with torch.inference_mode(False):
                prime = (
                    torch.zeros((rows, self.experts), dtype=logits.dtype),
                    torch.empty((rows, self.top_k), dtype=torch.float32),
                    torch.empty((rows, self.top_k), dtype=torch.int32),
                )
            # One row per iteration: rows are independent, and the row's k
            # steps compile fast and run in registers.
            entry = _ROUTER.prepare(
                key,
                _kernel(_router_topk, 1, static_shapes=one),
                prime,
                (self.pos, self.routing),
            )
        entry.run(logits, tw, tid)
        return tw, tid

    def form(self, rows: int, dtype: torch.dtype = torch.bfloat16):
        """The :class:`~.vllm_prepared.Form` of :meth:`topk` of ``rows`` rows
        of ``dtype`` logits: args ``("logits", "topk_weights", "topk_ids")``,
        written into the last two (``[rows, k]`` f32 and int32). None before
        such a call compiled it."""
        from .vllm_prepared import Form

        one = rows == 1
        entry = _ROUTER.get((self.experts, self.top_k, dtype, self.routing, one))
        if entry is None or not entry.native:
            return None

        def fallback(logits, tw, tid, *_):
            made = self.topk(logits)
            tw.copy_(made[0])
            tid.copy_(made[1])

        return Form(
            ("router", rows, id(entry)),
            entry.call,
            ("logits", "topk_weights", "topk_ids"),
            ("topk_weights", "topk_ids"),
            fallback,
        )

    def __call__(self, x: Tensor) -> tuple[Tensor, Tensor]:
        require(self.gate is not None, "MoERouter", "a router without a gate")
        return self.topk(self.gate(x))
