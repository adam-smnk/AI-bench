"""Top-k and top-p masks of f32 logits, in place: vLLM's
``apply_top_k_top_p_triton`` (``vllm/v1/sample/ops/topk_topp_triton.py``)
as a Helion MLIR CPU kernel.

Per row, top-k keeps the logits at least the k-th largest one (ties at it
included, as vLLM's sort-based reference does; vLLM's kernel keeps exactly
k); then top-p drops, among those, the logits whose cumulative softmax mass
in ascending order is at most 1 - p, all but the largest. That keeps every
logit whose mass strictly above it is below p, and of a tie at the
boundary, as many as that cumulative sum keeps: the first ones by position,
as vLLM's kernel does. The rest become -inf. k >= vocab disables top-k for
a row, p >= 1 top-p (as in vLLM's kernel; its sort-based reference also
drops logits whose probability underflows to 0).

Both thresholds come from a bisection per row over passes of the row, not
from a sort. The first pass also keeps the largest logit of every chunk of
the row, so that a pass skips the chunks that can't hold a logit above the
midpoint:
- top-k on the value, counting logits at least the midpoint, until exactly k
  are, or no float lies between the bracket's ends (then the k-th value has
  ties, which stay); rows with at most k finite logits keep them all;
- top-p on exp(x - max), written once per row to a workspace (0 for logits
  top-k dropped), on which a logit is above another if its exp is: the mass
  and the count above the midpoint, until one value is left between the
  bracket's ends. Sums are f32 over 256 lanes, so a row whose masses differ
  in the last bits from a sorted cumulative sum may keep a different logit
  at the boundary; vLLM's test allows 3 per row.
Logits may be -inf (rows of only -inf stay as they are); a row with a NaN
or +inf isn't masked and the call raises. A vocab that isn't a multiple of
16, or rows with a stride, are masked in a padded contiguous copy and
copied back.
"""

from __future__ import annotations

import functools
import math

import helion
import helion.language as hl
import torch
from torch import Tensor

from .kernels import omp_threads
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import ArgumentError
from .vllm_prepared import Prepared
from .vllm_prepared import require

# 256 lanes (16 zmm accumulators) for the passes with one accumulator, so
# that enough independent adds are in flight. 16 lanes for the passes with
# two vector accumulators inside a `while`: a workaround for how the backend
# lowers wider ones.
_CHUNK = 256
_PAIR_CHUNK = 16


def topk_topp_body(
    logits: Tensor,
    k: Tensor,
    p: Tensor,
    bad: Tensor,
    ws: Tensor,
    cmx: Tensor,
    emx: Tensor,
) -> None:
    """``logits [workers, per, vocab]``: worker w masks rows ``[w, :]`` one by
    one, with ``ws[w]`` (exp per logit), ``cmx[w]`` (largest logit per chunk)
    and ``emx[w]`` (largest exp per chunk) as its workspace. vocab is a
    multiple of both block sizes. A row with a NaN or +inf stays as it is,
    with ``bad[w, r]`` 1 (else 0)."""
    workers, per, vocab = logits.shape
    # The batch (workers, rows per worker) is a runtime size; the vocab and
    # the workspace's widths are fixed (one compile per vocab).
    vocab = hl.specialize(vocab)
    hl.specialize(ws.size(1))
    hl.specialize(cmx.size(1))
    hl.specialize(emx.size(1))
    blk = hl.register_block_size(vocab)
    pair = hl.register_block_size(vocab)
    for w in hl.grid(workers):
        for it in hl.tile(per, block_size=1):
            r = it.begin
            kr = k[w, r]
            pr = p[w, r]
            mx = hl.full([blk], float("-inf"), dtype=torch.float32)
            mn = hl.full([blk], float("inf"), dtype=torch.float32)
            for v in hl.tile(vocab, block_size=blk):
                x = logits[w, r, v]
                cmx[w, v.id] = x.amax()
                mx = torch.maximum(mx, x)
                mn = torch.minimum(mn, torch.where(x > float("-inf"), x, float("inf")))
            top = mx.amax()
            # torch.maximum keeps a NaN: a row with a NaN or +inf has top NaN
            # or +inf; it skips the masks (k and p as if off).
            is_bad = (top != top) | (top == float("inf"))
            bad[w, r] = is_bad.to(torch.int32)
            kr = torch.where(is_bad, vocab, kr)
            pr = torch.where(is_bad, 1.0, pr)
            lo = torch.minimum(mn.amin(), top)
            tk = lo
            if kr < vocab:
                # c(t) = #{x >= t}: c(lo) >= k while searching; a pass counts
                # only the chunks whose largest logit reaches the midpoint.
                # If k ties at the largest logit, lo ends just below it.
                # Rows with at most k finite logits (grammar masks) keep them.
                c_lo = hl.zeros([], dtype=torch.int64)
                for v in hl.tile(vocab, block_size=blk):
                    c_lo = c_lo + (logits[w, r, v] >= lo).to(torch.int64).sum()
                hi = top
                go = c_lo > kr
                while go:
                    # lo/2 + hi/2 if hi - lo overflows
                    mid = torch.where(
                        hi - lo < float("inf"),
                        lo + (hi - lo) * 0.5,
                        lo * 0.5 + hi * 0.5,
                    )
                    c = hl.zeros([], dtype=torch.int64)
                    for v in hl.tile(vocab, block_size=blk):
                        if cmx[w, v.id] >= mid:
                            c = c + (logits[w, r, v] >= mid).to(torch.int64).sum()
                    up = c >= kr
                    lo = torch.where(up, mid, lo)
                    hi = torch.where(up, hi, mid)
                    c_lo = torch.where(up, c, c_lo)
                    nxt = torch.where(
                        hi - lo < float("inf"),
                        lo + (hi - lo) * 0.5,
                        lo * 0.5 + hi * 0.5,
                    )
                    go = (c_lo > kr) & (nxt > lo) & (nxt < hi)
                tk = lo
            if pr < 1.0:
                zs = hl.zeros([blk], dtype=torch.float32)
                for v in hl.tile(vocab, block_size=blk):
                    x = logits[w, r, v]
                    e = torch.where(x >= tk, torch.exp(x - top), 0.0)
                    ws[w, v] = e
                    emx[w, v.id] = e.amax()
                    zs = zs + e
                g_lo = zs.sum()
                target = pr * g_lo
                elo = hl.zeros([], dtype=torch.float32)
                ehi = hl.zeros([], dtype=torch.float32) + 1.0
                n_hi = hl.zeros([], dtype=torch.int64)
                n_lo = hl.zeros([], dtype=torch.int64)
                for v in hl.tile(vocab, block_size=blk):
                    if emx[w, v.id] > elo:
                        n_lo = n_lo + (ws[w, v] > elo).to(torch.int64).sum()
                # g(t) = mass of e > t: g(elo) >= target > g(ehi);
                # n = #{e > t}. Stop with one value in (elo, ehi]. After a
                # top-k, a pass reads only the chunks with an e above the
                # midpoint; else all, with 16-lane accumulators.
                pgo = n_lo - n_hi > 1
                if kr < vocab:
                    while pgo:
                        mid = elo + (ehi - elo) * 0.5
                        g = hl.zeros([], dtype=torch.float32)
                        n = hl.zeros([], dtype=torch.int64)
                        for v in hl.tile(vocab, block_size=blk):
                            if emx[w, v.id] > mid:
                                e = ws[w, v]
                                hit = e > mid
                                g = g + torch.where(hit, e, 0.0).sum()
                                n = n + hit.to(torch.int64).sum()
                        up = g >= target
                        g_lo = torch.where(up, g, g_lo)
                        elo = torch.where(up, mid, elo)
                        n_lo = torch.where(up, n, n_lo)
                        ehi = torch.where(up, ehi, mid)
                        n_hi = torch.where(up, n_hi, n)
                        nxt = elo + (ehi - elo) * 0.5
                        pgo = (n_lo - n_hi > 1) & (nxt > elo) & (nxt < ehi)
                else:
                    while pgo:
                        mid = elo + (ehi - elo) * 0.5
                        gm = hl.zeros([pair], dtype=torch.float32)
                        nm = hl.zeros([pair], dtype=torch.int32)
                        for v in hl.tile(vocab, block_size=pair):
                            e = ws[w, v]
                            hit = e > mid
                            gm = gm + torch.where(hit, e, 0.0)
                            nm = nm + hit.to(torch.int32)
                        g = gm.sum()
                        up = g >= target
                        n = nm.sum()
                        g_lo = torch.where(up, g, g_lo)
                        elo = torch.where(up, mid, elo)
                        n_lo = torch.where(up, n, n_lo)
                        ehi = torch.where(up, ehi, mid)
                        n_hi = torch.where(up, n_hi, n)
                        nxt = elo + (ehi - elo) * 0.5
                        pgo = (n_lo - n_hi > 1) & (nxt > elo) & (nxt < ehi)
                # (elo, ehi] holds one value; if a tie, all of it equals ehi.
                # A cumulative sum in ascending order drops n_drop logits of
                # it, never all: keep the first m - n_drop by position, as
                # vLLM's kernel does.
                m = n_lo - n_hi
                n_drop = torch.minimum(
                    torch.floor((g_lo - target) / ehi), (m - 1).to(torch.float32)
                )
                if (m > 1) & (n_drop >= 1.0):
                    n_keep = m - n_drop.to(torch.int64)
                    seen = hl.zeros([], dtype=torch.int64)
                    for u in hl.tile(vocab, block_size=pair):
                        et = ws[w, u]
                        xt = logits[w, r, u]
                        tie = (et > elo) & (et <= ehi)
                        cnt = tie.to(torch.int64).sum()
                        before = (u.index[None, :] < u.index[:, None]) & tie[None, :]
                        pos = before.to(torch.int64).sum(dim=1)
                        keep = (et > ehi) | (tie & (pos + seen < n_keep))
                        logits[w, r, u] = torch.where(keep, xt, float("-inf"))
                        seen = seen + cnt
                else:
                    for v in hl.tile(vocab, block_size=blk):
                        x = logits[w, r, v]
                        logits[w, r, v] = torch.where(ws[w, v] > elo, x, float("-inf"))
            else:
                for v in hl.tile(vocab, block_size=blk):
                    x = logits[w, r, v]
                    logits[w, r, v] = torch.where(x < tk, float("-inf"), x)


def _chunk(vocab: int) -> int:
    """The largest power of 2 up to ``_CHUNK`` that divides ``vocab`` (the
    kernel's tiles divide the row)."""
    return min(_CHUNK, vocab & -vocab)


@functools.cache
def _kernel(chunk: int) -> helion.Kernel:
    return helion.kernel(
        topk_topp_body,
        backend="mlir",
        static_shapes=False,
        config=helion.Config(block_sizes=[chunk, min(_PAIR_CHUNK, chunk)]),
    )


# Entries per vocab, with their workspaces ([workers, vocab] f32, grown to
# the next power of 2 workers): the batch is a runtime size, so a new batch
# size compiles nothing.
_ENTRIES = Prepared(max_entries=16)


def _workspace(vocab: int):
    chunks = vocab // _chunk(vocab)

    def make(workers: int) -> tuple[Tensor, ...]:
        return (
            torch.empty(workers, vocab),
            torch.empty(workers, chunks),
            torch.empty(workers, chunks),
        )

    return make


def _entry(vocab: int, one_worker: bool):
    """The entry of a vocab: one compile for any batch, and one for calls of
    a single worker (one row, or one row left over) with that count static,
    so that the single-worker path compiles for exactly one worker."""
    key = (vocab, one_worker)
    entry = _ENTRIES.get(key)
    if entry is not None:
        return entry
    make = _workspace(vocab)
    # Batch shape of the priming call: [workers, PRIME_ROWS] rows, a
    # first call of one worker or one row could fix that size; one worker:
    # that count is static in this compile (marked).
    pw = 1 if one_worker else PRIME_ROWS
    prime = (
        torch.full([pw, PRIME_ROWS, vocab], -math.inf),
        torch.ones(pw, PRIME_ROWS, dtype=torch.int32),
        torch.ones(pw, PRIME_ROWS),
        torch.empty(pw, PRIME_ROWS, dtype=torch.int32),
        *make(pw),
    )
    if one_worker:
        for t in prime:
            torch._dynamo.mark_static(t, 0)
    return _ENTRIES.prepare(key, _kernel(_chunk(vocab)), prime, make=make)


def _run(logits: Tensor, k: Tensor, p: Tensor) -> list[int]:
    """Masks contiguous ``logits [rows, vocab]`` (vocab a multiple of 16)
    with int32 ``k`` and f32 ``p`` ``[rows]``: ``workers`` rows at a time in
    parallel (one per OpenMP thread), each worker taking ``per`` consecutive
    rows; the rows left over in a second call. Returns the rows with a NaN
    or +inf, which stay unmasked."""
    rows, vocab = logits.shape
    workers = min(rows, omp_threads())
    per = rows // workers
    main = workers * per
    bad = _run_block(logits[:main], k[:main], p[:main], workers, per)
    if main < rows:
        bad += [
            main + r
            for r in _run_block(logits[main:], k[main:], p[main:], rows - main, 1)
        ]
    return bad


def _run_block(
    logits: Tensor, k: Tensor, p: Tensor, workers: int, per: int
) -> list[int]:
    vocab = logits.shape[1]
    entry = _entry(vocab, workers == 1)
    args = (
        logits.view(workers, per, vocab),
        k.view(workers, per),
        p.view(workers, per),
    )
    bad = torch.empty(workers, per, dtype=torch.int32)
    entry.call_rows(workers, *args, bad, run=True)
    return bad.flatten().nonzero().flatten().tolist() if bad.numpy().any() else []


def apply_top_k_top_p(
    logits: Tensor,
    k: Tensor | None,
    p: Tensor | None,
    mask_value: float = float("-inf"),
    has_topp_only_rows: bool = True,
) -> Tensor:
    """vLLM's ``apply_top_k_top_p_triton(logits, k, p, mask_value,
    has_topp_only_rows)``: masks f32 ``logits [batch, vocab]`` in place with
    ``k [batch]`` (int, or None) and ``p [batch]`` (float, or None) and
    returns it. As vLLM's, a ``logits`` whose last dim isn't contiguous is
    masked in a contiguous copy, which is returned; rows with a stride are
    masked in place. k < 1 acts as 1; p <= 0 keeps one logit. Only
    ``mask_value`` -inf is supported; ``has_topp_only_rows`` only selects a
    CUDA path in vLLM and is ignored. A row with a NaN or +inf raises
    ValueError, after the other rows are masked."""
    op = "apply_top_k_top_p"
    require(
        isinstance(logits, Tensor) and logits.device.type == "cpu",
        op,
        "logits must be a CPU tensor",
    )
    require(
        logits.dtype == torch.float32, op, f"logits must be float32, not {logits.dtype}"
    )
    require(logits.dim() == 2, op, f"logits {tuple(logits.shape)}: [batch, vocab]")
    require(
        mask_value == float("-inf"),
        op,
        f"mask_value {mask_value}: only -inf is supported",
    )
    rows, vocab = logits.shape
    for name, t in (("k", k), ("p", p)):
        if t is not None:
            require(
                isinstance(t, Tensor) and t.device.type == "cpu",
                op,
                f"{name} must be a CPU tensor",
            )
            require(tuple(t.shape) == (rows,), op, f"{name} {tuple(t.shape)}: [{rows}]")
    require(
        k is None or not k.dtype.is_floating_point,
        op,
        f"k must be an integer tensor, not {k.dtype if k is not None else ''}",
    )
    require(
        p is None or p.dtype.is_floating_point,
        op,
        f"p must be a float tensor, not {p.dtype if p is not None else ''}",
    )
    if rows == 0 or vocab == 0 or (k is None and p is None):
        return logits
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    # Rows padded with -inf to a multiple of 16 logits (-inf is never kept
    # over a finite logit and adds no mass).
    width = -(-vocab // 16) * 16
    if k is None:
        k32 = torch.full([rows], width, dtype=torch.int32)
    elif width == vocab:  # k >= vocab is off in the kernel
        k32 = k.clamp(1, vocab).to(torch.int32).contiguous()
    else:
        k32 = (
            torch.where(k >= vocab, width, k.clamp(min=1)).to(torch.int32).contiguous()
        )
    p32 = (
        torch.ones([rows], dtype=torch.float32)
        if p is None
        else p.to(torch.float32).contiguous()
    )
    if width == vocab and logits.is_contiguous():
        bad = _run(logits, k32, p32)
    else:  # a copy, padded or contiguous, then back into the rows
        work = torch.full([rows, width], float("-inf"))
        work[:, :vocab] = logits
        bad = _run(work, k32, p32)
        logits.copy_(work[:, :vocab])
    if bad:
        raise ArgumentError(
            f"{op}: logits rows {bad[:8]} hold NaN or +inf; they stay unmasked"
        )
    return logits
