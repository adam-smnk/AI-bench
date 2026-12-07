"""Top-k and top-p masks of f32 logits, in place: vLLM's
``apply_top_k_top_p_triton`` (``vllm/v1/sample/ops/topk_topp_triton.py``)
as a Helion MLIR CPU kernel.

Per row, top-k keeps the logits at least the k-th largest one (ties at it
included, as vLLM's sort-based reference does); then top-p drops, among
those, the logits whose cumulative softmax mass in ascending order (stable:
ties by position) is at most 1 - p, all but the largest. That keeps every
logit whose mass strictly above it is below p, and of a tie at the
boundary, its last ones. The rest become -inf. k >= vocab disables top-k
for a row, p >= 1 top-p.

Both thresholds come from a bisection per row over passes of the row (it
stays in L2 between passes), not from a sort. The first pass also keeps the
largest logit of every chunk of the row, so that a pass skips the chunks
that can't hold a logit above the midpoint:
- top-k on the value, counting logits at least the midpoint, until exactly k
  are, or no float lies between the bracket's ends (then the k-th value has
  ties, which stay);
- top-p on exp(x - max), written once per row to a workspace (0 for logits
  top-k dropped), on which a logit is above another if its exp is: the mass
  and the count above the midpoint, until one value is left between the
  bracket's ends. If that value is a tie, the logits of it that a
  cumulative sum in ascending (stable) order drops go, the first ones by
  position, as with vLLM's sort-based reference (logits from bf16 have
  many ties). Sums are f32 over 256 lanes, so a row whose masses differ in
  the last bits from a sorted cumulative sum may keep a different logit at
  the boundary; vLLM's test allows 3 per row.
Logits must be finite or -inf; rows of only -inf stay as they are. A vocab
that isn't a multiple of 16 is masked in a copy padded with -inf.
"""

from __future__ import annotations

import threading

import helion
import helion.language as hl
import helion_mlir_backend
import torch
from torch import Tensor

from .kernels import omp_threads

# 256 lanes (16 zmm accumulators) for the passes with one accumulator:
# enough independent adds to keep up with L2 reads. 16 lanes for the passes
# with two: with more, a loop with two vector accumulators inside a `while`
# costs 82 us per pass of 128256 logits instead of 7 (backend a085fbe;
# 4.4 us with one accumulator), cause not found.
_CHUNK = 256
_PAIR_CHUNK = 16


def topk_topp_body(
    logits: Tensor, k: Tensor, p: Tensor, ws: Tensor, cmx: Tensor, emx: Tensor
) -> None:
    """``logits [workers, per, vocab]``: worker w masks rows ``[w, :]`` one by
    one, with ``ws[w]`` (exp per logit), ``cmx[w]`` (largest logit per chunk)
    and ``emx[w]`` (largest exp per chunk) as its workspace. vocab is a
    multiple of both block sizes."""
    workers, per, vocab = logits.shape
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
            lo = torch.minimum(mn.amin(), top)
            tk = lo
            if kr < vocab:
                # c(t) = #{x >= t}: c(lo) >= k while searching; a pass counts
                # only the chunks whose largest logit reaches the midpoint.
                # If k ties at the largest logit, lo ends just below it.
                hi = top
                c_lo = hl.zeros([], dtype=torch.int64) + vocab
                go = hl.zeros([], dtype=torch.int64) < 1
                while go:
                    mid = lo + (hi - lo) * 0.5
                    c = hl.zeros([], dtype=torch.int64)
                    for v in hl.tile(vocab, block_size=blk):
                        if cmx[w, v.id] >= mid:
                            c = c + (logits[w, r, v] >= mid).to(torch.int64).sum()
                    up = c >= kr
                    lo = torch.where(up, mid, lo)
                    hi = torch.where(up, hi, mid)
                    c_lo = torch.where(up, c, c_lo)
                    nxt = lo + (hi - lo) * 0.5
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
                # A cumulative sum in ascending order drops the tie's first
                # n_drop logits: drop the first n_drop by position, as a
                # stable sort orders them (vLLM's kernel keeps as many).
                m = n_lo - n_hi
                n_drop = torch.floor((g_lo - target) / ehi)
                if (m > 1) & (n_drop >= 1.0):
                    n_first = n_drop.to(torch.int64)
                    seen = hl.zeros([], dtype=torch.int64)
                    for u in hl.tile(vocab, block_size=pair):
                        et = ws[w, u]
                        xt = logits[w, r, u]
                        tie = (et > elo) & (et <= ehi)
                        cnt = tie.to(torch.int64).sum()
                        before = (u.index[None, :] < u.index[:, None]) & tie[None, :]
                        pos = before.to(torch.int64).sum(dim=1)
                        keep = (et > ehi) | (tie & (pos + seen >= n_first))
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


class _Entry:
    """A shape's kernel, its prepared native call and its workspace, used
    under ``lock``: two threads may call with the same shape."""

    def __init__(self, kernel: helion.Kernel, ws: tuple[Tensor, ...]) -> None:
        self.kernel = kernel
        self.ws = ws
        self.lock = threading.Lock()
        self.call = None
        self.planned = False


_ENTRIES: dict[tuple, _Entry] = {}
_ENTRIES_LOCK = threading.Lock()
_REFUSED = object()


def _entry(workers: int, per: int, vocab: int) -> _Entry:
    # helion.kernel in the key: tests swap it for reference mode and for
    # Helion's own code generation.
    key = (workers, per, vocab, helion.kernel)
    entry = _ENTRIES.get(key)
    if entry is None:
        with _ENTRIES_LOCK:
            entry = _ENTRIES.get(key)
            if entry is None:
                chunk = _chunk(vocab)
                kernel = helion.kernel(
                    topk_topp_body,
                    backend="mlir",
                    static_shapes=True,
                    config=helion.Config(block_sizes=[chunk, min(_PAIR_CHUNK, chunk)]),
                )
                chunks = vocab // chunk
                ws = (torch.empty(workers, vocab), torch.empty(workers, chunks),
                      torch.empty(workers, chunks))
                entry = _ENTRIES[key] = _Entry(kernel, ws)
    return entry


def _run(logits: Tensor, k: Tensor, p: Tensor) -> None:
    """Masks contiguous ``logits [rows, vocab]`` (vocab a multiple of 16)
    with int32 ``k`` and f32 ``p`` ``[rows]``: ``workers`` rows at a time in
    parallel, each worker taking ``per`` consecutive rows; the rows left over
    in a second call."""
    rows, vocab = logits.shape
    workers = min(rows, omp_threads())
    per = rows // workers
    main = workers * per
    _run_block(logits[:main], k[:main], p[:main], workers, per)
    if main < rows:
        _run_block(logits[main:], k[main:], p[main:], rows - main, 1)


def _run_block(logits: Tensor, k: Tensor, p: Tensor, workers: int, per: int) -> None:
    vocab = logits.shape[1]
    entry = _entry(workers, per, vocab)
    args = (logits.view(workers, per, vocab), k.view(workers, per), p.view(workers, per))
    with entry.lock:
        if entry.call is not None and entry.call(logits, k, p) is not _REFUSED:
            return
        entry.kernel(*args, *entry.ws)  # the first call compiles and records the plan
        if not entry.planned:
            entry.planned = True
            everything = (*args, *entry.ws)
            entry.call = helion_mlir_backend.prepared_call(
                entry.kernel.bind(everything),
                everything,
                range(3),
                lambda *v: _REFUSED,
                views=[tuple(logits.shape), tuple(k.shape), tuple(p.shape)],
            )


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def apply_top_k_top_p(logits: Tensor, k: Tensor | None, p: Tensor | None) -> Tensor:
    """vLLM's ``apply_top_k_top_p_triton(logits, k, p)``: masks f32
    ``logits [batch, vocab]`` in place with ``k [batch]`` (int, or None) and
    ``p [batch]`` (float, or None) and returns it; a non-contiguous
    ``logits`` is masked in a contiguous copy, which is returned."""
    _require(isinstance(logits, Tensor) and logits.device.type == "cpu",
             "logits must be a CPU tensor")
    _require(logits.dtype == torch.float32, f"logits must be float32, not {logits.dtype}")
    _require(logits.dim() == 2, f"logits {tuple(logits.shape)}: [batch, vocab]")
    rows, vocab = logits.shape
    for name, t in (("k", k), ("p", p)):
        if t is not None:
            _require(isinstance(t, Tensor) and t.device.type == "cpu", f"{name} must be a CPU tensor")
            _require(tuple(t.shape) == (rows,), f"{name} {tuple(t.shape)}: [{rows}]")
    _require(k is None or not k.dtype.is_floating_point, f"k must be an integer tensor, not {k.dtype if k is not None else ''}")
    _require(p is None or p.dtype.is_floating_point, f"p must be a float tensor, not {p.dtype if p is not None else ''}")
    if rows == 0 or vocab == 0 or (k is None and p is None):
        return logits
    if not logits.is_contiguous():
        logits = logits.contiguous()
    # Rows padded with -inf to a multiple of 16 logits (-inf is never kept
    # over a finite logit and adds no mass), in a copy.
    width = -(-vocab // 16) * 16
    k32 = (torch.full([rows], width, dtype=torch.int32) if k is None
           else torch.where(k >= vocab, width, k).to(torch.int32).contiguous())
    p32 = (torch.ones([rows], dtype=torch.float32) if p is None
           else p.to(torch.float32).contiguous())
    if width == vocab:
        _run(logits, k32, p32)
        return logits
    padded = torch.full([rows, width], float("-inf"))
    padded[:, :vocab] = logits
    _run(padded, k32, p32)
    logits.copy_(padded[:, :vocab])
    return logits
