"""Sampling ops of vLLM's model runner as Helion MLIR CPU kernels (four):
- ``softcap``: Gemma-2's final logit softcap, ``tanh(logits / cap) * cap``
  (``model_executor/layers/logits_processor.py``);
- ``topk_indices``: ``torch.topk(logits, k, dim=-1)`` over the vocab, values
  and indices, as the logprobs path calls it (``v1/worker/gpu/sample/logprob.py``);
- ``bincount``: the penalties' prompt-token bit mask and output-token counts
  per request state (``v1/worker/gpu/sample/penalties.py:bincount``);
- ``expand_idx_mapping``: per request, its logits rows' state index and
  local position (``v1/worker/gpu/input_batch.py:expand_idx_mapping``).
"""

from __future__ import annotations

import helion
import helion.language as hl
import torch
from torch import Tensor

from .kernels import below
from .kernels import first_max
from .kernels import omp_threads
from .vllm_prepared import IndexRangeError
from .vllm_prepared import Prepared
from .vllm_prepared import RowFlags
from .vllm_prepared import check_index_range
from .vllm_prepared import raise_flagged
from .vllm_prepared import require

_PREPARED = Prepared()
_FLAGS = RowFlags()
_INDEX_DTYPES = (torch.int32, torch.int64)


def _call(kernel: helion.Kernel, key: tuple, args: tuple, varying: int) -> None:
    """``kernel(*args)`` through the native prepared call of ``key`` (the
    first ``varying`` arguments vary, the rest stay)."""
    entry = _PREPARED.get(key)
    if entry is None:
        _PREPARED.run(key, kernel, args[:varying], args[varying:])
    else:
        entry.run(*args[:varying])


def _cpu_tensor(op: str, name: str, t: object) -> None:
    require(
        isinstance(t, Tensor) and t.device.type == "cpu",
        op,
        f"{name} must be a CPU tensor",
    )


# Final logit softcap.


def _softcap_body(
    x: Tensor, out: Tensor, cap: hl.constexpr, scale: hl.constexpr
) -> None:
    rows, vocab = x.shape
    for r, v in hl.tile([rows, vocab]):
        y = x[r, v].to(torch.float32)
        out[r, v] = (torch.tanh(y / cap) * cap * scale).to(out.dtype)


_SOFTCAP: dict[tuple, helion.Kernel] = {}


def softcap(logits: Tensor, cap: float, scale: float = 1.0) -> Tensor:
    """``tanh(logits / cap) * cap * scale`` in f32, in the logits' dtype, as
    a new tensor (as vLLM's eager ops return one; ``scale`` is the
    LogitsProcessor's, 1.0 for Gemma-2)."""
    op = "softcap"
    _cpu_tensor(op, "logits", logits)
    require(
        logits.dtype in (torch.float32, torch.bfloat16, torch.float16),
        op,
        f"dtype {logits.dtype}",
    )
    require(logits.dim() == 2, op, "logits: [rows, vocab]")
    x = logits.contiguous()
    out = torch.empty_like(x)
    rows, vocab = x.shape
    if x.numel() == 0:
        return out
    # One row and 4096 logits per tile: few rows (decode), so the vocab
    # gives the threads work.
    key = ("softcap", float(cap), float(scale))
    kernel = _SOFTCAP.get(key)
    if kernel is None:
        kernel = _SOFTCAP[key] = helion.kernel(
            _softcap_body,
            backend="mlir",
            static_shapes=True,
            config=helion.Config(block_sizes=[1, 4096]),
        )
    _call(kernel, (*key, x.dtype, x.shape), (x, out, float(cap), float(scale)), 2)
    return out


# Per-row top-k indices over the vocab.


def _topk_body(x: Tensor, cmx: Tensor, idx: Tensor) -> None:
    """Row r's k largest logits, largest first, ties by position (NaN counts
    as +inf), as indices into ``idx [rows, k]``. The first pass keeps every
    chunk's largest logit in ``cmx``; each of the k steps then takes the
    largest key below the previous one, reading only the chunks whose
    largest logit can beat the best found so far."""
    rows, vocab = x.shape
    kk = idx.size(1)
    blk = hl.register_block_size(vocab)
    for r in hl.grid(rows):
        for v in hl.tile(vocab, block_size=blk):
            y = x[r, v]
            y = torch.where(y != y, float("inf"), y)
            # the lanes of a partial last tile past the vocab never count
            cmx[r, v.id] = torch.where(v.index < vocab, y, float("-inf")).amax()
        pv = hl.zeros([], dtype=torch.float32) + float("inf")
        pi = hl.zeros([], dtype=torch.int64) - 1
        for j in hl.tile(kk, block_size=1):
            bv = hl.zeros([], dtype=torch.float32) + float("-inf")
            bi = hl.zeros([], dtype=torch.int64) + vocab
            for v in hl.tile(vocab, block_size=blk):
                if (cmx[r, v.id] > bv) | (bi >= vocab):
                    y = x[r, v]
                    y = torch.where(y != y, float("inf"), y)
                    ii = v.index.to(torch.int64)
                    # the lanes of a partial last tile past the vocab never count
                    cand = below(y, ii, pv, pi) & (ii < vocab)
                    m, i_m = first_max(y, ii, mask=cand, nan_wins=False, sentinel=vocab)
                    better = (i_m < vocab) & ((m > bv) | ((m == bv) & (i_m < bi)))
                    bv = torch.where(better, m, bv)
                    bi = torch.where(better, i_m, bi)
            idx[r, j.begin] = bi
            pv = bv
            pi = bi


_TOPK: dict[int, helion.Kernel] = {}


def _chunk(vocab: int) -> int:
    """Tiles of 256 logits, fewer for a small vocab; a vocab that isn't a
    multiple takes a partial last tile."""
    return min(256, 1 << max(0, vocab - 1).bit_length())


def topk_indices(logits: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """``torch.topk(logits, k, dim=-1)`` for f32 ``logits [rows, vocab]``:
    (values, int64 indices), largest first. Ties go by position (lowest
    first); NaN counts as larger than everything, +inf ties with it by
    position."""
    op = "topk_indices"
    _cpu_tensor(op, "logits", logits)
    require(
        logits.dtype == torch.float32, op, f"logits must be float32, not {logits.dtype}"
    )
    require(logits.dim() == 2, op, "logits: [rows, vocab]")
    rows, vocab = logits.shape
    require(0 <= k <= vocab, op, f"k {k} not in [0, {vocab}]")
    x = logits.contiguous()
    idx = torch.empty([rows, k], dtype=torch.int64)
    if rows == 0 or k == 0:
        return x.new_empty([rows, k]), idx
    blk = _chunk(vocab)
    kernel = _TOPK.get(blk)
    if kernel is None:
        kernel = _TOPK[blk] = helion.kernel(
            _topk_body,
            backend="mlir",
            static_shapes=True,
            config=helion.Config(block_sizes=[blk]),
        )
    cmx = torch.empty([rows, -(-vocab // blk)])
    _call(kernel, ("topk", blk, x.shape, k), (x, cmx, idx), 3)
    return x.gather(1, idx), idx


# The penalties' token histogram.


def _bincount_body(
    rows: Tensor,
    all_token_ids: Tensor,
    prompt_len: Tensor,
    prefill_len: Tensor,
    mask_rows: Tensor,
    count_rows: Tensor,
    bad: Tensor,
) -> None:
    """Request t (state row ``rows[t]``) gets its prompt tokens' bits in
    ``mask_rows[t]`` (32 tokens per int32) and its output tokens' counts
    (positions prompt_len .. prefill_len) in ``count_rows[t]``; the caller
    copies them into the state rows. Grid step t owns row t, so no atomics
    and the steps run in parallel; tokens go one at a time (a tile could
    hold one token twice); tokens outside [0, vocab) are skipped. A state
    row or length out of range sets ``bad[t]`` and is skipped."""
    num_reqs, vocab = count_rows.shape
    words = mask_rows.size(1)
    states = min(all_token_ids.size(0), prompt_len.size(0), prefill_len.size(0))
    length = all_token_ids.size(1)
    for t in hl.grid(num_reqs):
        for c in hl.tile(vocab):
            count_rows[t, c] = hl.zeros([c], dtype=torch.int32)
        for c in hl.tile(words):
            mask_rows[t, c] = hl.zeros([c], dtype=torch.int32)
        s = rows[t]
        inside = (s >= 0) & (s < states)
        s = torch.where(inside, s, 0)
        n_prompt = prompt_len[s]
        n_prefill = prefill_len[s]
        ok = inside & (n_prompt >= 0) & (n_prompt <= length) & (n_prefill >= 0)
        ok = ok & (n_prefill <= length)
        bad[t] = torch.where(ok, 0, 1).to(torch.int32)
        if ok:
            for j in hl.tile(0, n_prompt, block_size=1):
                tok = all_token_ids[s, j.begin]
                if (tok >= 0) & (tok < vocab):
                    word = tok // 32
                    mask_rows[t, word] = mask_rows[t, word] | (
                        torch.ones_like(tok) << (tok % 32)
                    )
            for j in hl.tile(n_prompt, n_prefill, block_size=1):
                tok = all_token_ids[s, j.begin]
                if (tok >= 0) & (tok < vocab):
                    count_rows[t, tok] = count_rows[t, tok] + 1


_BINCOUNT: dict[int, helion.Kernel] = {}

# The scatter's token updates against the rows path's work, in token
# updates: clearing this many counts of a state row on one thread costs
# about one update (a dependent read-modify-write at a column of its own),
# and the rows path's fixed work (its row buffers, their copy into the
# states, a parallel region) about this many updates.
_CLEARS_PER_TOKEN = 16
_ROWS_FIXED_TOKENS = 8192


def _scatter_wins(tokens: int, requests: int, vocab: int, threads: int) -> bool:
    """Whether one thread writing all ``tokens`` into the cleared state rows
    (vLLM's split, ``bincount_scatter``) takes no longer than a row per
    request on a thread of its own (``bincount``'s rows path). The rows path
    spreads the token updates over min(requests, threads) threads, but each
    of its threads first clears its requests' rows, ``vocab`` counts each,
    one after the other, and it has fixed work of its own."""
    workers = min(requests, threads)
    saved = tokens - tokens / workers  # updates taken off the one thread
    rows_work = _ROWS_FIXED_TOKENS + vocab * -(-requests // threads) / _CLEARS_PER_TOKEN
    return saved <= rows_work


def _bincount_args(
    op: str,
    expanded_idx_mapping: Tensor,
    all_token_ids: Tensor,
    prompt_len: Tensor,
    prefill_len: Tensor,
    prompt_bin_mask: Tensor,
    output_bin_counts: Tensor,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """The int64 state rows, int32 lengths and the token total, after the
    checks of everything but the indices' values (the kernels check those:
    the kernels flag them per request). Cheap: this runs on every call."""
    # The contract's cheap part here; anything else wrong fails in the
    # conversions below or is refused by the native call's own checks
    # (dtypes, sizes, strides), and _bincount_refuse names it.
    try:
        if not (
            prompt_bin_mask.dtype
            == output_bin_counts.dtype
            == all_token_ids.dtype
            == torch.int32
            and expanded_idx_mapping.dim() == 1
            and prompt_bin_mask.shape[1] * 32 >= output_bin_counts.shape[1]
        ):
            raise TypeError
        idx = expanded_idx_mapping.to(torch.int64).contiguous()
        pl = prompt_len.to(torch.int32).contiguous()
        fl = prefill_len.to(torch.int32).contiguous()
        # The state rows and lengths are checked in the kernels (flags per
        # request, read once after the call); here only their total for the
        # path, from numpy: torch's indexing costs more per call. A negative
        # row wraps here and is flagged there; one past the end raises here.
        try:
            selected_fl = fl.numpy()[idx.numpy()]
        except IndexError:
            check_index_range("expanded_idx_mapping", idx, fl.shape[0], op)
            raise
    except IndexRangeError:
        raise
    except (AttributeError, TypeError, RuntimeError, IndexError, ValueError):
        _bincount_refuse(
            op,
            expanded_idx_mapping,
            all_token_ids,
            prompt_len,
            prefill_len,
            prompt_bin_mask,
            output_bin_counts,
        )
        raise
    return idx, pl, fl, int(selected_fl.sum())


def _bincount_refuse(
    op: str,
    expanded_idx_mapping: Tensor,
    all_token_ids: Tensor,
    prompt_len: Tensor,
    prefill_len: Tensor,
    prompt_bin_mask: Tensor,
    output_bin_counts: Tensor,
) -> None:
    """Raise ArgumentError for what ``_bincount_args`` refused."""
    tensors = (
        expanded_idx_mapping,
        all_token_ids,
        prompt_len,
        prefill_len,
        prompt_bin_mask,
        output_bin_counts,
    )
    require(all(isinstance(t, Tensor) and t.is_cpu for t in tensors), op, "CPU tensors")
    require(
        prompt_bin_mask.dtype
        == output_bin_counts.dtype
        == all_token_ids.dtype
        == torch.int32,
        op,
        "all_token_ids, prompt_bin_mask and output_bin_counts must be int32",
    )
    require(
        expanded_idx_mapping.dtype in _INDEX_DTYPES
        and prompt_len.dtype in _INDEX_DTYPES
        and prefill_len.dtype in _INDEX_DTYPES,
        op,
        "expanded_idx_mapping, prompt_len and prefill_len must be integer tensors",
    )
    require(
        all_token_ids.dim() == prompt_bin_mask.dim() == output_bin_counts.dim() == 2
        and prompt_len.dim() == prefill_len.dim() == expanded_idx_mapping.dim() == 1,
        op,
        "all_token_ids, prompt_bin_mask, output_bin_counts [states, n]; "
        "the lengths [states]; expanded_idx_mapping [requests]",
    )
    require(
        prompt_bin_mask.is_contiguous()
        and output_bin_counts.is_contiguous()
        and all_token_ids.is_contiguous(),
        op,
        "tensors must be contiguous",
    )
    vocab, words = output_bin_counts.shape[1], prompt_bin_mask.shape[1]
    require(
        words * 32 >= vocab, op, f"prompt_bin_mask has {words} words for {vocab} tokens"
    )


def bincount(
    expanded_idx_mapping: Tensor,
    all_token_ids: Tensor,
    prompt_len: Tensor,
    prefill_len: Tensor,
    prompt_bin_mask: Tensor,
    output_bin_counts: Tensor,
    max_prefill_len: int,
) -> None:
    """vLLM's ``penalties.bincount``: fills ``prompt_bin_mask`` and
    ``output_bin_counts`` (int32) in place for the request states in
    ``expanded_idx_mapping``. The state rows must be distinct (as vLLM's
    callers pass them). Tokens outside [0, vocab) are skipped; state rows
    outside the state tensors, and lengths outside ``all_token_ids``' rows,
    raise IndexRangeError. ``max_prefill_len`` is accepted for vLLM's
    interface and not needed."""
    n = expanded_idx_mapping.numel() if isinstance(expanded_idx_mapping, Tensor) else 0
    if n == 0:
        return
    idx, pl, fl, tokens = _bincount_args(
        "bincount",
        expanded_idx_mapping,
        all_token_ids,
        prompt_len,
        prefill_len,
        prompt_bin_mask,
        output_bin_counts,
    )
    vocab, words = output_bin_counts.shape[1], prompt_bin_mask.shape[1]
    if _scatter_wins(tokens, n, vocab, omp_threads()):
        _bincount_scatter_checked(
            idx, all_token_ids, pl, fl, prompt_bin_mask, output_bin_counts
        )
        return
    kernel = _BINCOUNT.get(0)
    if kernel is None:
        # 1024 columns per tile for clearing a row.
        kernel = _BINCOUNT[0] = helion.kernel(
            _bincount_body,
            backend="mlir",
            static_shapes=True,
            config=helion.Config(block_sizes=[1024, 1024]),
        )
    mask_rows = torch.empty([n, words], dtype=torch.int32)
    count_rows = torch.empty([n, vocab], dtype=torch.int32)
    bad, flags = _FLAGS.get(n)
    args = (idx, all_token_ids, pl, fl, mask_rows, count_rows, bad)
    _call(
        kernel,
        (
            "bincount",
            idx.shape,
            all_token_ids.shape,
            pl.shape,
            fl.shape,
            count_rows.shape,
            mask_rows.shape,
        ),
        args,
        7,
    )
    raise_flagged(flags, "bincount", "state row or length")
    # As vLLM's index_fill_ of the rows, then its kernel's writes (torch
    # checks idx against the state tensors' rows).
    try:
        prompt_bin_mask.index_copy_(0, idx, mask_rows)
        output_bin_counts.index_copy_(0, idx, count_rows)
    except IndexError as e:
        raise IndexRangeError(f"bincount: {e}") from None


def _bincount_scatter_body(
    idx_mapping: Tensor,
    all_token_ids: Tensor,
    prompt_len: Tensor,
    prefill_len: Tensor,
    prompt_bin_mask: Tensor,
    output_bin_counts: Tensor,
    bad: Tensor,
    vocab: hl.constexpr,
    words: hl.constexpr,
) -> None:
    """The token writes of ``_bincount_body`` straight into the state rows,
    whose rows the caller cleared: flat views of [states, words] and
    [states, vocab], one index per access; ``bad`` as there."""
    num_reqs = idx_mapping.size(0)
    states = min(
        all_token_ids.size(0),
        prompt_len.size(0),
        prefill_len.size(0),
        prompt_bin_mask.size(0) // words,
        output_bin_counts.size(0) // vocab,
    )
    length = all_token_ids.size(1)
    for t in hl.grid(num_reqs):
        s = idx_mapping[t]
        inside = (s >= 0) & (s < states)
        s = torch.where(inside, s, 0)
        n_prompt = prompt_len[s]
        n_prefill = prefill_len[s]
        ok = inside & (n_prompt >= 0) & (n_prompt <= length) & (n_prefill >= 0)
        ok = ok & (n_prefill <= length)
        bad[t] = torch.where(ok, 0, 1).to(torch.int32)
        if ok:
            for j in hl.tile(0, n_prompt, block_size=1):
                tok = all_token_ids[s, j.begin]
                if (tok >= 0) & (tok < vocab):
                    at = s * words + tok // 32
                    prompt_bin_mask[at] = prompt_bin_mask[at] | (
                        torch.ones_like(tok) << (tok % 32)
                    )
            for j in hl.tile(n_prompt, n_prefill, block_size=1):
                tok = all_token_ids[s, j.begin]
                if (tok >= 0) & (tok < vocab):
                    at = s * vocab + tok
                    output_bin_counts[at] = output_bin_counts[at] + 1


def bincount_scatter(
    expanded_idx_mapping: Tensor,
    all_token_ids: Tensor,
    prompt_len: Tensor,
    prefill_len: Tensor,
    prompt_bin_mask: Tensor,
    output_bin_counts: Tensor,
    max_prefill_len: int,
) -> None:
    """``bincount`` as vLLM splits it: ``index_fill_`` clears the state rows,
    then the kernel writes the tokens into them (one thread)."""
    n = expanded_idx_mapping.numel() if isinstance(expanded_idx_mapping, Tensor) else 0
    if n == 0:
        return
    idx, pl, fl, _ = _bincount_args(
        "bincount_scatter",
        expanded_idx_mapping,
        all_token_ids,
        prompt_len,
        prefill_len,
        prompt_bin_mask,
        output_bin_counts,
    )
    _bincount_scatter_checked(
        idx, all_token_ids, pl, fl, prompt_bin_mask, output_bin_counts
    )


def _bincount_scatter_checked(
    idx: Tensor,
    all_token_ids: Tensor,
    pl: Tensor,
    fl: Tensor,
    prompt_bin_mask: Tensor,
    output_bin_counts: Tensor,
) -> None:
    """``bincount_scatter`` on checked int64 ``idx`` and int32 lengths
    (``_bincount_args``)."""
    try:  # torch checks idx against the state tensors' rows
        prompt_bin_mask.index_fill_(0, idx, 0)
        output_bin_counts.index_fill_(0, idx, 0)
    except IndexError as e:
        raise IndexRangeError(f"bincount: {e}") from None
    vocab, words = output_bin_counts.shape[1], prompt_bin_mask.shape[1]
    kernel = _BINCOUNT.get(1)
    if kernel is None:
        kernel = _BINCOUNT[1] = helion.kernel(
            _bincount_scatter_body,
            backend="mlir",
            static_shapes=True,
            config=helion.Config(block_sizes=[]),
        )
    bad, flags = _FLAGS.get(idx.shape[0])
    args = (
        idx,
        all_token_ids,
        pl,
        fl,
        prompt_bin_mask.view(-1),
        output_bin_counts.view(-1),
        bad,
        vocab,
        words,
    )
    _call(
        kernel,
        (
            "bincount1",
            idx.shape,
            all_token_ids.shape,
            pl.shape,
            fl.shape,
            output_bin_counts.shape,
            prompt_bin_mask.shape,
        ),
        args,
        7,
    )
    raise_flagged(flags, "bincount", "state row or length")


# Index-mapping expansion.


def _expand_body(
    idx_mapping: Tensor, cu_num_logits: Tensor, expanded: Tensor, local_pos: Tensor
) -> None:
    """Request r's logits rows cu[r] .. cu[r + 1] get its state index and
    their position within the request."""
    num_reqs = idx_mapping.size(0)
    for r in hl.grid(num_reqs):
        start = cu_num_logits[r]
        end = cu_num_logits[r + 1]
        s = idx_mapping[r]
        for j in hl.tile(start, end):
            expanded[j] = s + hl.zeros([j], dtype=expanded.dtype)
            local_pos[j] = (j.index - start).to(torch.int32)


_EXPAND: dict[int, helion.Kernel] = {}


def expand_idx_mapping(
    idx_mapping: Tensor,
    total_num_logits: int,
    cu_num_logits: Tensor,
    max_expand_len: int,
) -> tuple[Tensor, Tensor]:
    """vLLM's ``input_batch.expand_idx_mapping``: (expanded_idx_mapping
    [total_num_logits] in idx_mapping's dtype, expanded_local_pos int32).
    ``cu_num_logits`` values outside [0, total_num_logits] raise
    IndexRangeError."""
    op = "expand_idx_mapping"
    _cpu_tensor(op, "idx_mapping", idx_mapping)
    _cpu_tensor(op, "cu_num_logits", cu_num_logits)
    require(
        idx_mapping.dim() == 1 and cu_num_logits.dim() == 1,
        op,
        "idx_mapping [num_reqs], cu_num_logits [num_reqs + 1]",
    )
    require(
        cu_num_logits.numel() == idx_mapping.numel() + 1,
        op,
        "cu_num_logits: [num_reqs + 1]",
    )
    require(
        not cu_num_logits.dtype.is_floating_point and cu_num_logits.dtype != torch.bool,
        op,
        "cu_num_logits must be an integer tensor",
    )
    expanded = idx_mapping.new_empty(total_num_logits)
    local_pos = torch.empty(total_num_logits, dtype=torch.int32)
    if idx_mapping.numel() == 0 or total_num_logits == 0:
        return expanded, local_pos
    check_index_range("cu_num_logits", cu_num_logits, total_num_logits + 1, op)
    # Tiles of 16 rows: a request has a few (speculative tokens).
    kernel = _EXPAND.get(0)
    if kernel is None:
        kernel = _EXPAND[0] = helion.kernel(
            _expand_body,
            backend="mlir",
            static_shapes=True,
            config=helion.Config(block_sizes=[16]),
        )
    args = (idx_mapping.contiguous(), cu_num_logits.contiguous(), expanded, local_pos)
    _call(
        kernel,
        (
            "expand",
            idx_mapping.dtype,
            idx_mapping.shape,
            cu_num_logits.dtype,
            total_num_logits,
        ),
        args,
        4,
    )
    return expanded, local_pos
