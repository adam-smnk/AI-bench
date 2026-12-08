"""MLA attention over a token-indexed latent KV cache, with the interface of
vLLM's CPU MLA ops (``vllm._cpu_ops``, from SGLang): ``cpu_mla_decode``,
``cpu_mla_extend`` and ``amx_mla_concat_and_cache``; and the batched matmul MLA's
absorbed projections use, ``bmm_cpu`` (with ``convert_weight_packed``'s VNNI
weights).

The cache is ``[slots, kv_heads, D_k]``; request ``r``'s token ``j`` sits at slot
``req_to_token[req_pool_indices[r], j]``. Values are ``v_buffer``, in MLA the
first ``D_v`` columns of the same rows (a column view of ``k_buffer``; read in
place). One kernel serves both ops: one grid iteration per query token, which
finds its request among the requests' first tokens, attends causally to the
request's cached prefix (and, in extend, to the new tokens' own keys up to its
position) with an online softmax, and writes its output row.
"""

from __future__ import annotations

import functools

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor

from .vllm_paged_attention import check_slots
from .vllm_paged_attention import prepared_run
from .vllm_prepared import ArgumentError
from .vllm_prepared import Prepared
from .vllm_prepared import constant

_RESCALE_THRESHOLD = 8.0  # (written as a literal in the kernels)


def _scores(
    qt: Tensor, keys: Tensor, valid: Tensor, scale: float, logit_cap: float
) -> Tensor:
    s = torch.matmul(qt, keys.to(torch.float32).permute(1, 0)) * scale
    if logit_cap > 0.0:  # a constexpr: Python control flow is fine here
        s = logit_cap * torch.tanh(s * (1.0 / logit_cap))
    return torch.where(valid[None, :], s, -3.4028234663852886e38)


def _mla_attention(
    q: Tensor,
    kb: Tensor,
    vb: Tensor,
    ke: Tensor,
    ve: Tensor,
    req_to_token: Tensor,
    r2t_flat: Tensor,
    rpi: Tensor,
    seq_lens: Tensor,
    q_start: Tensor,
    q_lens: Tensor,
    rows_e: Tensor,
    out: Tensor,
    scale: hl.constexpr,
    logit_cap: hl.constexpr,
    v_col: hl.constexpr,
    ve_col: hl.constexpr,
    block_n: hl.constexpr,
    extend: hl.constexpr,
) -> Tensor:
    """``q`` ``[T, H, Dk]``, ``out`` ``[T, H, Dv]``; request ``r``'s query tokens
    are ``[q_start[r], q_start[r] + q_lens[r])`` (``q_start`` padded to a power of
    two by starts past every token), the last ``q_lens[r]`` of its
    ``seq_lens[r]`` positions. Keys of cached positions come from ``kb`` (values
    from ``vb``'s columns from ``v_col``); with ``extend``, the new tokens' from
    ``ke``/``ve`` rows ``q_start[r]...`` (values from column ``ve_col``).
    ``r2t_flat`` is ``req_to_token`` viewed flat."""
    T, H, Dk = q.shape
    Dv = out.size(2)
    R = q_start.size(0)
    W = req_to_token.size(1)
    hl.specialize(W)
    hl.specialize(H)
    hl.specialize(Dk)
    hl.specialize(Dv)
    hl.specialize(R)
    for t in hl.grid(T):
        # The token's request: the last one starting at or before it.
        starts = q_start[hl.arange(R)]
        r = torch.sum((starts <= t).to(torch.int32)) - 1
        qs = q_start[r]
        local = t - qs
        kvl = seq_lens[r]
        ql = q_lens[r]
        pos = kvl - ql + local
        row = rpi[r]
        qt = q[t, :, :].to(torch.float32)
        top = hl.full([H], -3.4028234663852886e38, dtype=torch.float32)
        total = hl.zeros([H], dtype=torch.float32)
        acc = hl.zeros([H, Dv], dtype=torch.float32)
        # Cached positions: all up to pos (decode), the prefix (extend).
        if extend:
            cached = kvl - ql
        else:
            cached = pos + 1
        # Chunks of block_n positions, indexed by static-size vectors: positions past
        # the end read the last cached position's row and are masked out.
        for j in hl.grid((cached + block_n - 1) // block_n):
            pos_n = j * block_n + hl.arange(block_n)
            # req_to_token's row as a flat gather (Helion's Triton code generation takes
            # no gather with a scalar index next to a vector one).
            slots = r2t_flat[row * W + torch.minimum(pos_n, cached - 1)]
            keys = kb[slots, 0, :]
            values = vb[slots, 0, v_col : v_col + Dv]
            s = _scores(qt, keys, pos_n < cached, scale, logit_cap)
            maxima = torch.amax(s, dim=-1)
            # _RESCALE_THRESHOLD as a literal: a module float is a run-time scalar
            # argument, which keeps the call off the native path.
            if torch.logical_not(torch.amax(maxima - top) <= 8.0):
                new_top = torch.maximum(top, maxima)
                alpha = torch.exp(top - new_top)
                total = total * alpha
                acc = acc * alpha[:, None]
                top = new_top
            p = torch.exp(s - top[:, None])
            total = total + p.sum(-1)
            acc = acc + torch.matmul(p, values.to(torch.float32))
        if extend:
            for je in hl.grid((local + block_n) // block_n):
                pos_e = je * block_n + hl.arange(block_n)
                # Row numbers read from a tensor (rows_e[i] = i): a gather of whole rows.
                # Indexing by qs + pos_e itself lowered to one load per element, fully
                # unrolled, which compiled slowly.
                erows = rows_e[qs + torch.minimum(pos_e, local)]
                keys = ke[erows, 0, :]
                values = ve[erows, 0, ve_col : ve_col + Dv]
                se = _scores(qt, keys, pos_e <= local, scale, logit_cap)
                maxima = torch.amax(se, dim=-1)
                # _RESCALE_THRESHOLD as a literal: a module float is a run-time scalar
                # argument, which keeps the call off the native path.
                if torch.logical_not(torch.amax(maxima - top) <= 8.0):
                    new_top = torch.maximum(top, maxima)
                    alpha = torch.exp(top - new_top)
                    total = total * alpha
                    acc = acc * alpha[:, None]
                    top = new_top
                pe = torch.exp(se - top[:, None])
                total = total + pe.sum(-1)
                acc = acc + torch.matmul(pe, values.to(torch.float32))
        out[t, :, :] = (acc / (total[:, None] + 1.0e-37)).to(out.dtype)
    return out


def _write_latent(kv_c: Tensor, k_pe: Tensor, cache: Tensor, slots: Tensor) -> Tensor:
    """``cache[s] = cat(kv_c[t], k_pe[t])`` for each token ``t``, ``s = slots[t] >= 0``."""
    T, R = kv_c.shape
    P = k_pe.size(1)
    hl.specialize(R)
    hl.specialize(P)
    for t in hl.grid(T):
        s = slots[t]
        if s >= 0:
            cache[s, 0:R] = kv_c[t, :].to(cache.dtype)
            cache[s, R : R + P] = k_pe[t, :].to(cache.dtype)
    return cache


def _bmm(a: Tensor, w: Tensor, out: Tensor, vnni: hl.constexpr) -> Tensor:
    """``out[n] = a[n] @ W[n].T`` for ``a`` ``[N, B, P]`` and ``W`` ``[N, L, P]``: ``w``
    is ``W``, or with ``vnni`` its packed form ``[N, P / 2, L, 2]`` and ``a`` viewed
    ``[N, B, P / 2, 2]`` (AMX's operand layouts)."""
    N = a.size(0)
    B = a.size(1)
    L = out.size(2)
    hl.specialize(L)
    for n in hl.grid(N):
        for tb in hl.tile(B, block_size=32):
            if vnni:
                y = torch.einsum("mcv,cnv->mn", a[n, tb, :, :], w[n, :, :, :])
            else:
                y = torch.einsum(
                    "mk,nk->mn",
                    a[n, tb, :].to(torch.float32),
                    w[n, :, :].to(torch.float32),
                )
            out[n, tb, :] = y.to(out.dtype)
    return out


@functools.cache
def _kernel(name: str, fn) -> helion.Kernel:
    return helion.kernel(fn, backend="mlir", config=helion.Config(block_sizes=[]))


# Prepared native calls per form (batch sizes and token counts make forms; the
# least recently used beyond these are dropped).
_PREPARED = Prepared(max_entries=64)


def _rows(n: int) -> Tensor:
    """``arange(n)`` int64, kept (read-only row numbers for the extend gathers)."""
    return constant(("mla_rows", n), lambda: torch.arange(n, dtype=torch.int64))


_FAR_START = 1 << 62


def _padded_starts(q_start: Tensor) -> Tensor:
    """``q_start`` (int64) padded to a power-of-two length with starts past every
    token: the kernel's request search reads it whole as a static-size vector
    (Helion's Triton code generation pads other sizes and reads past the end)."""
    n = q_start.numel()
    size = 1 << max(0, (n - 1).bit_length())
    starts = q_start.to(torch.int64)
    if size == n:
        return starts.contiguous()
    return torch.cat([starts, starts.new_full((size - n,), _FAR_START)])


def _decode_starts(n: int) -> tuple[Tensor, Tensor]:
    """``(arange(n) padded as by _padded_starts, ones(n))`` int64: decode's query
    starts and lengths."""
    return constant(
        ("mla_decode_starts", n),
        lambda: (_padded_starts(torch.arange(n)), torch.ones(n, dtype=torch.int64)),
    )


def _distinct(*tensors: Tensor) -> list[Tensor]:
    """The tensors, each a separate object (a view of a repeated one): the native call
    path refuses one object passed for two arguments (it may share memory)."""
    seen: set[int] = set()
    out = []
    for t in tensors:
        out.append(t.view(t.shape) if id(t) in seen else t)
        seen.add(id(t))
    return out


def _table(req_to_token: Tensor) -> tuple[Tensor, Tensor]:
    """``req_to_token`` (contiguous) and a flat view of it, for the kernel's gathers."""
    r2t = req_to_token.contiguous()
    return r2t, r2t.view(-1)


def _columns(k: Tensor, v: Tensor) -> tuple[Tensor, int]:
    """``v`` as a tensor and column offset to read values at: ``k`` itself if ``v``
    is a column window of it (MLA's aliasing), else ``v`` (contiguous)."""
    if (
        v.dim() == k.dim()
        and v.shape[:-1] == k.shape[:-1]
        and v.stride() == k.stride()
        and v.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
        and k.is_contiguous()
        and 0 <= v.storage_offset() - k.storage_offset()
        and v.storage_offset() - k.storage_offset() + v.size(-1) <= k.size(-1)
    ):
        return k, v.storage_offset() - k.storage_offset()
    return v.contiguous(), 0


def _check_common(
    query: Tensor, k_buffer: Tensor, v_buffer: Tensor, output: Tensor
) -> None:
    if (
        query.dim() != 3
        or k_buffer.dim() != 3
        or v_buffer.dim() != 3
        or output.dim() != 3
    ):
        raise ArgumentError(
            "query/output must be [T, H, D], k/v buffers [slots, kv_heads, D]"
        )
    if k_buffer.size(1) != 1:
        raise NotImplementedError("only one KV head (MLA)")
    if query.size(2) != k_buffer.size(2) or output.size(2) != v_buffer.size(2):
        raise ArgumentError("head dims of query/k_buffer or output/v_buffer differ")
    if output.shape[:2] != query.shape[:2]:
        raise ArgumentError("output must be [T, H, Dv] for query [T, H, Dk]")
    if (
        query.dtype != k_buffer.dtype
        or v_buffer.dtype != k_buffer.dtype
        or output.dtype != query.dtype
    ):
        raise TypeError("query, buffers and output must share a dtype")


def mla_decode(
    query: Tensor,
    k_buffer: Tensor,
    v_buffer: Tensor,
    output: Tensor,
    key: Tensor | None,
    value: Tensor | None,
    loc: Tensor | None,
    attn_logits: Tensor,
    req_to_token: Tensor,
    req_pool_indices: Tensor,
    seq_lens: Tensor,
    sm_scale: float,
    logit_cap: float,
    is_cross_attn: bool,
    sliding_window_size: int,
    encoder_lens: Tensor | None,
    sinks: Tensor | None,
) -> None:
    """vLLM's ``cpu_mla_decode``: one query token per request, attending to its
    ``seq_lens[r]`` cached positions. ``attn_logits`` (vLLM's split scratch) is
    not used; ``key``/``value``/``loc`` (a cache write) must be ``None``."""
    if key is not None or value is not None or loc is not None:
        raise NotImplementedError("decode with a cache write (key/value/loc)")
    if (
        is_cross_attn
        or sliding_window_size > 0
        or encoder_lens is not None
        or sinks is not None
    ):
        raise NotImplementedError("cross attention, sliding window, sinks")
    _check_common(query, k_buffer, v_buffer, output)
    n = query.size(0)
    if seq_lens.numel() != n or req_pool_indices.numel() != n:
        raise ArgumentError("one query token per request")
    if n == 0:
        return
    starts, ones = _decode_starts(n)
    vb, v_col = _columns(k_buffer, v_buffer)
    out = output if output.is_contiguous() else torch.empty_like(output)
    kb = k_buffer.contiguous()
    args = (
        query,
        *_distinct(kb, vb, kb, vb),
        *_table(req_to_token),
        req_pool_indices,
        seq_lens,
        starts,
        ones,
        _rows(1),
        out,
    )
    prepared_run(
        _PREPARED,
        _kernel("mla", _mla_attention),
        args,
        (
            hl.constexpr(float(sm_scale)),
            hl.constexpr(float(logit_cap)),
            hl.constexpr(v_col),
            hl.constexpr(v_col),
            hl.constexpr(64),
            hl.constexpr(False),
        ),
    )
    if out is not output:
        output.copy_(out)


def mla_extend(
    q_extend: Tensor,
    k_extend: Tensor | None,
    v_extend: Tensor | None,
    o_extend: Tensor,
    k_buffer: Tensor,
    v_buffer: Tensor,
    req_to_token: Tensor,
    req_pool_indices: Tensor,
    seq_lens: Tensor,
    extend_seq_lens: Tensor,
    extend_start_loc: Tensor,
    max_len_extend: int,
    sm_scale: float,
    logit_cap: float,
    is_cross_attn: bool,
    sliding_window_size: int,
    encoder_lens: Tensor | None,
    sinks: Tensor | None,
    tree_mask: Tensor | None = None,
) -> None:
    """vLLM's ``cpu_mla_extend``: request ``r``'s new tokens attend causally to
    its cached prefix (``k_buffer``) and to the new tokens' keys
    (``k_extend``)."""
    if (
        is_cross_attn
        or sliding_window_size > 0
        or encoder_lens is not None
        or sinks is not None
    ):
        raise NotImplementedError("cross attention, sliding window, sinks")
    if tree_mask is not None:
        raise NotImplementedError("tree mask")
    if k_extend is None or v_extend is None:
        raise NotImplementedError("extend without the new tokens' keys")
    _check_common(q_extend, k_buffer, v_buffer, o_extend)
    if (
        k_extend.shape[1:] != k_buffer.shape[1:]
        or v_extend.shape[2] != v_buffer.shape[2]
    ):
        raise ArgumentError("k_extend/v_extend rows must match the buffers'")
    t = q_extend.size(0)
    if t == 0:
        return
    vb, v_col = _columns(k_buffer, v_buffer)
    ve, ve_col = _columns(k_extend, v_extend)
    out = o_extend if o_extend.is_contiguous() else torch.empty_like(o_extend)
    args = (
        q_extend,
        *_distinct(k_buffer.contiguous(), vb, k_extend.contiguous(), ve),
        *_table(req_to_token),
        req_pool_indices,
        seq_lens,
        _padded_starts(extend_start_loc),
        extend_seq_lens,
        _rows(k_extend.size(0)),
        out,
    )
    prepared_run(
        _PREPARED,
        _kernel("mla", _mla_attention),
        args,
        (
            hl.constexpr(float(sm_scale)),
            hl.constexpr(float(logit_cap)),
            hl.constexpr(v_col),
            hl.constexpr(ve_col),
            # Chunks of 64 positions: smaller chunks made the extend kernel compile much
            # longer (in LLVM's instruction selection; not root-caused).
            hl.constexpr(64),
            hl.constexpr(True),
        ),
    )
    if out is not o_extend:
        o_extend.copy_(out)


def concat_and_cache(
    kv_c_normed: Tensor, k_pe: Tensor, kv_cache: Tensor, slot_mapping: Tensor
) -> None:
    """vLLM's ``amx_mla_concat_and_cache``: ``kv_cache`` ``[blocks, block_size, R + P]``
    (or any view with rows of ``R + P``) gets ``cat(kv_c_normed, k_pe)`` at the slots."""
    if k_pe.dim() == 3:
        k_pe = k_pe.reshape(k_pe.size(0), -1)
    width = kv_c_normed.size(1) + k_pe.size(1)
    if kv_cache.size(-1) != width or not kv_cache.is_contiguous():
        raise ArgumentError(
            "kv_cache must be contiguous with rows of kv_lora_rank + rope dims"
        )
    flat = kv_cache.view(-1, width)
    slots = slot_mapping.to(torch.int64)
    check_slots("slot_mapping", slots, flat.size(0), "concat_and_cache")
    prepared_run(
        _PREPARED,
        _kernel("latent", _write_latent),
        (kv_c_normed, k_pe, flat, slots),
        (),
    )


def convert_weight_packed(weight: Tensor) -> Tensor:
    """``[N, L, P]`` bf16 weights (``bmm_cpu``'s ``mat2``, out-features ``L``) packed for
    ``bmm_cpu(..., is_vnni=True)``: AMX's VNNI layout ``[N, P / 2, L, 2]``, returned
    with the weight's shape as vLLM's packed weights are (its content is opaque).
    Done once, at weight load."""
    if weight.dim() != 3 or weight.dtype != torch.bfloat16 or weight.size(2) % 2:
        raise ArgumentError(
            "convert_weight_packed takes [N, L, P] bf16 weights with even P"
        )
    n, out_dim, p = weight.shape
    return (
        weight.reshape(n, out_dim, p // 2, 2)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(n, out_dim, p)
    )


def bmm_cpu(
    out: Tensor, mat1: Tensor, mat2: Tensor, is_vnni: bool, scale: Tensor | None
) -> None:
    """vLLM's ``bmm_cpu``: ``out[n] = mat1[n] @ mat2[n].T`` (``[N, B, P]`` x ``[N, L, P]``,
    bf16), ``mat2`` packed by :func:`convert_weight_packed` if ``is_vnni``. Strided
    ``mat1``/``out`` (e.g. head-major views of token-major tensors) are copied."""
    if scale is not None:
        raise NotImplementedError("bmm_cpu with scales (quantized weights)")
    if mat1.dim() != 3 or mat2.dim() != 3 or out.dim() != 3:
        raise ArgumentError("bmm_cpu takes 3-D tensors")
    n, b, p = mat1.shape
    if mat2.shape != (n, out.size(2), p) or out.shape[:2] != (n, b):
        raise ArgumentError("bmm_cpu shapes don't match")
    if not (mat1.dtype == mat2.dtype == out.dtype == torch.bfloat16):
        raise TypeError("bmm_cpu takes bf16 tensors")
    if b == 0:
        return
    out_dim = out.size(2)
    a = mat1.contiguous()
    o = (
        out
        if out.is_contiguous()
        else torch.empty_like(out, memory_format=torch.contiguous_format)
    )
    if is_vnni:
        if p % 2:
            raise ArgumentError("packed weights need an even contraction dim")
        a, w = a.view(n, b, p // 2, 2), mat2.contiguous().view(n, p // 2, out_dim, 2)
    else:
        w = mat2.contiguous()
    a, w, o = _distinct(a, w, o)
    prepared_run(
        _PREPARED,
        _kernel("bmm_vnni" if is_vnni else "bmm", _bmm),
        (a, w, o),
        (hl.constexpr(bool(is_vnni)),),
    )
    if o is not out:
        out.copy_(o)
