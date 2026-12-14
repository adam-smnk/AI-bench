"""Helion MLIR CPU kernels for the region vLLM's attention layers run between the
qkv GEMM and attention: split of ``qkv`` into q, k (v stays a view), per-head
RMSNorm of q and k (Qwen3: ``q_norm``/``k_norm``, optional), and NeoX-style
rotary embedding with ``cos_sin_cache`` rows gathered at ``positions``
(``RotaryEmbedding.forward_static``, ``vllm/model_executor/layers/
rotary_embedding/base.py:160-218``). On x86, vLLM runs this region as
``forward_native`` under Inductor; this kernel replaces it.

The cache is vLLM's: ``[max_position, rotary_dim]``, cos in the first half of
a row, sin in the second, in the model dtype; its values carry any scaling
(llama3 changes only the inverse frequencies), so one kernel serves plain and
llama3 RoPE. Math in f32, one rounding per output. Here ``rotary_dim ==
head_size`` (full rotary); partial rotary is refused. dtypes: bf16 and f32
qkv (f16 is refused); int64 or int32 positions, checked to be in range
(vLLM raises for out-of-range positions too) once per positions tensor and
version (see ``_check_positions``); the kernel reads row 0 for positions out of
range, never outside the cache."""

from __future__ import annotations

import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor

from .kernels import per_config
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import REFUSED
from .vllm_prepared import ArgumentError
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import check_index_range
from .vllm_prepared import constant
from .vllm_prepared import is_dense

_DTYPES = (torch.bfloat16, torch.float32)


# Tokens per chunk (a grid iteration): about this many elements of q (or
# k); a call of one chunk runs on the calling thread (no parallel region,
# whose start costs more than such small work).
_CHUNK_ELEMENTS = 16384


def _tiles(heads: int, head_size: int) -> tuple[int, int, int]:
    """(tokens per chunk, tokens per tile, heads per tile) of q or k: the same
    for every token count. A tile is one token and all its heads (one gather
    of cos/sin per token serves every head)."""
    chunk = max(1, _CHUNK_ELEMENTS // max(heads * head_size, 1))
    return 1 << (chunk.bit_length() - 1), 1, 1 << max(0, heads - 1).bit_length()


def _check(qkv, positions, cache, q_heads, kv_heads, head_size, q_weight, k_weight):
    if not isinstance(qkv, Tensor) or qkv.device.type != "cpu":
        raise ArgumentError("qkv: a CPU tensor")
    if qkv.dtype not in _DTYPES or qkv.dim() != 2:
        raise TypeError(
            "qkv: [tokens, (q_heads + 2 kv_heads) * head_size], bf16 or f32"
        )
    if (
        q_heads < 1
        or kv_heads < 1
        or qkv.shape[1] != (q_heads + 2 * kv_heads) * head_size
    ):
        raise ArgumentError(
            f"qkv width {qkv.shape[1]} vs heads {q_heads}+2x{kv_heads}, d {head_size}"
        )
    if head_size % 2 or head_size < 2:
        raise ArgumentError("head_size must be even")
    if not isinstance(cache, Tensor) or cache.device.type != "cpu" or cache.dim() != 2:
        raise ArgumentError("cos_sin_cache: a CPU tensor [P, head_size]")
    if cache.shape[1] != head_size:
        raise NotImplementedError("cos_sin_cache must be [P, head_size] (full rotary)")
    if cache.dtype not in _DTYPES:
        raise TypeError(f"cos_sin_cache dtype {cache.dtype}")
    if (
        not isinstance(positions, Tensor)
        or positions.dim() != 1
        or positions.shape[0] != qkv.shape[0]
    ):
        raise ArgumentError("positions: [tokens]")
    if positions.dtype not in (torch.int64, torch.int32):
        raise TypeError("positions: int64 or int32")
    for name, w in (("q_weight", q_weight), ("k_weight", k_weight)):
        if w is not None and (
            not isinstance(w, Tensor)
            or w.shape != (head_size,)
            or w.dtype not in _DTYPES
        ):
            raise ArgumentError(f"{name}: [head_size], bf16 or f32")


# The per-head RMSNorm's sum of squares adds neighbours pair by pair, spelled out: a
# reduction's order is the vectorizer's choice. The fused attention
# (vllm_attn_block.py) adds a head's pieces of 16 elements and their rotary partners
# on several threads, in the same order, so both agree bit for bit.
NORM_PIECE = 16


def _pairs(e: Tensor) -> Tensor:
    """``[A, B, 2 C]`` -> ``[A, B, C]``: sums of neighbours."""
    lo, hi = hl.split(e.reshape(e.size(0), e.size(1), e.size(2) // 2, 2))
    return lo + hi


def piece_sums(e: Tensor) -> Tensor:
    """``[A, B, 16 C]`` -> ``[A, B, C]``."""
    return _pairs(_pairs(_pairs(_pairs(e))))


def head_sum(e: Tensor) -> Tensor:
    """``[A, B, pieces]`` -> ``[A, B, 1]``, for 1 to 16 pieces, a power of 2."""
    if e.size(2) == 16:
        return _pairs(_pairs(_pairs(_pairs(e))))
    elif e.size(2) == 8:
        return _pairs(_pairs(_pairs(e)))
    elif e.size(2) == 4:
        return _pairs(_pairs(e))
    elif e.size(2) == 2:
        return _pairs(e)
    else:
        return e


def inverse_rms(mean: Tensor) -> Tensor:
    """``1 / sqrt(mean)``. Not ``rsqrt``: on vectors that is an approximation, on
    scalars not, and the kernels differ in which of their steps are vectors."""
    return 1.0 / torch.sqrt(mean)


def norm_pieces(head_size: int) -> int:
    """Pieces of a head's half if the sums above take it, else 0."""
    pieces, rest = divmod(head_size // 2, NORM_PIECE)
    return pieces if not rest and pieces in (1, 2, 4, 8, 16) else 0


@per_config(backend="mlir", static_shapes=False)
def _rope_qk_kernel(
    x4: Tensor,
    positions: Tensor,
    cache3: Tensor,
    qw: Tensor,
    kw: Tensor,
    oq: Tensor,
    ok: Tensor,
    q_heads: hl.constexpr,
    eps: hl.constexpr,
    norm: hl.constexpr,
    pieces: hl.constexpr,
) -> None:
    # q and k in one call from the whole qkv: x4 [T, Hq + 2 Hkv, 2, half]
    # (dense; the k heads are read at h + q_heads, since strided views of q
    # or k as arguments would leave the native call path), cache3 [P, 2,
    # half], qw / kw [2, half], oq [T, Hq, 2, half], ok [T, Hkv, 2, half].
    # The token count is a runtime size (one compile for every batch), tied
    # across the tensors that have it (torch._check in the loops: one size,
    # checked by every prepared call); every other size is fixed.
    tokens = x4.shape[0]
    half = hl.specialize(x4.size(3))
    hl.specialize(x4.size(1))
    hl.specialize(x4.size(2))
    hl.specialize(cache3.size(0))
    hl.specialize(cache3.size(1))
    hl.specialize(cache3.size(2))
    hl.specialize(qw.size(0))
    hl.specialize(qw.size(1))
    hl.specialize(kw.size(0))
    hl.specialize(kw.size(1))
    hl.specialize(oq.size(1))
    hl.specialize(oq.size(2))
    hl.specialize(oq.size(3))
    kv_heads = hl.specialize(ok.size(1))
    hl.specialize(ok.size(2))
    hl.specialize(ok.size(3))
    for chunk in hl.tile(tokens):
        torch._check(positions.size(0) == tokens)
        torch._check(oq.size(0) == tokens)
        torch._check(ok.size(0) == tokens)
        for t, h in hl.tile([chunk.begin, 0], [chunk.end, q_heads]):
            # Positions outside the cache read row 0: whatever the host's check saw,
            # the kernel reads nothing outside cache3 (the host raises for them).
            p = positions[t]
            p = torch.where((p >= 0) & (p < cache3.size(0)), p, 0)
            if pieces:
                # (One head at a time: with more, each level of the sums is computed
                # again for the next, and the kernel takes a minute to lower.)
                qp = positions[t.begin]
                qp = torch.where((qp >= 0) & (qp < cache3.size(0)), qp, 0)
                for qi in hl.grid(h.begin, h.end):
                    qc = cache3[qp, 0, :].to(torch.float32)
                    qs = cache3[qp, 1, :].to(torch.float32)
                    q1 = x4[t.begin, qi, 0, :].to(torch.float32)
                    q2 = x4[t.begin, qi, 1, :].to(torch.float32)
                    qe = piece_sums((q1 * q1).reshape(1, 1, half))
                    qe = qe + piece_sums((q2 * q2).reshape(1, 1, half))
                    qr = inverse_rms(head_sum(qe).reshape(()) * (0.5 / half) + eps)
                    q1 = q1 * qr * qw[0, :].to(torch.float32)
                    q2 = q2 * qr * qw[1, :].to(torch.float32)
                    oq[t, qi, 0, :] = (q1 * qc - q2 * qs).to(oq.dtype)[None, :]
                    oq[t, qi, 1, :] = (q2 * qc + q1 * qs).to(oq.dtype)[None, :]
            else:
                cos = cache3[p, 0, :].to(torch.float32)[:, None, :]
                sin = cache3[p, 1, :].to(torch.float32)[:, None, :]
                x1 = x4[t, h, 0, :].to(torch.float32)
                x2 = x4[t, h, 1, :].to(torch.float32)
                if norm:
                    ms = (x1 * x1).sum(-1, keepdim=True)
                    ms = ms + (x2 * x2).sum(-1, keepdim=True)
                    r = torch.rsqrt(ms * (0.5 / half) + eps)
                    x1 = x1 * r * qw[0, :].to(torch.float32)[None, None, :]
                    x2 = x2 * r * qw[1, :].to(torch.float32)[None, None, :]
                oq[t, h, 0, :] = (x1 * cos - x2 * sin).to(oq.dtype)
                oq[t, h, 1, :] = (x2 * cos + x1 * sin).to(oq.dtype)
    for chunk_k in hl.tile(tokens):
        torch._check(positions.size(0) == tokens)
        torch._check(ok.size(0) == tokens)
        for tk, hk in hl.tile([chunk_k.begin, 0], [chunk_k.end, kv_heads]):
            pk = positions[tk]
            pk = torch.where((pk >= 0) & (pk < cache3.size(0)), pk, 0)
            if pieces:
                # (One head at a time: with more, each level of the sums is computed
                # again for the next, and the kernel takes a minute to lower.)
                kp = positions[tk.begin]
                kp = torch.where((kp >= 0) & (kp < cache3.size(0)), kp, 0)
                for ki in hl.grid(hk.begin, hk.end):
                    kc = cache3[kp, 0, :].to(torch.float32)
                    ks = cache3[kp, 1, :].to(torch.float32)
                    k1 = x4[tk.begin, ki + q_heads, 0, :].to(torch.float32)
                    k2 = x4[tk.begin, ki + q_heads, 1, :].to(torch.float32)
                    ke = piece_sums((k1 * k1).reshape(1, 1, half))
                    ke = ke + piece_sums((k2 * k2).reshape(1, 1, half))
                    kr = inverse_rms(head_sum(ke).reshape(()) * (0.5 / half) + eps)
                    k1 = k1 * kr * kw[0, :].to(torch.float32)
                    k2 = k2 * kr * kw[1, :].to(torch.float32)
                    ok[tk, ki, 0, :] = (k1 * kc - k2 * ks).to(ok.dtype)[None, :]
                    ok[tk, ki, 1, :] = (k2 * kc + k1 * ks).to(ok.dtype)[None, :]
            else:
                kcos = cache3[pk, 0, :].to(torch.float32)[:, None, :]
                ksin = cache3[pk, 1, :].to(torch.float32)[:, None, :]
                kx1 = x4[tk, hk.index + q_heads, 0, :].to(torch.float32)
                kx2 = x4[tk, hk.index + q_heads, 1, :].to(torch.float32)
                if norm:
                    kms = (kx1 * kx1).sum(-1, keepdim=True)
                    kms = kms + (kx2 * kx2).sum(-1, keepdim=True)
                    kr = torch.rsqrt(kms * (0.5 / half) + eps)
                    kx1 = kx1 * kr * kw[0, :].to(torch.float32)[None, None, :]
                    kx2 = kx2 * kr * kw[1, :].to(torch.float32)[None, None, :]
                ok[tk, hk, 0, :] = (kx1 * kcos - kx2 * ksin).to(ok.dtype)
                ok[tk, hk, 1, :] = (kx2 * kcos + kx1 * ksin).to(ok.dtype)


_CALLS = Prepared()
# The last form used (one tuple, replaced whole): cache, qkv dtype and width, positions
# dtype, heads, head size, norm, eps, its entry, the norm weights' stand-in.
_LAST: tuple = (None,) * 11
# The positions last checked: (tensor, its version, the cache rows), holding the tensor
# (its id cannot be reused) and compared by identity. A step's layers get the same
# positions tensor: one range check per step. The version counter sees writes made by
# torch ops on any view of the tensor (they bump the shared counter), not writes made
# through numpy views, .data, DLPack or native code: after those the check may be
# skipped, but the kernel never reads outside the cache (out-of-range positions read
# row 0), so a skipped check can only miss the error, not read out of bounds.
_CHECKED: tuple = (None, -1, 0)


def _check_positions(positions: Tensor, rows: int) -> None:
    global _CHECKED
    last = _CHECKED
    if positions is last[0] and rows == last[2] and positions._version == last[1]:
        return
    check_index_range("positions", positions, rows)
    # Inference tensors keep no version counter: checked on every call.
    if not positions.is_inference():
        _CHECKED = (positions, positions._version, rows)


def _ones(head_size: int, dtype: torch.dtype) -> Tensor:
    """The norm weights' stand-in without the norm (not read)."""
    return constant(
        ("rope_ones", head_size, dtype), lambda: torch.ones(head_size, dtype=dtype)
    )


def qk_norm_rope(
    qkv: Tensor,
    positions: Tensor,
    cos_sin_cache: Tensor,
    q_heads: int,
    kv_heads: int,
    head_size: int,
    q_weight: Tensor | None = None,
    k_weight: Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """``q, k`` of ``qkv.split([q, kv, kv])`` after per-head RMSNorm (if the
    weights are given: both or neither) and NeoX RoPE at ``positions``: new
    ``[tokens, heads * head_size]`` tensors in qkv's dtype. Positions out of
    ``[0, max_position)`` raise IndexError.

    One compile and one native prepared call per form (dtype, heads, head
    size, cache shape and dtype, positions dtype, norm, eps), for any token
    count (a runtime size of the kernel); calls of the form take it (qkv,
    positions, the cache, the weights and the outputs vary; anything it
    refuses takes the checked path)."""
    global _LAST
    if (q_weight is None) != (k_weight is None):
        raise ArgumentError("q_weight and k_weight: both or neither")
    norm = q_weight is not None
    key = None
    if (
        isinstance(qkv, Tensor)
        and isinstance(cos_sin_cache, Tensor)
        and isinstance(positions, Tensor)
    ):
        # The layers of a step call with the same cache and form: the last form's entry
        # is found by comparisons instead of a key (the native call refuses arguments
        # of another layout; the comparisons cover the bound constants).
        last = _LAST
        if (
            cos_sin_cache is last[0]
            and qkv.dtype is last[1]
            and qkv.shape[-1] == last[2]
            and positions.dtype is last[3]
            and q_heads == last[4]
            and kv_heads == last[5]
            and head_size == last[6]
            and norm is last[7]
            and eps == last[8]
        ):
            entry, ones = last[9], last[10]
        else:
            key = (
                qkv.dtype,
                qkv.shape[-1],
                q_heads,
                kv_heads,
                head_size,
                tuple(cos_sin_cache.shape),
                cos_sin_cache.dtype,
                positions.dtype,
                norm,
                eps,
            )
            entry = _CALLS.get(key)
            ones = None if norm else _ones(head_size, qkv.dtype)
            if entry is not None:
                _LAST = (
                    cos_sin_cache,
                    qkv.dtype,
                    qkv.shape[-1],
                    positions.dtype,
                    q_heads,
                    kv_heads,
                    head_size,
                    norm,
                    eps,
                    entry,
                    ones,
                )
        if entry is not None and qkv.dim() == 2 and qkv.shape[0]:
            _check_positions(positions, cos_sin_cache.shape[0])
            # new_empty: cheaper per call than torch.empty(shape, dtype=)
            q = qkv.new_empty((qkv.shape[0], q_heads * head_size))
            k = qkv.new_empty((qkv.shape[0], kv_heads * head_size))
            if norm:
                qw, kw = q_weight, k_weight
            else:
                qw = kw = ones
            if entry.call(qkv, positions, cos_sin_cache, qw, kw, q, k) is not REFUSED:
                return q, k
        if key is None:  # the checked path prepares the form's entry under its key
            key = (
                qkv.dtype,
                qkv.shape[-1],
                q_heads,
                kv_heads,
                head_size,
                tuple(cos_sin_cache.shape),
                cos_sin_cache.dtype,
                positions.dtype,
                norm,
                eps,
            )
    return _rope_checked(
        qkv,
        positions,
        cos_sin_cache,
        q_heads,
        kv_heads,
        head_size,
        q_weight,
        k_weight,
        eps,
        key,
    )


def _rope_checked(
    qkv,
    positions,
    cos_sin_cache,
    q_heads,
    kv_heads,
    head_size,
    q_weight,
    k_weight,
    eps,
    key,
):
    _check(
        qkv, positions, cos_sin_cache, q_heads, kv_heads, head_size, q_weight, k_weight
    )
    norm = q_weight is not None
    tokens = qkv.shape[0]
    half = head_size // 2
    q = torch.empty((tokens, q_heads * head_size), dtype=qkv.dtype)
    k = torch.empty((tokens, kv_heads * head_size), dtype=qkv.dtype)
    if tokens == 0:
        return q, k
    check_index_range("positions", positions, cos_sin_cache.shape[0])
    # A cache in another dtype is converted per call (vLLM converts its cache
    # once, to the model dtype).
    same_dtype = cos_sin_cache.dtype == qkv.dtype
    cache3 = as_dense(cos_sin_cache if same_dtype else cos_sin_cache.to(qkv.dtype))
    cache3 = cache3.view(-1, 2, half)
    x4 = as_dense(qkv).view(tokens, q_heads + 2 * kv_heads, 2, half)
    pos = as_dense(positions)
    ones = _ones(head_size, qkv.dtype)
    if norm:
        qw = as_dense(q_weight)
        kw = as_dense(k_weight).to(qw.dtype)
    else:
        qw = kw = ones
    args = (
        x4,
        pos,
        cache3,
        qw.view(2, half),
        kw.view(2, half),
        q.view(tokens, q_heads, 2, half),
        k.view(tokens, kv_heads, 2, half),
    )
    bound = (hl.constexpr(q_heads), hl.constexpr(float(eps)), hl.constexpr(norm))
    bound += (hl.constexpr(norm_pieces(head_size) if norm else 0),)
    kern = _rope_qk_kernel(_tiles(q_heads, head_size) + _tiles(kv_heads, head_size))
    plannable = (
        key is not None
        and same_dtype
        and is_dense(cos_sin_cache)
        and (
            not norm
            or (
                is_dense(q_weight)
                and is_dense(k_weight)
                and q_weight.dtype == k_weight.dtype
            )
        )
    )
    entry = _CALLS.get(key) if plannable else None
    if entry is None and plannable:
        # One entry per form (any token count), primed with tokens of its
        # own. Later calls pass the caller's tensors as they are: qkv, the
        # cache, the weights and the outputs stand for the kernel's views.
        width = qkv.shape[1]
        prime = (
            torch.zeros(PRIME_ROWS, width, dtype=qkv.dtype).view(
                PRIME_ROWS, q_heads + 2 * kv_heads, 2, half
            ),
            torch.zeros(PRIME_ROWS, dtype=positions.dtype),
            *args[2:5],
            torch.empty(PRIME_ROWS, q_heads, 2, half, dtype=qkv.dtype),
            torch.empty(PRIME_ROWS, kv_heads, 2, half, dtype=qkv.dtype),
        )
        views = [
            (-1, width),
            None,
            tuple(cos_sin_cache.shape),
            (head_size,),
            (head_size,),
            (-1, q_heads * head_size),
            (-1, kv_heads * head_size),
        ]
        entry = _CALLS.prepare(key, kern, prime, bound, views=views)
    caller = (
        as_dense(qkv),
        pos,
        cos_sin_cache,
        qw,
        kw,
        q,
        k,
    )
    if entry is None or entry.call(*caller) is REFUSED:
        kern(*args, *bound)
    return q, k
