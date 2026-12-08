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
qkv (f16 is refused); int64 or int32 positions, checked to be in range on
every call (vLLM raises for out-of-range positions too)."""

from __future__ import annotations

import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor

from .kernels import omp_threads
from .kernels import per_config
from .vllm_prepared import REFUSED
from .vllm_prepared import ArgumentError
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import check_index_range
from .vllm_prepared import constant
from .vllm_prepared import is_dense

_DTYPES = (torch.bfloat16, torch.float32)


# Up to this many elements of q (or k), one tile: no parallel region, whose
# start costs more than such small work.
_ONE_TILE_ELEMENTS = 16384


def _tiles(tokens: int, heads: int, head_size: int = 0) -> tuple[int, int]:
    """One token and all heads per tile when tokens are many (one gather of
    cos/sin per token serves every head); few tokens: fewer heads per tile so
    threads get work; tiny grids: one tile."""
    if tokens * heads * head_size <= _ONE_TILE_ELEMENTS and head_size:
        return 1 << max(0, tokens - 1).bit_length(), 1 << max(0, heads - 1).bit_length()
    # One token per tile: the token's cos/sin rows are gathered once for the
    # heads of its tile; with fewer tokens than threads, fewer heads a tile
    # so that the threads get tiles.
    threads = omp_threads()
    bt = 1
    bh = (
        heads
        if tokens >= threads
        else max(1, heads // max(1, threads // max(tokens, 1)))
    )
    bh = 1 << (max(1, bh).bit_length() - 1)  # power of two
    return bt, bh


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


@per_config(backend="mlir")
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
) -> None:
    # q and k in one call from the whole qkv: x4 [T, Hq + 2 Hkv, 2, half]
    # (dense; the k heads are read at h + q_heads, since strided views of q
    # or k as arguments would leave the native call path), cache3 [P, 2,
    # half], qw / kw [2, half], oq [T, Hq, 2, half], ok [T, Hkv, 2, half].
    tokens = x4.shape[0]
    half = x4.shape[3]
    kv_heads = ok.shape[1]
    hl.specialize(half)
    for t, h in hl.tile([tokens, q_heads]):
        cos = cache3[positions[t], 0, :].to(torch.float32)[:, None, :]
        sin = cache3[positions[t], 1, :].to(torch.float32)[:, None, :]
        x1 = x4[t, h, 0, :].to(torch.float32)
        x2 = x4[t, h, 1, :].to(torch.float32)
        if norm:
            ms = ((x1 * x1).sum(-1, keepdim=True) + (x2 * x2).sum(-1, keepdim=True)) * (
                0.5 / half
            )
            r = torch.rsqrt(ms + eps)
            x1 = x1 * r * qw[0, :].to(torch.float32)[None, None, :]
            x2 = x2 * r * qw[1, :].to(torch.float32)[None, None, :]
        oq[t, h, 0, :] = (x1 * cos - x2 * sin).to(oq.dtype)
        oq[t, h, 1, :] = (x2 * cos + x1 * sin).to(oq.dtype)
    for tk, hk in hl.tile([tokens, kv_heads]):
        kcos = cache3[positions[tk], 0, :].to(torch.float32)[:, None, :]
        ksin = cache3[positions[tk], 1, :].to(torch.float32)[:, None, :]
        kx1 = x4[tk, hk.index + q_heads, 0, :].to(torch.float32)
        kx2 = x4[tk, hk.index + q_heads, 1, :].to(torch.float32)
        if norm:
            kms = (
                (kx1 * kx1).sum(-1, keepdim=True) + (kx2 * kx2).sum(-1, keepdim=True)
            ) * (0.5 / half)
            kr = torch.rsqrt(kms + eps)
            kx1 = kx1 * kr * kw[0, :].to(torch.float32)[None, None, :]
            kx2 = kx2 * kr * kw[1, :].to(torch.float32)[None, None, :]
        ok[tk, hk, 0, :] = (kx1 * kcos - kx2 * ksin).to(ok.dtype)
        ok[tk, hk, 1, :] = (kx2 * kcos + kx1 * ksin).to(ok.dtype)


_CALLS = Prepared()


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

    The first call of a form (dtype, tokens, heads, head size, cache shape
    and dtype, positions dtype, norm, eps) with dense tensors records a native
    prepared call; later calls of the form take it (qkv, positions, the cache,
    the weights and the outputs vary; anything it refuses takes the checked
    path)."""
    if (q_weight is None) != (k_weight is None):
        raise ArgumentError("q_weight and k_weight: both or neither")
    norm = q_weight is not None
    if (
        isinstance(qkv, Tensor)
        and isinstance(cos_sin_cache, Tensor)
        and isinstance(positions, Tensor)
    ):
        key = (
            qkv.dtype,
            tuple(qkv.shape),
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
        if entry is not None:
            check_index_range("positions", positions, cos_sin_cache.shape[0])
            q = torch.empty((qkv.shape[0], q_heads * head_size), dtype=qkv.dtype)
            k = torch.empty((qkv.shape[0], kv_heads * head_size), dtype=qkv.dtype)
            if norm:
                qw, kw = q_weight, k_weight
            else:
                qw = kw = _ones(head_size, qkv.dtype)
            if entry.call(qkv, positions, cos_sin_cache, qw, kw, q, k) is not REFUSED:
                return q, k
    else:
        key = None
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
    kern = _rope_qk_kernel(
        _tiles(tokens, q_heads, head_size) + _tiles(tokens, kv_heads, head_size)
    )
    plannable = (
        key is not None
        and same_dtype
        and is_dense(qkv)
        and is_dense(positions)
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
    # The caller's tensors as they are: qkv, the cache, the weights and the
    # outputs stand for the kernel's views of them.
    views = [
        tuple(qkv.shape),
        None,
        tuple(cos_sin_cache.shape),
        (head_size,),
        (head_size,),
        (tokens, q_heads * head_size),
        (tokens, kv_heads * head_size),
    ]
    _CALLS.run(key, kern, args, bound, plannable=plannable, views=views)
    return q, k
