"""Helion MLIR CPU kernel with the interface of vLLM's chunked Gated DeltaNet
prefill, ``chunk_gated_delta_rule_cpu`` (sgl-kernels/fla.cpp): sequences whose
ranges come from ``cu_seqlens``, each starting from its state row
``initial_state[initial_state_indices[s]]``, which it updates in place.

vLLM's kernel uses the chunked (WY) form: 64-token chunks, the intra-chunk
part as triangular solves and GEMMs, the state carried across chunks and
stored in its dtype after every chunk. This kernel runs the recurrence token
by token in f32 instead (the same math, reordered) and rounds the state to its
dtype after every 64 tokens of a sequence, as vLLM's stores do."""

from __future__ import annotations

import helion.language as hl
import torch
from torch import Tensor

from .kernels import omp_threads
from .kernels import per_config
from .vllm_prepared import REFUSED
from .vllm_prepared import require as _check
from .vllm_state_ops import _CALLS
from .vllm_state_ops import _check_rows
from .vllm_state_ops import _check_slots
from .vllm_state_ops import _check_starts


@per_config(backend="mlir", static_shapes=True)
def _gdn_chunk_kernel(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
    cu: Tensor,
    idx: Tensor,
    group: hl.constexpr,
    l2norm: hl.constexpr,
    eps: hl.constexpr,
    round_state: hl.constexpr,
) -> Tensor:
    """vLLM's tensors: ``q, k [1, tokens, qk_heads, K]``; ``v [1, tokens,
    v_heads, V]``; ``g`` (f32, log decay) and ``beta [1, tokens, v_heads]``;
    ``state [slots, v_heads, K, V]``; sequence ``s`` is tokens ``cu[s] ..
    cu[s + 1] - 1`` and uses ``state[idx[s]]``; value head ``h`` uses
    query/key head ``h // group``. Returns ``[1, tokens, v_heads, V]``.

    Blocks of value heads and V are the outer loop: a tile owns its part of
    every state row and runs in parallel; within it the heads, the sequences
    and their tokens run in order, the state tile carried in f32."""
    _, tokens, heads, vdim = v.shape
    kdim = q.size(3)
    out = torch.empty([1, tokens, heads, vdim], dtype=v.dtype, device=v.device)
    for hb, c in hl.tile([heads, vdim]):
        for h in hl.tile(hb.begin, hb.end, block_size=1):
            head = h.begin // group
            # A sequence as a tile of one (not hl.grid): its state row idx[s] is then a
            # tensor of one position; a scalar read from idx makes Helion's Triton code
            # subscript a 0-d value (slot[:, None, None]), which Triton refuses.
            for s in hl.tile(idx.size(0), block_size=1):
                start = cu[s.begin]
                end = cu[s.begin + 1]
                st = state[idx[s], h, :, c].to(torch.float32)  # [1, 1, K, C]
                for t in hl.grid(start, end):
                    qv = q[0, t, head, :].to(torch.float32)
                    kv = k[0, t, head, :].to(torch.float32)
                    if l2norm:
                        qv = qv * torch.rsqrt(
                            torch.sum(qv * qv, dim=-1, keepdim=True) + eps
                        )
                        kv = kv * torch.rsqrt(
                            torch.sum(kv * kv, dim=-1, keepdim=True) + eps
                        )
                    qv = qv * (kdim**-0.5)
                    decay = torch.exp(g[0, t, h].to(torch.float32))
                    bt = beta[0, t, h].to(torch.float32)
                    st = st * decay[None, :, None, None]
                    memory = torch.sum(st * kv[None, None, :, None], dim=2)
                    delta = (v[0, t, h, c].to(torch.float32)[None, :, :] - memory) * bt[
                        None, :, None
                    ]
                    st = st + kv[None, None, :, None] * delta[:, :, None, :]
                    o = torch.sum(torch.sum(st * qv[None, None, :, None], dim=2), dim=0)
                    out[0, t, h, c] = o.to(out.dtype)
                    if round_state:
                        # vLLM stores the state in its dtype after every chunk (64
                        # tokens; a literal: a module constant would be a run-time
                        # scalar of the entry, which has no native call then).
                        boundary = (t - start + 1) % 64 == 0
                        st = torch.where(
                            boundary, st.to(state.dtype).to(torch.float32), st
                        )
                state[idx[s], h, :, c] = st.to(state.dtype)
    return out


def _chunk_tiles(tokens: int, heads: int, kdim: int, vdim: int) -> tuple[int, int]:
    """(value heads, V) a tile: one head and 16 values (an f32 vector of 512
    bits), so the tiles of all heads run in parallel and a tile's K x 16 f32
    state (at most 8 KiB) stays in L1 across the tokens. Half a vector, 8
    values, doubles the tiles; it pays only where each tile still has a
    thread (``heads * V / 8 <= threads``; more tiles than threads would run
    in turns), the call has more than one chunk of tokens to spread the
    tiles' start over, and K <= 64: at K = 128 the narrower tile took longer
    even with a thread per tile, in development timing at 16 to 64 threads
    (the cause is not known; the K-long rows of q and k, which every tile
    of a head reads and normalizes, are a candidate)."""
    if kdim <= 64 and tokens > 64 and heads * -(-vdim // 8) <= omp_threads():
        return (1, min(8, vdim))
    return (1, min(16, vdim))


def chunk_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    output_final_state: bool,
    cu_seqlens: Tensor,
    head_first: bool,
    use_qk_l2norm_in_kernel: bool,
    initial_state_indices: Tensor,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """vLLM's ``chunk_gated_delta_rule_cpu`` (varlen only): returns ``(out
    [1, tokens, v_heads, V], initial_state)``, the state rows at
    ``initial_state_indices`` updated in place (as vLLM, also without
    ``output_final_state``). ``initial_state [slots, v_heads, K, V]`` in f32,
    bf16 or f16; q, k, v, beta bf16, g f32."""
    op = "chunk_gated_delta_rule"
    state, idx = initial_state, initial_state_indices
    key_ = (
        op,
        query.shape,
        query.stride(),
        key.shape,
        key.stride(),
        value.shape,
        value.stride(),
        g.shape,
        g.stride(),
        beta.shape,
        beta.stride(),
        state.shape,
        state.stride(),
        state.dtype,
        idx.shape,
        idx.dtype,
        cu_seqlens.shape,
        cu_seqlens.dtype,
        bool(use_qk_l2norm_in_kernel),
        float(eps),
    )
    entry = _CALLS.get(key_)
    if entry is not None:
        _check_rows(
            op,
            idx,
            state.size(0),
            cu_seqlens,
            query.size(1),
            ("initial_state_indices", "cu_seqlens"),
        )
        args = (query, key, value, g, beta, state, cu_seqlens, idx)
        out = entry.call(*args)
        return (entry.kernel(*args, *entry.bound) if out is REFUSED else out), state
    _check(not head_first, op, "does not support head first")
    _check(query.dim() == 4 and query.size(0) == 1, op, "expect batch size to be 1")
    _, tokens, qk_heads, kdim = query.shape
    _check(
        value.dim() == 4 and value.shape[:2] == query.shape[:2],
        op,
        "value must be [1, tokens, Hv, Dv]",
    )
    heads, vdim = value.size(2), value.size(3)
    _check(heads % qk_heads == 0, op, "expect num_heads_kv multiple of num_heads.")
    _check(kdim == vdim, op, "expect head_dim to be equal to head_dim_v.")
    _check(key.shape == query.shape, op, "key must be shaped as query")
    _check(
        query.dtype == key.dtype == value.dtype == beta.dtype == torch.bfloat16,
        op,
        "query, key, value and beta must be bfloat16",
    )
    _check(
        g.dtype == torch.float32 and tuple(g.shape) == (1, tokens, heads),
        op,
        "g must be f32 [1, T, Hv]",
    )
    _check(tuple(beta.shape) == (1, tokens, heads), op, "beta must be [1, T, Hv]")
    seqs = idx.size(0)
    _check(
        tuple(idx.shape) == (seqs,) and idx.dtype == torch.int32,
        op,
        "initial_state_indices must be int32 [num_seqs]",
    )
    _check(
        tuple(cu_seqlens.shape) == (seqs + 1,) and cu_seqlens.dtype == torch.int32,
        op,
        "cu_seqlens must be int32 [num_seqs + 1]",
    )
    _check(
        state.dim() == 4 and tuple(state.shape[1:]) == (heads, kdim, vdim),
        op,
        "initial_state shape mismatch",
    )
    _check(
        state.dtype in (torch.float32, torch.bfloat16, torch.float16),
        op,
        "initial_state dtype must be float16, bfloat16, or float32",
    )
    if tokens == 0:  # no tokens: nothing to compute, no state touched (not cached)
        return torch.empty([1, 0, heads, vdim], dtype=value.dtype), state
    _check_slots(op, "initial_state_indices", idx, state.size(0))
    _check_starts(op, "cu_seqlens", cu_seqlens, tokens)
    flags = (
        heads // qk_heads,
        bool(use_qk_l2norm_in_kernel),
        float(eps),
        state.dtype != torch.float32,
    )
    args = (query, key, value, g, beta, state, cu_seqlens, idx)
    out = _CALLS.run(
        key_, _gdn_chunk_kernel(_chunk_tiles(tokens, heads, kdim, vdim)), args, flags
    )
    return out, state
