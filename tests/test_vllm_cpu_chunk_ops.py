"""Tests for the Helion kernel of vLLM's chunked Gated DeltaNet prefill
(``helion_mlir_cpu_utils.vllm_chunk_ops.chunk_gated_delta_rule``, vLLM's
``chunk_gated_delta_rule_cpu``).

The reference is the token-by-token recurrence in f64, with the state rounded
to its dtype every 64 tokens of a sequence as vLLM stores it; tolerances are
vLLM's test's (1e-2). Cases: vLLM's test shapes plus sequences shorter than a
chunk, exactly one chunk, a ragged last chunk, empty sequences between others,
zero initial states, state rows in another order, l2norm off, refusals. The
kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import os

import pytest
import torch

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1 to run",
)
CHUNK = 64


def _ops():
    from helion_mlir_cpu_utils import vllm_chunk_ops

    return vllm_chunk_ops


def _inputs(seq, heads, dim, state_dtype, slots=None, seed=0):
    g_ = torch.Generator().manual_seed(seed)
    hq, hv = heads
    tokens = sum(seq)
    q = torch.randn(1, tokens, hq, dim, generator=g_).bfloat16()
    k = torch.randn(1, tokens, hq, dim, generator=g_).bfloat16()
    v = torch.randn(1, tokens, hv, dim, generator=g_).bfloat16()
    g = -torch.rand(1, tokens, hv, generator=g_) * 0.5
    beta = torch.rand(1, tokens, hv, generator=g_).bfloat16()
    n = len(seq)
    state = (torch.randn(slots or n, hv, dim, dim, generator=g_) * 0.1).to(state_dtype)
    cu = torch.tensor([0, *torch.tensor(seq).cumsum(0).tolist()], dtype=torch.int32)
    return q, k, v, g, beta, state, cu


def _ref64(q, k, v, g, beta, state, cu, idx, l2norm=True, eps=1e-5):
    """Out and the whole state after the call, f64 recurrence; the state of a
    sequence rounded to state.dtype every 64 tokens and at its end."""
    q, k, v, g, beta = (t.double() for t in (q, k, v, g, beta))
    if l2norm:
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + eps)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + eps)
    hq, hv = q.size(2), v.size(2)
    q = q.repeat_interleave(hv // hq, dim=2) * q.size(-1) ** -0.5
    k = k.repeat_interleave(hv // hq, dim=2)
    out = torch.zeros_like(v)
    state = state.clone()
    for s in range(cu.numel() - 1):
        st = state[int(idx[s])].double()  # [hv, K, V]
        for i, t in enumerate(range(int(cu[s]), int(cu[s + 1]))):
            st = st * g[0, t].exp()[:, None, None]
            mem = (st * k[0, t][:, :, None]).sum(1)
            delta = (v[0, t] - mem) * beta[0, t][:, None]
            st = st + k[0, t][:, :, None] * delta[:, None, :]
            out[0, t] = (st * q[0, t][:, :, None]).sum(1)
            if (i + 1) % CHUNK == 0:
                st = st.to(state.dtype).double()
        state[int(idx[s])] = st.to(state.dtype)
    return out, state


def _check(
    seq,
    heads=(2, 4),
    dim=64,
    state_dtype=torch.float32,
    idx=None,
    slots=None,
    zero_state=False,
    l2norm=True,
):
    q, k, v, g, beta, state, cu = _inputs(seq, heads, dim, state_dtype, slots)
    if zero_state:
        state.zero_()
    if idx is None:
        idx = torch.arange(len(seq), dtype=torch.int32)
    out64, state64 = _ref64(q, k, v, g, beta, state, cu, idx, l2norm)
    s = state.clone()
    out, fs = _ops().chunk_gated_delta_rule(
        query=q,
        key=k,
        value=v,
        g=g,
        beta=beta,
        initial_state=s,
        output_final_state=True,
        cu_seqlens=cu,
        head_first=False,
        use_qk_l2norm_in_kernel=l2norm,
        initial_state_indices=idx,
    )
    assert fs is s and out.shape == v.shape and out.dtype == torch.bfloat16
    torch.testing.assert_close(out.double(), out64, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(s.double(), state64.double(), atol=1e-2, rtol=1e-2)


# vLLM's test_chunk_gated_delta_rule_cpu: its sequence lengths, heads (2, 4) and
# (4, 4), dims 64 and 128 in f32 states, bf16 and f16 states at (2, 4) x 64.
@kernel_test
@pytest.mark.parametrize(
    "seq",
    [
        [1],
        [1, 2, 3],
        [CHUNK - 1],
        [CHUNK],
        [CHUNK + 1],
        [CHUNK - 1, CHUNK, CHUNK + 1],
        [2 * CHUNK - 1, 2 * CHUNK, 2 * CHUNK + 1],
        [4 * CHUNK + 17],
    ],
)
@pytest.mark.parametrize(
    "heads, dim, state_dtype",
    [
        ((2, 4), 64, torch.float32),
        ((4, 4), 128, torch.float32),
        ((2, 4), 64, torch.bfloat16),
        ((2, 4), 64, torch.float16),
    ],
)
def test_chunk_matches_recurrence(seq, heads, dim, state_dtype):
    _check(seq, heads, dim, state_dtype)


@kernel_test
def test_chunk_edges():
    """Empty sequences between others, a zero initial state, state rows out of
    order in a larger pool (others untouched), l2norm off."""
    _check([5, 0, CHUNK, 0, CHUNK + 6], state_dtype=torch.bfloat16)
    _check([CHUNK + 3, 2], zero_state=True)
    _check([3, CHUNK + 1, 7], idx=torch.tensor([4, 0, 2], dtype=torch.int32), slots=6)
    _check([CHUNK + 1, 9], l2norm=False)


@kernel_test
def test_chunk_no_tokens_and_refusals():
    ops = _ops()
    q, k, v, g, beta, state, cu = _inputs([3], (2, 4), 64, torch.float32)
    idx = torch.zeros(1, dtype=torch.int32)
    before = state.clone()
    out, fs = ops.chunk_gated_delta_rule(
        query=q[:, :0],
        key=k[:, :0],
        value=v[:, :0],
        g=g[:, :0],
        beta=beta[:, :0],
        initial_state=state,
        output_final_state=True,
        cu_seqlens=torch.zeros(2, dtype=torch.int32),
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=idx,
    )
    assert out.shape == (1, 0, 4, 64) and torch.equal(state, before)
    common = dict(
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=idx,
    )
    with pytest.raises(RuntimeError, match="head first"):
        ops.chunk_gated_delta_rule(
            query=q,
            key=k,
            value=v,
            g=g,
            beta=beta,
            initial_state=state,
            head_first=True,
            **common,
        )
    with pytest.raises(RuntimeError, match="bfloat16"):
        ops.chunk_gated_delta_rule(
            query=q.float(),
            key=k,
            value=v,
            g=g,
            beta=beta,
            initial_state=state,
            head_first=False,
            **common,
        )
    with pytest.raises(RuntimeError, match="initial_state dtype"):
        ops.chunk_gated_delta_rule(
            query=q,
            key=k,
            value=v,
            g=g,
            beta=beta,
            initial_state=state.double(),
            head_first=False,
            **common,
        )


@kernel_test
def test_chunk_two_calls_and_modes():
    """A prefill split in two calls (the second from the first's state) is the
    one-call result, inside and outside inference mode, with fresh outputs."""
    ops = _ops()
    q, k, v, g, beta, state, cu = _inputs([2 * CHUNK + 17], (2, 4), 64, torch.float32)
    idx = torch.zeros(1, dtype=torch.int32)
    common = dict(
        output_final_state=True,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=idx,
    )
    full_state = state.clone()
    out_full, _ = ops.chunk_gated_delta_rule(
        query=q,
        key=k,
        value=v,
        g=g,
        beta=beta,
        initial_state=full_state,
        cu_seqlens=cu,
        **common,
    )
    for mode in (True, False):
        with torch.inference_mode(mode):
            s = state.clone()
            split = CHUNK + 9
            parts = []
            for a, b in ((0, split), (split, q.size(1))):
                o, _ = ops.chunk_gated_delta_rule(
                    query=q[:, a:b],
                    key=k[:, a:b],
                    value=v[:, a:b],
                    g=g[:, a:b],
                    beta=beta[:, a:b],
                    initial_state=s,
                    cu_seqlens=torch.tensor([0, b - a], dtype=torch.int32),
                    **common,
                )
                parts.append(o)
            torch.testing.assert_close(
                torch.cat(parts, 1), out_full, atol=1e-2, rtol=1e-2
            )
            torch.testing.assert_close(s, full_state, atol=1e-4, rtol=1e-4)
            assert parts[0].data_ptr() != parts[1].data_ptr()


@kernel_test
@pytest.mark.parametrize(
    "bad", ["past-end", "negative", "starts-decreasing", "starts-past-end"]
)
def test_chunk_indices_out_of_range_raise(bad):
    """State rows outside ``[0, slots)`` and ``cu_seqlens`` that decrease or
    pass the tokens raise IndexError (also a RuntimeError) and write nothing,
    on the first call and on a call after a good one (the prepared path).
    The state is the middle of a parent with a guard row on each side, so a
    row one past either end shows as a write to a guard."""
    ops = _ops()
    q, k, v, g, beta, pool, cu = _inputs([3, 2], (2, 4), 64, torch.float32, slots=5)
    state = pool[1:4]  # 3 slots, guards pool[0] and pool[4]
    idx = torch.tensor([2, 0], dtype=torch.int32)
    bad_idx, bad_cu = idx.clone(), cu
    if bad == "past-end":
        bad_idx[0] = 3
    elif bad == "negative":
        bad_idx[1] = -1
    elif bad == "starts-decreasing":
        bad_cu = torch.tensor([0, 4, 3], dtype=torch.int32)
    else:
        bad_cu = torch.tensor([0, 3, 6], dtype=torch.int32)
    common = dict(
        query=q,
        key=k,
        value=v,
        g=g,
        beta=beta,
        initial_state=state,
        output_final_state=True,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
    )
    for _ in range(2):  # the checked path, then the prepared one
        before = pool.clone()
        with pytest.raises(IndexError) as raised:
            ops.chunk_gated_delta_rule(
                cu_seqlens=bad_cu, initial_state_indices=bad_idx, **common
            )
        assert isinstance(raised.value, RuntimeError)
        assert torch.equal(pool, before)
        ops.chunk_gated_delta_rule(cu_seqlens=cu, initial_state_indices=idx, **common)


@pytest.mark.parametrize("threads", [8, 16, 32, 64, 128])
def test_chunk_tiles_follow_omp_threads(monkeypatch, threads):
    """The V tile is a 512-bit f32 vector (16 values), or half of one where
    K <= 64, the call has more than one chunk of tokens and each of the
    doubled tiles still has a thread (OMP_NUM_THREADS)."""
    from helion_mlir_cpu_utils.vllm_chunk_ops import _chunk_tiles

    monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
    for tokens in (1, CHUNK, CHUNK + 1, 273):
        for heads in (4, 16, 32):
            for dim in (64, 128):
                narrow = dim <= 64 and tokens > CHUNK and heads * dim // 8 <= threads
                assert _chunk_tiles(tokens, heads, dim, dim) == (1, 8 if narrow else 16)
