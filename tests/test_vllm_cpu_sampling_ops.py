"""Tests for helion_mlir_cpu_utils.vllm_sampling_ops: Gemma-2's logit softcap,
the logprobs top-k indices and the penalties' token histogram, against f64
or exact definitions. The kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import pytest
import torch
from vllm_cpu_checks import first_max_order
from vllm_cpu_checks import in_threads
from vllm_cpu_checks import kernel_test

INF = float("inf")


def _ops():
    pytest.importorskip("helion_mlir_backend")
    from helion_mlir_cpu_utils import vllm_sampling_ops

    return vllm_sampling_ops


# Softcap.


@kernel_test
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 4096), (3, 1001), (7, 33), (2, 256000)])
def test_softcap_against_f64(dtype, shape):
    ops = _ops()
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(*shape, generator=g) * 40).to(dtype)
    x[0, :3] = torch.tensor([INF, -INF, 3e38]).to(dtype)
    out = ops.softcap(x, 30.0)
    ref = torch.tanh(x.double() / 30.0) * 30.0
    assert out.dtype == dtype and out.shape == x.shape
    err = (out.double() - ref).abs().max().item()
    assert err <= (0.125 if dtype == torch.bfloat16 else 1e-5)


@kernel_test
def test_softcap_nan_stays_nan_and_input_unchanged():
    ops = _ops()
    x = torch.randn(2, 300)
    x[1, 7] = float("nan")
    before = x.clone()
    out = ops.softcap(x, 50.0)
    assert out[1, 7].isnan() and not out[0].isnan().any()
    assert torch.equal(x.nan_to_num(), before.nan_to_num())


@kernel_test
@pytest.mark.parametrize("seed", range(5))
def test_softcap_vllm_head_dtype_criterion(seed):
    """vLLM's test_head_dtype.py::test_replicated_lm_head_skips_tp_communication_
    and_preserves_processing: bf16 hidden 4x8 and weight 12x8, f32 logits,
    soft_cap 2.0, scale 0.5, assert_close (defaults) against
    tanh(x / cap) * cap * scale."""
    ops = _ops()
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(4, 8, generator=g).bfloat16()
    weight = torch.randn(12, 8, generator=g).bfloat16()
    logits = torch.nn.functional.linear(hidden.float(), weight.float())
    expected = torch.tanh(logits / 2.0) * 2.0 * 0.5
    torch.testing.assert_close(ops.softcap(logits, 2.0, 0.5), expected)


@kernel_test
def test_softcap_float16():
    ops = _ops()
    x = torch.randn(3, 1000, generator=torch.Generator().manual_seed(2)).half() * 30
    ref = torch.tanh(x.double() / 30.0) * 30.0
    assert (ops.softcap(x, 30.0).double() - ref).abs().max().item() <= 0.02


@kernel_test
def test_softcap_non_contiguous():
    ops = _ops()
    x = torch.randn(64, 40).t()
    torch.testing.assert_close(ops.softcap(x, 30.0), torch.tanh(x / 30.0) * 30.0)


# Top-k indices.


def _topk_ref(x, k):
    return first_max_order(x)[:, :k]


@pytest.mark.parametrize(
    "rows,vocab,k",
    [
        (1, 32000, 1),
        (8, 32000, 20),
        (3, 1001, 5),
        (5, 300, 300),
        (70, 4096, 7),
        (2, 151936, 20),
    ],
)
@kernel_test
def test_topk_exact(rows, vocab, k):
    ops = _ops()
    x = torch.randn(rows, vocab, generator=torch.Generator().manual_seed(rows + k))
    vals, idx = ops.topk_indices(x, k)
    assert torch.equal(idx, _topk_ref(x, k))
    assert torch.equal(vals, x.gather(1, idx))


@kernel_test
def test_topk_ties_neginf_nan_and_last_token():
    ops = _ops()
    g = torch.Generator().manual_seed(5)
    x = torch.randint(0, 4, (6, 2048), generator=g).float()
    x[1] = -INF
    x[2, 3:] = -INF
    x[3, 1500] = float("nan")
    x[4, -1] = 9.0
    x[5, ::2] = INF
    for k in (1, 5, 20):
        _, idx = ops.topk_indices(x, k)
        assert torch.equal(idx, _topk_ref(x, k)), k


@kernel_test
def test_topk_nan_ties_with_plus_inf_by_position():
    """The kernel's rule: NaN counts as +inf and ties with it by position.
    torch.topk ranks NaN above +inf, so with both in a row the selected set
    can differ: here torch would include index 2."""
    ops = _ops()
    x = torch.tensor([[INF, INF, float("nan"), 1.0]])
    assert ops.topk_indices(x, 2)[1].tolist() == [[0, 1]]


@kernel_test
def test_topk_k_zero_and_refusals():
    ops = _ops()
    x = torch.randn(3, 100)
    vals, idx = ops.topk_indices(x, 0)
    assert vals.shape == (3, 0) and idx.shape == (3, 0)
    with pytest.raises(ValueError):
        ops.topk_indices(x, 101)
    with pytest.raises(ValueError):
        ops.topk_indices(x.double(), 3)


@kernel_test
def test_topk_threads():
    ops = _ops()
    x = torch.randn(16, 4096)
    expected = ops.topk_indices(x, 10)[1]
    out = {}

    def work(i):
        for _ in range(5):
            out[i] = ops.topk_indices(x, 10)[1]

    in_threads(work, [(i,) for i in range(6)])
    assert all(torch.equal(v, expected) for v in out.values())


# Bincount.


def _bincount_ref(idx, all_ids, prompt, prefill, mask, counts):
    mask, counts = mask.clone(), counts.clone()
    vocab = counts.shape[1]
    for s in idx.tolist():
        p, f = int(prompt[s]), int(prefill[s])
        bits = torch.zeros(mask.shape[1] * 32, dtype=torch.bool)
        toks = all_ids[s, :p].long()
        bits[toks[(toks >= 0) & (toks < vocab)]] = True
        w = (bits.view(-1, 32).long() << torch.arange(32)).sum(-1)
        mask[s] = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)
        out = all_ids[s, p:f].long()
        counts[s] = torch.bincount(out[(out >= 0) & (out < vocab)], minlength=vocab).to(
            torch.int32
        )
    return mask, counts


def _bincount_case(vocab, n, maxlen, edge=None):
    g = torch.Generator().manual_seed(vocab + n)
    slots = 32
    ids = torch.randint(0, vocab, (slots, maxlen), generator=g, dtype=torch.int32)
    idx = torch.randperm(slots, generator=g)[:n]
    prompt = torch.randint(1, maxlen // 3, (slots,), generator=g, dtype=torch.int32)
    prefill = prompt + torch.randint(
        0, maxlen // 2, (slots,), generator=g, dtype=torch.int32
    )
    if edge == "empty-out":
        prefill = prompt.clone()
    elif edge == "empty-prompt":
        prompt[:] = 0
    elif edge == "last":
        ids[:, ::2] = vocab - 1
    elif edge == "repeats":
        ids = torch.randint(0, 2, (slots, maxlen), generator=g, dtype=torch.int32)
    elif edge == "outside":
        ids[:, ::7] = vocab
        ids[:, 3::7] = -1
    mask = torch.randint(
        -(2**31), 2**31 - 1, (slots, -(-vocab // 32)), generator=g, dtype=torch.int32
    )
    counts = torch.randint(0, 9, (slots, vocab), generator=g, dtype=torch.int32)
    return idx, ids, prompt, prefill, mask, counts


# bincount picks its path by _scatter_wins (24 requests of up to 2000 tokens
# take the rows path, the others the scatter); "rows" forces the rows path,
# bincount_scatter is the scatter.
@kernel_test
@pytest.mark.parametrize(
    "vocab,n,maxlen",
    [(1000, 1, 600), (32000, 8, 600), (1001, 5, 600), (1001, 24, 2000)],
)
@pytest.mark.parametrize(
    "edge", [None, "empty-out", "empty-prompt", "last", "repeats", "outside"]
)
@pytest.mark.parametrize("fn", ["bincount", "bincount_scatter", "rows"])
def test_bincount_exact(vocab, n, maxlen, edge, fn, monkeypatch):
    ops = _ops()
    if fn == "rows":
        monkeypatch.setattr(ops, "_scatter_wins", lambda *a: False)
        fn = "bincount"
    idx, ids, prompt, prefill, mask, counts = _bincount_case(vocab, n, maxlen, edge)
    ref_mask, ref_counts = _bincount_ref(idx, ids, prompt, prefill, mask, counts)
    getattr(ops, fn)(idx, ids, prompt, prefill, mask, counts, int(prefill.max()))
    assert torch.equal(mask, ref_mask)
    assert torch.equal(counts, ref_counts)


def test_scatter_rule():
    """One request never takes the rows path; the rows path wins once the
    token updates it takes off the one thread outweigh its fixed work and
    clearing a row per thread, so a larger vocab needs more tokens, more
    threads none less."""
    from helion_mlir_cpu_utils.vllm_sampling_ops import _scatter_wins

    assert _scatter_wins(10**6, 1, 1000, 64)
    assert _scatter_wins(9000, 8, 128256, 64) and not _scatter_wins(
        20000, 8, 128256, 64
    )
    assert _scatter_wins(4000, 64, 32000, 64) and not _scatter_wins(16000, 8, 32000, 64)
    for tokens in (1000, 10000, 100000):
        for n in (2, 8, 64, 200):
            assert _scatter_wins(tokens, n, 32000, 64) <= _scatter_wins(
                tokens, n, 128256, 64
            )
            assert _scatter_wins(tokens, n, 32000, 128) <= _scatter_wins(
                tokens, n, 32000, 64
            )


@kernel_test
@pytest.mark.parametrize("fn", ["bincount", "bincount_scatter", "rows"])
@pytest.mark.parametrize(
    "bad",
    [
        "state-high",
        "state-negative",
        "prompt-negative",
        "prefill-long",
        "prefill-negative",
        "short-lengths",
        "short-counts",
    ],
)
def test_bincount_refuses_indices_out_of_range(fn, bad, monkeypatch):
    """State rows outside any state tensor and lengths past all_token_ids'
    rows raise IndexError (and ValueError), naming the op; writes before
    the raise are allowed (the kernels skip what they flag)."""
    ops = _ops()
    if fn == "rows":
        monkeypatch.setattr(ops, "_scatter_wins", lambda *a: False)
        fn = "bincount"
    idx, ids, prompt, prefill, mask, counts = _bincount_case(1001, 5, 600)
    if bad == "state-high":
        idx[2] = ids.shape[0]
    elif bad == "state-negative":
        idx[0] = -1
    elif bad == "prompt-negative":
        prompt[idx[1]] = -3
    elif bad == "prefill-long":
        prefill[idx[3]] = ids.shape[1] + 1
    elif bad == "prefill-negative":
        prefill[idx[4]] = -1
    elif bad == "short-lengths":
        idx[0] = ids.shape[0] - 1
        prompt, prefill = prompt[:-1], prefill[:-1]
    elif bad == "short-counts":
        idx[0] = ids.shape[0] - 1
        counts = counts[:-1].contiguous()
    with pytest.raises(IndexError, match="bincount") as raised:
        getattr(ops, fn)(idx, ids, prompt, prefill, mask, counts, 600)
    assert isinstance(raised.value, ValueError)
    # In range at the edges: the last state row, a prefill at the row's end.
    idx, ids, prompt, prefill, mask, counts = _bincount_case(1001, 5, 600)
    idx = torch.tensor([ids.shape[0] - 1, 0, 5, 9, 12])
    prefill[0] = ids.shape[1]
    ref_mask, ref_counts = _bincount_ref(idx, ids, prompt, prefill, mask, counts)
    getattr(ops, fn)(idx, ids, prompt, prefill, mask, counts, 600)
    assert torch.equal(mask, ref_mask) and torch.equal(counts, ref_counts)


@kernel_test
def test_expand_idx_mapping_refuses_cu_out_of_range():
    ops = _ops()
    idx = torch.tensor([3, 1, 2], dtype=torch.int32)
    for cu in ([0, 2, 4, 7], [-1, 2, 4, 6], [0, 2, 9, 6]):
        with pytest.raises(IndexError):
            ops.expand_idx_mapping(idx, 6, torch.tensor(cu, dtype=torch.int32), 3)
    exp, pos = ops.expand_idx_mapping(
        idx, 6, torch.tensor([0, 2, 4, 6], dtype=torch.int32), 2
    )
    assert exp.tolist() == [3, 3, 1, 1, 2, 2] and pos.tolist() == [0, 1] * 3


@kernel_test
def test_first_max_users_agree():
    """greedy_argmax and topk_indices (top 1 and further) follow one
    reference: NaN first, then larger values, ties by the lower index, also
    across chunk boundaries and partial tiles."""
    from helion_mlir_cpu_utils import vllm_ops

    ops = _ops()
    g = torch.Generator().manual_seed(17)
    for vocab in (300, 4096, 5000):
        x = torch.randint(0, 3, (6, vocab), generator=g).float()
        x[1] = -INF
        x[2, [7, vocab - 1]] = float("nan")
        x[3, [vocab - 1, 4095 % vocab]] = 9.0
        x[4, ::5] = INF
        x[5, vocab // 2] = float("nan")
        want = first_max_order(x)
        assert torch.equal(vllm_ops.greedy_argmax(x), want[:, 0])
        assert torch.equal(ops.topk_indices(x, 4)[1], want[:, :4])


@kernel_test
def test_expand_idx_mapping():
    ops = _ops()
    g = torch.Generator().manual_seed(9)
    for n in (1, 7, 300):
        idx = torch.randperm(1024, generator=g)[:n].to(torch.int32)
        lens = torch.randint(1, 6, (n,), generator=g)
        cu = torch.zeros(n + 1, dtype=torch.int32)
        cu[1:] = lens.cumsum(0)
        exp, pos = ops.expand_idx_mapping(idx, int(cu[-1]), cu, int(lens.max()))
        assert torch.equal(exp, torch.repeat_interleave(idx, lens))
        assert torch.equal(
            pos, torch.cat([torch.arange(int(x)) for x in lens]).to(torch.int32)
        )
