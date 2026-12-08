"""Tests for the top-k / top-p op of helion_mlir_cpu_utils (vLLM's
apply_top_k_top_p_triton as a Helion kernel).

Masks are checked against a sort-based definition in f64 with vLLM's test
criterion: top-k exact, top-p at most 3 kept logits apart per row. The
kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import pytest
import torch
from vllm_cpu_checks import in_threads
from vllm_cpu_checks import inference_orders
from vllm_cpu_checks import kernel_test

pytestmark = kernel_test
INF = float("inf")


def _op():
    pytest.importorskip("helion_mlir_backend")
    from helion_mlir_cpu_utils.vllm_topk_topp import apply_top_k_top_p

    return apply_top_k_top_p


def _definition(logits, k, p):
    """Kept mask: vLLM's sort-based reference in f64, ties ordered so that
    the first ones by position stay (as vLLM's kernel keeps them)."""
    x = logits.double()
    vocab = x.shape[1]
    srt, idx = x.flip(-1).sort(dim=-1, stable=True)
    idx = vocab - 1 - idx
    if k is not None:
        kth = srt.gather(1, (vocab - k.clamp(1, vocab).long())[:, None])
        srt = srt.masked_fill(srt < kth, -INF)
    if p is not None:
        drop = srt.softmax(-1).cumsum(-1) <= 1 - p.double()[:, None]
        drop[:, -1] = False
        srt = srt.masked_fill(drop, -INF)
    return torch.empty_like(x, dtype=torch.bool).scatter_(1, idx, srt != -INF)


def _check(mask, ref, with_p):
    if not with_p:
        assert torch.equal(mask, ref)
    else:
        assert (mask.sum(-1) - ref.sum(-1)).abs().max() <= 3


def _inputs(rows, vocab, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, vocab, generator=g) * 2
    k = torch.randint(1, max(2, min(100, vocab)), (rows,), generator=g)
    k[::3] = vocab
    p = torch.rand(rows, generator=g) * 0.9 + 0.1
    p[1::3] = 1.0
    return x, k, p


# Aligned (vocab a multiple of 256), a multiple of 16 only, ragged (padded
# with -inf in a copy), one logit; rows below, at and above the thread count
# (a second call takes the rows left over).
SHAPES = [
    (1, 1024),
    (8, 32000),
    (3, 1000),
    (5, 33),
    (2, 7),
    (4, 4099),
    (70, 1008),
    (1, 1),
]


@pytest.mark.parametrize("rows,vocab", SHAPES)
@pytest.mark.parametrize("which", ["k", "p", "kp"])
def test_masks(rows, vocab, which):
    op = _op()
    x, k, p = _inputs(rows, vocab)
    k = k if "k" in which else None
    p = p if "p" in which else None
    out = op(x.clone(), k, p)
    _check(out != -INF, _definition(x, k, p), p is not None)
    kept = out != -INF
    assert torch.equal(out[kept], x[kept])


def test_minus_inf_entries():
    """-inf logits (grammar masks) never come back, and a row of them stays."""
    op = _op()
    x, k, p = _inputs(6, 512, seed=1)
    x[1] = -INF
    x[2, ::2] = -INF
    x[3, :500] = -INF
    for kk, pp in ((k, None), (None, p), (k, p)):
        out = op(x.clone(), kk, pp)
        # A -inf logit kept is still -inf in the output.
        _check(out != -INF, _definition(x, kk, pp) & (x > -INF), pp is not None)


def test_ties_at_kth_value_stay():
    """Top-k keeps all of a tie at the k-th value, as the sort-based reference."""
    op = _op()
    x = torch.randint(
        0, 5, (4, 512), generator=torch.Generator().manual_seed(2)
    ).float()
    k = torch.tensor([3, 10, 100, 1])
    out = op(x.clone(), k, None)
    assert torch.equal(out != -INF, _definition(x, k, None))


@pytest.mark.parametrize("which", ["p", "kp"])
def test_ties_at_the_top_p_boundary(which):
    """A tie at the top-p boundary loses the logits a stable ascending
    cumulative sum drops: integer logits, and logits rounded to bf16."""
    op = _op()
    g = torch.Generator().manual_seed(2)
    for x in (
        torch.randint(0, 5, (6, 512), generator=g).float(),
        torch.randn(8, 32000, generator=g).bfloat16().float(),
    ):
        rows = x.shape[0]
        p = torch.rand(rows, generator=g) * 0.8 + 0.1
        k = torch.randint(1, 200, (rows,), generator=g) if which == "kp" else None
        mask = op(x.clone(), k, p) != -INF
        ref = _definition(x, k, p)
        # Same counts per row; positions too, unless an f32 sum lands on
        # the other side of a boundary.
        assert (mask.sum(-1) - ref.sum(-1)).abs().max() <= 1


def test_ties_keep_the_first_by_position():
    """As vLLM's kernel (test_topp_tie_break_deterministic): of a tie at the
    top-p boundary, the first copies by position stay."""
    op = _op()
    x = torch.full((4, 4096), -INF)
    x[:, :1000] = 1.0
    x[:, 1000:2000] = 0.0
    p = torch.full((4,), 0.5)
    kept = (op(x.clone(), None, p) != -INF).nonzero()[:, 1].view(4, -1)
    assert torch.equal(kept, torch.arange(kept.shape[1]).expand_as(kept))
    assert kept.shape[1] == _definition(x, None, p).sum(-1)[0]


@pytest.mark.parametrize("p_value", [1e-9, 0.0, -0.5])
def test_tiny_p_on_a_tied_maximum_keeps_one(p_value):
    """p below the mass of one logit, 0 or negative, with the maximum tied:
    one logit stays, the first, as the reference keeps one."""
    op = _op()
    x = torch.zeros(3, 512)
    x[1, 100:] = -1.0
    x[2] = torch.randn(512, generator=torch.Generator().manual_seed(7))
    x[2, 5] = x[2, 9] = x[2].max() + 1
    p = torch.full((3,), p_value)
    out = op(x.clone(), None, p)
    assert (out != -INF).sum(-1).tolist() == [1, 1, 1]
    assert out[0, 0] == 0 and out[1, 0] == 0 and out[2, 5] == x[2, 5]


# Chunks of 256, 128 (vocab 151936) and 16 (vocab 48); the value early, in
# the last tile, or alone among -inf; with k and p, and with p only.
NAN_CASES = [
    (1024, 17, "kp"),
    (1024, 1023, "p"),
    (151936, 151935, "kp"),
    (151936, 5000, "p"),
    (48, 47, "kp"),
    (48, 3, "p"),
]


@pytest.mark.parametrize("vocab,pos,which", NAN_CASES)
@pytest.mark.parametrize("value", [float("nan"), INF])
def test_nan_and_plus_inf_rows_raise(value, vocab, pos, which):
    """A row with a NaN or +inf stays as it is and the call raises; the
    other rows are masked."""
    op = _op()
    x, k, p = _inputs(4, vocab, seed=8)
    x[2, pos] = value
    kk = torch.full([4], 5) if "k" in which else None
    out = x.clone()
    with pytest.raises(ValueError, match="NaN or \\+inf"):
        op(out, kk, p)
    assert torch.equal(out[2].nan_to_num(), x[2].nan_to_num())
    others = out[[0, 1, 3]] != -INF
    if kk is not None:
        assert (others.sum(-1) <= 5).all()
    _check(
        others,
        _definition(x[[0, 1, 3]], kk if kk is None else kk[[0, 1, 3]], p[[0, 1, 3]]),
        True,
    )


def test_p_one_keeps_logits_that_underflow():
    """p = 1 is off, as in vLLM's kernel, even for logits whose probability
    is 0 in f64 (the sort-based reference drops those)."""
    op = _op()
    x = torch.zeros(2, 256)
    x[:, 1:] = -800.0
    out = op(x.clone(), None, torch.ones(2))
    assert torch.equal(out, x)


def test_top_k_over_the_float_range():
    """Logits near +-FLT_MAX: the bisection's midpoint doesn't overflow."""
    op = _op()
    x = torch.randn(2, 1024, generator=torch.Generator().manual_seed(9)) * 3e37
    x[:, 0] = 3.3e38
    x[:, 1] = -3.3e38
    k = torch.tensor([5, 1])
    out = op(x.clone(), k, None)
    assert torch.equal(out != -INF, _definition(x, k, None))


def test_p_one_is_off():
    """p = 1 masks nothing, as vLLM's kernel (its sort-based reference also
    drops logits whose probability underflows to 0)."""
    op = _op()
    x = torch.zeros(2, 256)
    x[:, 1:] = -200.0
    out = op(x.clone(), None, torch.ones(2))
    assert torch.equal(out, x)


def test_forced_huge_logit_stays():
    """A forced 1e9 logit (thinking budget) survives top-p and top-k."""
    op = _op()
    x, k, p = _inputs(4, 4096, seed=10)
    x[:, 13] = 1e9 / 0.6
    for kk in (None, k):
        out = op(x.clone(), kk, torch.full((4,), 0.95))
        assert (out[:, 13] == x[:, 13]).all()
        assert ((out != -INF).sum(-1) == 1).all()


@pytest.mark.parametrize("vocab", [151936, 262144])
def test_large_vocab(vocab):
    op = _op()
    x, k, p = _inputs(8, vocab, seed=11)
    for kk, pp in ((k, None), (None, p), (k, p)):
        out = op(x.clone(), kk, pp)
        _check(out != -INF, _definition(x, kk, pp), pp is not None)


def test_all_equal_rows_with_top_p():
    op = _op()
    x = torch.full((4, 2048), 0.5)
    p = torch.tensor([0.1, 0.5, 0.9, 0.999])
    for kk in (None, torch.tensor([7, 2048, 100, 1])):
        out = op(x.clone(), kk, p)
        assert torch.equal(out != -INF, _definition(x, kk, p))


def test_k_below_one_acts_as_one():
    op = _op()
    x, _, _ = _inputs(3, 1024, seed=12)
    out = op(x.clone(), torch.tensor([0, -5, 1]), None)
    assert ((out != -INF).sum(-1) == 1).all()


def test_row_strided_logits_masked_in_place():
    """As vLLM (test_noncontiguous_logits_match_contiguous): rows with a
    stride are masked in place and the view is returned."""
    op = _op()
    backing = torch.full((16, 4104), -1000.0)
    logits = backing[:, :4096]
    logits.copy_(
        torch.linspace(10.0, -10.0, 4096)[None, :] + torch.arange(16.0)[:, None] / 1000
    )
    source = logits.clone()
    k = torch.full((16,), 154, dtype=torch.int32)
    p = torch.full((16,), 0.95)
    out = op(logits, k, p)
    assert out.data_ptr() == logits.data_ptr() and not out.is_contiguous()
    assert torch.equal(torch.isfinite(out), torch.isfinite(op(source.clone(), k, p)))
    assert (backing[:, 4096:] == -1000.0).all()


def test_interface_arguments():
    op = _op()
    x, k, p = _inputs(4, 1024, seed=13)
    assert torch.equal(
        op(x.clone(), k, p, has_topp_only_rows=False), op(x.clone(), k, p)
    )
    assert torch.equal(
        op(x.clone(), k, p, mask_value=float("-inf")), op(x.clone(), k, p)
    )
    with pytest.raises(ValueError, match="mask_value"):
        op(x.clone(), k, p, mask_value=-1e9)


def test_threads_follow_openmp(monkeypatch):
    """Workers are OpenMP's thread count (OMP_NUM_THREADS), which runs the
    kernel's grid, not torch's."""
    from helion_mlir_cpu_utils import vllm_topk_topp as M

    op = _op()
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    seen = []
    run_block = M._run_block

    def spy(logits, k, p, workers, per):
        seen.append((workers, per))
        return run_block(logits, k, p, workers, per)

    monkeypatch.setattr(M, "_run_block", spy)
    try:
        x, k, p = _inputs(16, 1024, seed=14)
        op(x.clone(), k, p)
        assert seen == [(4, 4)]
    finally:
        torch.set_num_threads(before)


def test_cache_is_bounded(monkeypatch):
    from helion_mlir_cpu_utils import vllm_topk_topp as M
    from helion_mlir_cpu_utils.vllm_prepared import Prepared

    op = _op()
    monkeypatch.setattr(M, "_ENTRIES", Prepared(max_entries=2))
    for vocab in (64, 80, 96):
        op(torch.randn(1, vocab), torch.tensor([3]), None)
    assert len(M._ENTRIES) <= 2


def test_threads_with_different_shapes():
    op = _op()
    inputs = [_inputs(rows, 2048, seed=20 + rows) for rows in (3, 16, 70)]
    expected = [op(x.clone(), k, p) for x, k, p in inputs]
    results = {}

    def work(i):
        x, k, p = inputs[i % 3]
        for _ in range(5):
            results[i] = op(x.clone(), k, p)

    in_threads(work, [(i,) for i in range(6)])
    assert all(torch.equal(results[i], expected[i % 3]) for i in range(6))


def test_k_and_p_disabled():
    op = _op()
    x, _, _ = _inputs(4, 256)
    assert torch.equal(op(x.clone(), None, None), x)
    assert torch.equal(op(x.clone(), torch.full([4], 256), torch.ones(4)), x)
    assert torch.equal(op(x.clone(), torch.full([4], 10**6), None), x)


@pytest.mark.parametrize(
    "args,message",
    [
        ((torch.randn(4, 8).double(), None, torch.ones(4)), "float32"),
        ((torch.randn(4, 8), torch.ones(3, dtype=torch.int32), None), r"\[4\]"),
        ((torch.randn(4, 8), torch.ones(4), None), "integer"),
        ((torch.randn(4, 8), None, torch.ones(4, dtype=torch.int32)), "float tensor"),
        ((torch.randn(2, 4, 8), None, None), "batch, vocab"),
    ],
)
def test_refuses(args, message):
    with pytest.raises(ValueError, match=message):
        _op()(*args)


def test_non_contiguous_returns_masked_copy():
    op = _op()
    x = torch.randn(64, 2000).t()
    k = torch.full([2000], 5)
    out = op(x, k, None)
    assert out.is_contiguous()
    assert torch.equal(out != -INF, _definition(x.contiguous(), k, None))


@pytest.mark.parametrize("first_inference", [True, False])
def test_inference_mode_both_orders(first_inference):
    op = _op()
    # A vocab of its own per order, so that each order prepares afresh.
    x, k, p = _inputs(16, 3008 if first_inference else 3024, seed=3)
    results = []
    inference_orders(lambda mode: results.append(op(x.clone(), k, p)), first_inference)
    assert all(torch.equal(r, results[0]) for r in results)


def test_threads_share_a_shape():
    """Two threads with one shape share a workspace under a lock."""
    op = _op()
    x, k, p = _inputs(16, 3008, seed=4)
    expected = op(x.clone(), k, p)
    results = [None] * 8

    def work(i):
        for _ in range(10):
            results[i] = op(x.clone(), k, p)

    in_threads(work, [(i,) for i in range(8)])
    assert all(torch.equal(r, expected) for r in results)


def test_a_bad_call_fixes_nothing():
    """A refused call, then a call of another shape, then the first shape."""
    op = _op()
    x, k, p = _inputs(16, 3008, seed=5)
    expected = op(x.clone(), k, p)
    with pytest.raises(ValueError):
        op(x.clone(), k[:3], p)
    y, k2, p2 = _inputs(8, 3008, seed=6)
    op(y.clone(), k2, p2)
    assert torch.equal(op(x.clone(), k, p), expected)


def test_any_batch_one_compile_per_vocab():
    """The batch is a runtime size: many batch sizes of one vocab share one
    kernel and its prepared native call, with right masks."""
    from helion_mlir_cpu_utils import vllm_topk_topp as M

    op = _op()
    vocab = 2048
    for rows in (1, 2, 3, 7, 16, 17, 70, 3):
        x, k, p = _inputs(rows, vocab, seed=40 + rows)
        out = op(x.clone(), k, p)
        _check(out != -INF, _definition(x, k, p), True)
        kept = out != -INF
        assert torch.equal(out[kept], x[kept])
    entries = {key[1]: e for key, e in M._ENTRIES.items() if key[0] == vocab}
    # One compile for any batch, one for single-worker calls (one row).
    assert set(entries) == {False, True}
    for e in entries.values():
        assert e.native and e.call.native_calls > 0
