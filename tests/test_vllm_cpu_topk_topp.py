"""Tests for the top-k / top-p op of helion_mlir_cpu_utils (vLLM's
apply_top_k_top_p_triton as a Helion kernel).

Masks are checked against a sort-based definition in f64 with vLLM's test
criterion: top-k exact, top-p at most 3 kept logits apart per row. The
kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import os
import threading

import pytest
import torch

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1 to run",
)
pytestmark = kernel_test
INF = float("inf")


def _op():
    pytest.importorskip("helion_mlir_backend")
    from helion_mlir_cpu_utils.vllm_topk_topp import apply_top_k_top_p

    return apply_top_k_top_p


def _definition(logits, k, p):
    """Kept mask: vLLM's sort-based reference in f64 with a stable sort."""
    x = logits.double()
    vocab = x.shape[1]
    srt, idx = x.sort(dim=-1, stable=True)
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
SHAPES = [(1, 1024), (8, 32000), (3, 1000), (5, 33), (2, 7), (4, 4099), (70, 1008), (1, 1)]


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
    x = torch.randint(0, 5, (4, 512), generator=torch.Generator().manual_seed(2)).float()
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


def test_inference_mode_both_orders():
    op = _op()
    x, k, p = _inputs(16, 3008, seed=3)
    with torch.inference_mode():
        first = op(x.clone(), k, p)
    second = op(x.clone(), k, p)
    with torch.inference_mode():
        third = op(x.clone(), k, p)
    assert torch.equal(first, second) and torch.equal(first, third)


def test_threads_share_a_shape():
    """Two threads with one shape share a workspace under a lock."""
    op = _op()
    x, k, p = _inputs(16, 3008, seed=4)
    expected = op(x.clone(), k, p)
    results = [None] * 8

    def work(i):
        for _ in range(10):
            results[i] = op(x.clone(), k, p)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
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
