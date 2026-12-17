"""Tests for the kernels of vLLM's ``Gemma4DecoderLayer`` with a mixture of
experts: ``norm_add_norms``, ``moe_tail`` and ``ScaledRouter``.

The norms, adds and the scalar are checked to be f64's values rounded once to
bf16; the router against vLLM's ``gemma4_routing_function_torch`` in f64 with
ties to the lowest expert. The kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import pytest
import torch
from vllm_cpu_checks import first_max_order
from vllm_cpu_checks import kernel_test

EPS = 1e-6
# Widths: small, one that 64 does not divide, gemma-4-26B-A4B's.
CASES = [
    (n, rows)
    for n, counts in (
        (256, (1, 2, 5, 17, 100)),
        (1056, (1, 16, 40)),
        (2816, (1, 16, 33, 514)),
    )
    for rows in counts
]


def _bf16(*shape, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)


def _norm64(x, weight=None):
    x = x.double()
    v = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)
    return v if weight is None else v * weight.double()


def _rounded_once(got, ref):
    """Whether bf16 ``got`` is f64 ``ref`` rounded once (but for a few next to a
    tie, off by one; see test_vllm_cpu_gemma4_layer.py)."""
    want = ref.to(torch.bfloat16)
    bits = [t.view(torch.int16).int() for t in (got, want)]
    off = (bits[0] - bits[1]).abs()
    off = off[want.abs() > 2**-12 * want.abs().max()]
    return int(off.max()) <= 1 and float((off != 0).double().mean()) < 2e-3


@kernel_test
@pytest.mark.parametrize(("n", "rows"), CASES)
def test_norm_add_norms(n, rows):
    """Two calls (the second runs the prepared call) with new values; the
    inputs are left as they were."""
    from helion_mlir_cpu_utils.vllm_gemma4_moe import norm_add_norms

    weight = _bf16(n, seed=1).abs() + 0.5
    nexts = (
        _bf16(n, seed=2).abs().float() + 0.25,
        _bf16(n, seed=3).float(),
        torch.randn(n, generator=torch.Generator().manual_seed(4)) * n**-0.5,
    )
    for seed in range(2):
        x, residual = (
            _bf16(rows, n, seed=10 + seed),
            _bf16(rows, n, scale=3.0, seed=20 + seed),
        )
        kept = x.clone(), residual.clone()
        total, *outs = norm_add_norms(x, residual, weight, nexts, EPS)
        want = _norm64(x, weight) + residual.double()
        assert _rounded_once(total, want)
        for out, w in zip(outs, nexts):
            assert _rounded_once(out, _norm64(want, w))
        assert torch.equal(x, kept[0]) and torch.equal(residual, kept[1])


@kernel_test
@pytest.mark.parametrize(("n", "rows"), CASES)
@pytest.mark.parametrize("scalar", [0.0476, 1.0, 10.4375])
def test_moe_tail(n, rows, scalar):
    from helion_mlir_cpu_utils.vllm_gemma4_moe import moe_tail

    weights = tuple(_bf16(n, seed=s).abs() + 0.25 for s in (1, 2, 3))
    s = torch.tensor([scalar], dtype=torch.bfloat16)
    for seed in range(2):
        m, e = _bf16(rows, n, seed=10 + seed), _bf16(rows, n, scale=0.1, seed=20 + seed)
        residual = _bf16(rows, n, scale=3.0, seed=30 + seed)
        out = moe_tail(m, e, residual, weights, s, EPS)
        mixed = _norm64(m, weights[0]) + _norm64(e, weights[1])
        want = (_norm64(mixed, weights[2]) + residual.double()) * s.double()
        assert _rounded_once(out, want)


def test_refusals():
    from helion_mlir_cpu_utils.vllm_gemma4_moe import moe_tail
    from helion_mlir_cpu_utils.vllm_gemma4_moe import norm_add_norms

    x, w = _bf16(3, 64), _bf16(64)
    nexts = (w.float(),) * 3
    s = torch.ones(1, dtype=torch.bfloat16)
    for bad in (
        lambda: norm_add_norms(x, x[:2], w, nexts, EPS),
        lambda: norm_add_norms(x, x, w.float(), nexts, EPS),
        lambda: norm_add_norms(x, x, w, (w,) * 3, EPS),
        lambda: norm_add_norms(x, x, w, nexts[:2], EPS),
        lambda: moe_tail(x, x, x.float(), (w,) * 3, s, EPS),
        lambda: moe_tail(x, x, x, (w,) * 2, s, EPS),
        lambda: moe_tail(x, x, x, (w,) * 3, s.float(), EPS),
    ):
        with pytest.raises(ValueError):
            bad()


@kernel_test
def test_no_rows():
    from helion_mlir_cpu_utils.vllm_gemma4_moe import moe_tail
    from helion_mlir_cpu_utils.vllm_gemma4_moe import norm_add_norms

    x, w = _bf16(0, 64), _bf16(64)
    assert all(
        t.shape == (0, 64) for t in norm_add_norms(x, x, w, (w.float(),) * 3, EPS)
    )
    s = torch.ones(1, dtype=torch.bfloat16)
    assert moe_tail(x, x, x, (w,) * 3, s, EPS).shape == (0, 64)


def _gemma4_routing64(logits, k, scale):
    """vLLM's gemma4_routing_function_torch in f64, ties to the lowest expert."""
    p = torch.softmax(logits.double(), -1)
    i = first_max_order(p)[:, :k]
    v = p.gather(1, i)
    return v / v.sum(-1, keepdim=True) * scale.double()[i], i


@kernel_test
@pytest.mark.parametrize(
    ("t", "e", "k"), [(1, 128, 8), (37, 128, 8), (130, 64, 6), (5, 8, 8)]
)
def test_router(t, e, k):
    from helion_mlir_cpu_utils.vllm_gemma4_moe import ScaledRouter

    gate = _bf16(e, 256, scale=1 / 16, seed=3)
    scale = _bf16(e, seed=5).abs() + 0.5
    router = ScaledRouter(gate, k, scale)
    for seed in range(2):
        x = _bf16(t, 256, seed=6 + seed)
        tw, tid = router(x)
        w, i = _gemma4_routing64((x @ gate.t()), k, scale)
        assert tid.dtype == torch.int32 and tw.dtype == torch.float32
        assert torch.equal(tid.long(), i)
        torch.testing.assert_close(tw.double(), w, atol=1e-6, rtol=1e-5)


@kernel_test
def test_router_ties_go_to_the_lowest_expert():
    from helion_mlir_cpu_utils.vllm_gemma4_moe import ScaledRouter

    scale = torch.arange(1, 9, dtype=torch.bfloat16)
    router = ScaledRouter(torch.zeros((8, 64), dtype=torch.bfloat16), 3, scale)
    logits = torch.zeros((3, 8), dtype=torch.bfloat16)
    logits[1, 3] = 1
    logits[2] = torch.tensor([1, 2, 2, 2, 0, 0, 2, 1])
    tw, tid = router.topk(logits)
    assert tid.tolist() == [[0, 1, 2], [3, 0, 1], [1, 2, 3]]
    torch.testing.assert_close(tw[0], torch.tensor([1.0, 2.0, 3.0]) / 3)


def test_router_refusals():
    from helion_mlir_cpu_utils.vllm_gemma4_moe import ScaledRouter

    gate = torch.zeros((8, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        ScaledRouter(gate, 9, torch.ones(8))
    with pytest.raises(ValueError):
        ScaledRouter(gate, 2, torch.ones(7))


def _run_form(form, values: dict, fallback: bool = False) -> None:
    """A form's call, its str args from ``values`` (its fallback on a
    refusal, or with ``fallback``): what a caller's sequence does."""
    from helion_mlir_cpu_utils.vllm_prepared import REFUSED

    args = [values[a] if isinstance(a, str) else a for a in form.args]
    if fallback or form.call(*args) is REFUSED:
        form.fallback(*args)


@kernel_test
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("rows", [1, 3, 16])
def test_forms_give_the_calls_bits(rows, fallback):
    """The norms', tail's and router's forms, run with arguments bound once
    and in place, give the calls' bits; so do their fallbacks, called
    directly."""
    from helion_mlir_cpu_utils import vllm_gemma4_moe as G

    n, e, k = 256, 16, 4
    x, res = _bf16(rows, n, seed=1), _bf16(rows, n, seed=2)
    w = _bf16(n, seed=3)
    nexts = tuple(_bf16(n, seed=4 + i).float() for i in range(3))
    tails = tuple(_bf16(n, seed=8 + i) for i in range(3))
    scalar = torch.tensor([0.5], dtype=torch.bfloat16)
    router = G.ScaledRouter(_bf16(e, n, seed=11), k, torch.rand(e) + 0.5)
    made = G.norm_add_norms(x, res, w, nexts, EPS)
    tail = G.moe_tail(made[1], made[2], made[0], tails, scalar, EPS)
    tw, tid = router.topk(_bf16(rows, e, seed=12))
    norms = G.norm_add_norms_form(n, EPS, w, nexts)
    tailf = G.moe_tail_form(n, EPS, tails, scalar)
    top = router.form(rows)
    assert None not in (norms, tailf, top)
    outs = [torch.empty_like(x) for _ in range(5)]
    kw, kid = torch.empty_like(tw), torch.empty_like(tid)
    values = {
        "x": x,
        "residual": res,
        "total": outs[0],
        "out1": outs[1],
        "out2": outs[2],
        "out3": outs[3],
    }
    _run_form(norms, values, fallback)
    for got, want in zip(outs[:4], made):
        assert torch.equal(got, want)
    _run_form(
        tailf,
        {"mlp": made[1], "experts": made[2], "residual": made[0], "out": outs[4]},
        fallback,
    )
    assert torch.equal(outs[4], tail)
    logits = _bf16(rows, e, seed=12)
    _run_form(top, {"logits": logits, "topk_weights": kw, "topk_ids": kid}, fallback)
    assert torch.equal(kw, tw) and torch.equal(kid, tid)
