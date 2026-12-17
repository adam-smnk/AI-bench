"""Tests for the bf16 fused MoE experts and the MoE router of the vllm_cpu suite:
``helion_mlir_cpu_utils.vllm_moe.PrepackedMoE`` (the form of vLLM's
``cpu_prepack_moe_weight`` and ``cpu_fused_moe``) and ``MoERouter``.

The experts are checked against f64 with ``test_cpu_fused_moe.py``'s bf16
tolerance at its shapes (small ones here; the harness runs all 216 x86 test ids
against vLLM's own criterion) and at the edges of the routing: experts without
tokens, all tokens on one expert, one token, top-k equal to E and to 1, an
unaligned intermediate size. The router is checked against torch's routing with
ties to the lowest expert. The kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import threading

import pytest
import torch
import torch.nn.functional as F
from vllm_cpu_checks import first_max_order
from vllm_cpu_checks import kernel_test

ATOL, RTOL = 1e-3, 1.6e-2  # get_default_atol/rtol(bf16) of vLLM's MoE test


def _weights(e, h, i, bias, seed=0):
    g = torch.Generator().manual_seed(seed)
    w13 = torch.randn((e, 2 * i, h), generator=g, dtype=torch.bfloat16) / (0.5 * h**0.5)
    w2 = torch.randn((e, h, i), generator=g, dtype=torch.bfloat16) / (0.5 * i**0.5)
    b13 = b2 = None
    if bias:
        b13 = torch.randn((e, 2 * i), generator=g, dtype=torch.bfloat16) / (
            0.5 * (2 * i) ** 0.5
        )
        b2 = torch.randn((e, h), generator=g, dtype=torch.bfloat16) / (0.5 * h**0.5)
    return w13, w2, b13, b2


def _ref64(x, w13, w2, b13, b2, tw, tid, act):
    """f64 math; the activation's output rounded to bf16, as vLLM's kernel and
    its test's reference do."""
    out = torch.zeros(x.shape, dtype=torch.float64)
    for e in range(w13.shape[0]):
        tok, slot = (tid == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        gu = x[tok].double() @ w13[e].double().t()
        if b13 is not None:
            gu = gu + b13[e].double()
        if act == "swigluoai":
            g, u = gu[:, ::2].clamp(max=7.0), gu[:, 1::2].clamp(-7.0, 7.0)
            a = (u + 1) * g * torch.sigmoid(1.702 * g)
        else:
            d = gu.shape[-1] // 2
            fn = {
                "silu": F.silu,
                "gelu": F.gelu,
                "gelu_tanh": lambda v: F.gelu(v, approximate="tanh"),
            }
            a = fn[act](gu[:, :d]) * gu[:, d:]
        y = a.to(torch.bfloat16).double() @ w2[e].double().t()
        if b2 is not None:
            y = y + b2[e].double()
        out.index_add_(0, tok, tw[tok, slot].double().unsqueeze(-1) * y)
    return out


def _routing(t, e, k, seed=1):
    g = torch.Generator().manual_seed(seed)
    tw, tid = torch.topk(torch.softmax(torch.randn((t, e), generator=g), -1), k)
    return tw.contiguous(), tid.to(torch.int32).contiguous()


def _check(out, ref):
    torch.testing.assert_close(out.double(), ref, atol=ATOL, rtol=RTOL)


def _run(t, e, h, i, k, act="silu", bias=False, tw=None, tid=None):
    from helion_mlir_cpu_utils.vllm_moe import PrepackedMoE

    w13, w2, b13, b2 = _weights(e, h, i, bias)
    x = (
        torch.randn((t, h), generator=torch.Generator().manual_seed(2)) / (0.5 * h**0.5)
    ).to(torch.bfloat16)
    if tid is None:
        tw, tid = _routing(t, e, k)
    out = torch.empty_like(x)
    moe = PrepackedMoE(w13, w2, b13, b2, act)
    assert moe(out, x, tw, tid) is out
    _check(out, _ref64(x, w13, w2, b13, b2, tw, tid, act))
    return moe, x, tw, tid, out


@kernel_test
@pytest.mark.parametrize("act", ["silu", "swigluoai", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("t", [1, 64])
def test_activations_and_bias(act, bias, t):
    _run(t, 8, 128, 128, 4, act, bias)


@kernel_test
@pytest.mark.parametrize("act", ["silu", "swigluoai"])
def test_bias_at_32_row_tiles(act):
    """128 tokens x 4 over 8 experts take 32-row tiles, as many rows as the
    gate/up panel's columns (Helion's Triton code added the bias along the
    rows there unless its broadcast dim was spelled out). Error over
    max|ref| within 2^-7, besides vLLM's criterion."""
    moe, x, tw, tid, out = _run(128, 8, 128, 128, 4, act, True)
    from helion_mlir_cpu_utils.vllm_moe import _PANEL_UP

    assert moe._forms[(128, 4)].tm == _PANEL_UP == 32
    w13, w2, b13, b2 = _weights(8, 128, 128, True)
    ref = _ref64(x, w13, w2, b13, b2, tw, tid, act)
    assert (out.double() - ref).abs().max() <= ref.abs().max() / 128


@kernel_test
@pytest.mark.parametrize("t", [5, 37, 256])
def test_partial_row_tiles(t):
    """Token counts whose experts end in partial 16- and 32-row tiles; 256 rows
    take the parallel sort and gather."""
    _run(t, 8, 128, 64, 4)


@kernel_test
def test_unaligned_intermediate_size():
    """vLLM's unaligned test: I = 176 is padded with zeros to 192."""
    _run(64, 8, 128, 176, 4, "gelu", True)


@kernel_test
@pytest.mark.parametrize("k", [1, 8])
def test_top_k_one_and_all(k):
    _run(9, 8, 64, 64, k)


@kernel_test
@pytest.mark.parametrize("t", [3, 300])
def test_all_tokens_on_one_expert(t):
    """Every other expert has no tokens; one has all of them (k = 1)."""
    tid = torch.full((t, 1), 5, dtype=torch.int32)
    tw = torch.rand((t, 1))
    _run(t, 8, 128, 64, 1, tw=tw, tid=tid)


@kernel_test
def test_experts_without_tokens():
    """64 experts, two tokens of top-2: at least 60 have none."""
    _run(2, 64, 64, 64, 2)


@kernel_test
@pytest.mark.parametrize("t", [1, 10])
def test_expert_groups_for_fewer_entries_than_experts(t, monkeypatch):
    """Fewer entries than experts (4 or 40 of 64) take the (panel, group)
    grid; it equals the grid of one expert per group, the (panel, expert)
    grid, bit for bit. The grids are those of 64 threads: with a few threads
    all experts are one group."""
    from helion_mlir_cpu_utils import vllm_moe as M

    monkeypatch.setattr(M, "omp_threads", lambda: 64)
    monkeypatch.setattr(M, "_SLOT_GRID", False)
    moe, x, tw, tid, out = _run(t, 64, 1024, 512, 4)
    assert moe._forms[(t, 4)]._groups(M._PANEL_UP, moe.inter) > 1
    monkeypatch.setattr(M._Form, "_groups", lambda self, panel, n: 1)
    grid = M.PrepackedMoE(*_weights(64, 1024, 512, False))
    out2 = torch.empty_like(out)
    grid(out2, x, tw, tid)
    assert torch.equal(out, out2)


def _skewed(t, e, k, kind, seed=3, s=1.5):
    """Routing as a model's router gives it: ``zipf`` draws each token's k
    experts with probabilities ~ 1 / rank^s over a shuffled order (s 0:
    uniform); ``hot`` puts one expert in every token's first slot."""
    g = torch.Generator().manual_seed(seed)
    if kind == "zipf":
        p = (torch.arange(e, dtype=torch.float64) + 1) ** -s
        p = p[torch.randperm(e, generator=g)].float()
        tid = torch.multinomial(p.expand(t, e), k, replacement=False, generator=g)
    else:
        rest = torch.rand((t, e - 1), generator=g).argsort(-1)[:, : k - 1] + 1
        tid = torch.cat([torch.zeros((t, 1), dtype=torch.long), rest], 1)
    tw = torch.softmax(torch.randn((t, k), generator=g), -1)
    return tw.contiguous(), tid.to(torch.int32).contiguous()


def test_row_staging_rule():
    """The task grids' up GEMM stages row tiles up to 512 KiB of bf16."""
    from helion_mlir_cpu_utils import vllm_moe as M

    assert M._stage_rows(32, 8192) and M._stage_rows(16, 16384)
    assert not M._stage_rows(32, 8224) and not M._stage_rows(16, 16416)


def test_entry_grids_rule():
    """The (panel, entry) grids up to one entry per eight experts."""
    from helion_mlir_cpu_utils import vllm_moe as M

    assert M._slot_grid(16, 128) and M._slot_grid(8, 64)
    assert not M._slot_grid(32, 128) and not M._slot_grid(12, 64)


@kernel_test
@pytest.mark.parametrize(
    ("t", "kind", "act", "bias", "forced"),
    [
        (1, "uniform", "gelu_tanh", False, False),
        (2, "zipf", "silu", True, False),
        (2, "hot", "gelu_tanh", False, False),
        (16, "zipf", "silu", False, True),
        (16, "hot", "gelu_tanh", True, True),
    ],
)
def test_entry_grids_equal_the_expert_groups(t, kind, act, bias, forced, monkeypatch):
    """Few entries (4 or 8 of 64 experts, top-4) take the (panel, entry)
    grids; right against f64 and equal to the (panel, group) grids of 64
    threads bit for bit, for uniform, skewed and one-hot-expert routings.
    At 16 tokens (taken by force) experts have several entries."""
    from helion_mlir_cpu_utils import vllm_moe as M

    e, h, i, k = 64, 1024, 512, 4
    monkeypatch.setattr(M, "omp_threads", lambda: 64)
    if forced:
        monkeypatch.setattr(M, "_slot_grid", lambda entries, experts: True)
    if kind == "uniform":
        tw, tid = _routing(t, e, k)
    else:
        tw, tid = _skewed(t, e, k, kind)
    moe, x, tw, tid, out = _run(t, e, h, i, k, act=act, bias=bias, tw=tw, tid=tid)
    assert moe._forms[(t, k)].slots
    monkeypatch.setattr(M, "_SLOT_GRID", False)
    groups = M.PrepackedMoE(*_weights(e, h, i, bias), act=act)
    out2 = torch.empty_like(out)
    groups(out2, x, tw, tid)
    form = groups._forms[(t, k)]
    assert not form.slots and form._groups(M._PANEL_UP, groups.inter) > 0
    assert torch.equal(out, out2)


def _task_grids_against_groups(moe, groups, x, tw, tid, monkeypatch):
    """``moe``'s output (task grids) and ``groups``' (the expert groups'
    grids, ``_TASK_GRID`` off) for one routing."""
    from helion_mlir_cpu_utils import vllm_moe as M

    outs = []
    for handle, on in ((moe, True), (groups, False)):
        monkeypatch.setattr(M, "_TASK_GRID", on)
        out = torch.empty_like(x)
        handle(out, x, tw, tid)
        outs.append(out)
    t, k = tid.shape
    assert moe._forms[(t, k)].tasks is not None
    assert groups._forms[(t, k)].tasks is None
    return outs


@kernel_test
@pytest.mark.parametrize("t", [100, 514, 1500, 2048])
def test_uneven_routing_at_uneven_token_counts(t, monkeypatch):
    """Skewed and one-hot-expert routings at uneven token counts (16
    experts, top-4; the task grids for more entries than experts): right
    against f64, and equal to the expert groups' grids bit for bit."""
    from helion_mlir_cpu_utils import vllm_moe as M

    e, h, i, k = 16, 128, 64, 4
    w13, w2, _, _ = _weights(e, h, i, False)
    x = (
        torch.randn((t, h), generator=torch.Generator().manual_seed(2)) / (0.5 * h**0.5)
    ).to(torch.bfloat16)
    moe, groups = M.PrepackedMoE(w13, w2), M.PrepackedMoE(w13, w2)
    for kind in ("zipf", "hot"):
        tw, tid = _skewed(t, e, k, kind)
        out, out2 = _task_grids_against_groups(moe, groups, x, tw, tid, monkeypatch)
        _check(out, _ref64(x, w13, w2, None, None, tw, tid, "silu"))
        assert torch.equal(out, out2)


@kernel_test
@pytest.mark.parametrize("t", [16, 100, 514, 1500, 2048])
def test_uneven_routing_and_task_grids(t, monkeypatch):
    """The task grids (the table of the busy tasks, dynamic schedule) at
    even, Zipf 1 and 1.5 and one-hot-expert routings and uneven token counts
    (16 experts, top-8, tasks of several panels as with 16 threads): right
    against f64, and equal to the expert groups' grids bit for bit."""
    from helion_mlir_cpu_utils import vllm_moe as M

    monkeypatch.setattr(M, "omp_threads", lambda: 16)
    e, h, i, k = 16, 256, 192, 8
    w13, w2, _, _ = _weights(e, h, i, False)
    x = (
        torch.randn((t, h), generator=torch.Generator().manual_seed(2)) / (0.5 * h**0.5)
    ).to(torch.bfloat16)
    moe, groups = M.PrepackedMoE(w13, w2), M.PrepackedMoE(w13, w2)
    for kind, s in (("zipf", 0.0), ("zipf", 1.0), ("zipf", 1.5), ("hot", 0.0)):
        tw, tid = _skewed(t, e, k, kind, s=s)
        out, out2 = _task_grids_against_groups(moe, groups, x, tw, tid, monkeypatch)
        assert [g for g, _, _ in moe._forms[(t, k)].tasks] == [3, 2]
        _check(out, _ref64(x, w13, w2, None, None, tw, tid, "silu"))
        assert torch.equal(out, out2)


@kernel_test
@pytest.mark.parametrize(
    ("t", "kind"),
    [(37, "none"), (514, "zipf"), (128, "worst"), (2048, "worst"), (2048, "hot")],
)
def test_task_grids_pack_the_experts_tiles(t, kind, monkeypatch):
    """The task grids pack the experts' row tiles in expert order: the
    offsets are the tile counts summed, the buffers hold the bound of at most
    one partial tile per expert and every row the call writes lies below the
    tiles' sum. Experts without entries (``none``: half of them), skewed
    routing, all experts with a partial last tile at the most tiles the
    bound allows (``worst``, 16-row tiles at 128 tokens, 32-row tiles at
    2048), one expert in every token (``hot``); right against f64 and equal
    to the expert groups' grids bit for bit."""
    from helion_mlir_cpu_utils import vllm_moe as M

    monkeypatch.setattr(
        M,
        "_SCRATCH",
        [torch.empty(0, dtype=torch.bfloat16), torch.empty(0, dtype=torch.float32), 0],
    )
    e, h, i, k = 16, 128, 64, 4
    if kind == "none":
        tw, tid = _routing(t, e // 2, k)
        tid = (tid * 2).contiguous()
    elif kind == "worst" and t * k <= 32 * e:
        # 16-row tiles; per expert 16 m + 1 entries, at most t each.
        tw, _ = _routing(t, e, k)
        rest, per = (t * k - e) // 16, []
        assert (t * k - e) % 16 == 0
        for _ in range(e):
            m = min(rest, (t - 1) // 16)
            per.append(16 * m + 1)
            rest -= m
        ids = torch.cat([torch.full((n,), x) for x, n in enumerate(per)])
        tid = ids.view(k, t).t().to(torch.int32).contiguous()
        assert all(len(set(r.tolist())) == k for r in tid)
    elif kind == "worst":
        # 32-row tiles; per expert 32 m + 1 entries but for the last expert.
        tw, _ = _routing(t, e, k)
        per = [(t * k // e // 32 - 1) * 32 + 1] * (e - 1)
        per.append(t * k - sum(per))
        ids = torch.cat([torch.full((n,), x) for x, n in enumerate(per)])
        # Token r's ids are ids[j * t + r]: distinct, each run is below t.
        tid = ids.view(k, t).t().to(torch.int32).contiguous()
        assert all(len(set(r.tolist())) == k for r in tid)
    else:
        tw, tid = _skewed(t, e, k, kind)
    w13, w2, _, _ = _weights(e, h, i, False)
    x = (
        torch.randn((t, h), generator=torch.Generator().manual_seed(2)) / (0.5 * h**0.5)
    ).to(torch.bfloat16)
    moe, groups = M.PrepackedMoE(w13, w2), M.PrepackedMoE(w13, w2)
    out, out2 = _task_grids_against_groups(moe, groups, x, tw, tid, monkeypatch)
    _check(out, _ref64(x, w13, w2, None, None, tw, tid, "silu"))
    assert torch.equal(out, out2)
    # (The expert groups' call grew the shared storage: moe's next call makes
    # its form again, on the grown storage.)
    monkeypatch.setattr(M, "_TASK_GRID", True)
    out3 = torch.empty_like(out)
    moe(out3, x, tw, tid)
    form = moe._forms[(t, k)]
    assert form.tasks is not None
    cnt = torch.bincount(tid.view(-1).long(), minlength=e)
    tiles = (cnt + form.tm - 1) // form.tm
    assert torch.equal(form.ntile.long(), tiles)
    assert torch.equal(form.off.long(), torch.cumsum(tiles, 0) - tiles)
    bound = min(e * form.nt, (t * k + e * (form.tm - 1)) // form.tm)
    assert form.hs.shape[0] == form.ys.shape[0] == bound * form.tm
    if kind == "worst":
        assert int(tiles.sum()) == bound
    # The rows past the tiles' sum are never written: a call over sentinels
    # leaves them.
    used = int(tiles.sum()) * form.tm
    form.hs[used:] = 7.0
    form.ys[used:] = 7.0
    moe(out3, x, tw, tid)
    assert torch.equal(out3, out)
    assert (form.hs[used:] == 7.0).all() and (form.ys[used:] == 7.0).all()


@kernel_test
@pytest.mark.parametrize(
    ("threads", "h", "bias"),
    [
        (16, 1056, False),
        (2, 256, False),
        (64, 256, False),
        (16, 8192, False),
        (16, 8448, True),
    ],
)
def test_task_grids_share_the_gathered_rows(threads, h, bias, monkeypatch):
    """The up GEMM of the task grids gathers a row tile once for all the
    panels of its task: tasks of one panel (64 threads), of 3 and of all
    panels (2 threads), a K of 33 AMX steps (H 1056), partial row tiles
    (T 100), the largest tile staged on the worker threads (32 rows of H
    8192); a row tile too large to stage (H 8448, with biases) gathers per
    K chunk; right against f64 and equal to the expert groups' grids bit
    for bit."""
    from helion_mlir_cpu_utils import vllm_moe as M

    monkeypatch.setattr(M, "omp_threads", lambda: threads)
    e, i, k, t = 16, 192, 8, 100
    w13, w2, b13, b2 = _weights(e, h, i, bias)
    x = (
        torch.randn((t, h), generator=torch.Generator().manual_seed(2)) / (0.5 * h**0.5)
    ).to(torch.bfloat16)
    moe = M.PrepackedMoE(w13, w2, b13, b2)
    groups = M.PrepackedMoE(w13, w2, b13, b2)
    tw, tid = _skewed(t, e, k, "zipf", s=1.0)
    out, out2 = _task_grids_against_groups(moe, groups, x, tw, tid, monkeypatch)
    form = moe._forms[(t, k)]
    # (H 8192 and 8448: the L2 holds one panel next to the row tile.)
    want = 1 if h > 4096 else {16: 3, 2: 6, 64: 1}[threads]
    assert form.tasks[0][0] == want
    up = form.kernels(moe)[3][0].fn
    staged = M._stage_rows(form.tm, h)
    assert form.tm == 32 and staged == (h <= 8192)
    assert up is (M._moe_up_busy if staged else M._moe_up_busy_chunked)
    _check(out, _ref64(x, w13, w2, b13, b2, tw, tid, "silu"))
    assert torch.equal(out, out2)


@kernel_test
def test_calls_with_other_routings_reuse_nothing_stale():
    """A second call with other ids on the same buffers: no row of the first
    routing is read (the sort rewrites the counts and ranks)."""
    moe, x, tw, tid, out = _run(37, 8, 128, 64, 4)
    tw2, tid2 = _routing(37, 8, 4, seed=7)
    moe(out, x, tw2, tid2)
    _check(out, _ref64(x, *_weights(8, 128, 64, False), tw2, tid2, "silu"))


@kernel_test
def test_inference_mode_both_orders_and_strided_out():
    moe, x, tw, tid, out = _run(17, 8, 64, 64, 2)
    want = out.clone()
    with torch.inference_mode():
        x2, tw2, tid2 = x.clone(), tw.clone(), tid.clone()
        out2 = torch.empty_like(x2)
        moe(out2, x2, tw2, tid2)
    assert torch.equal(out2, want)
    wide = torch.zeros((17, 128), dtype=torch.bfloat16)
    moe(wide[:, ::2], x, tw, tid)
    assert torch.equal(wide[:, ::2], want)
    assert (wide[:, 1::2] == 0).all()


@kernel_test
def test_two_threads_on_one_handle():
    moe, x, tw, tid, want = _run(33, 8, 64, 64, 2)
    want = want.clone()
    results, errors = [], []

    def work():
        try:
            for _ in range(5):
                out = torch.empty_like(x)
                moe(out, x, tw, tid)
                results.append(torch.equal(out, want))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors and results and all(results)


def test_refusals():
    from helion_mlir_cpu_utils.vllm_moe import PrepackedMoE

    w13, w2, _, _ = _weights(4, 64, 32, False)
    with pytest.raises(ValueError, match="act"):
        PrepackedMoE(w13, w2, act="relu")
    with pytest.raises(ValueError, match="hidden size"):
        PrepackedMoE(*_weights(4, 48, 32, False)[:2])
    with pytest.raises(ValueError, match="w2"):
        PrepackedMoE(w13, w2[:, :, :16])
    moe = PrepackedMoE(w13, w2)
    x = torch.zeros((3, 64), dtype=torch.bfloat16)
    tw, tid = _routing(3, 4, 2)
    for bad in (
        (torch.empty_like(x), x.float(), tw, tid),
        (torch.empty((3, 32), dtype=torch.bfloat16), x, tw, tid),
        (torch.empty_like(x), x, tw.double(), tid),
        (torch.empty_like(x), x, tw, tid.long()),
        (torch.empty_like(x), x, tw[:2], tid[:2]),
    ):
        with pytest.raises(ValueError):
            moe(*bad)


def _route_low(logits, k, routing):
    lg = logits.double()
    if routing == "softmax":
        lg = torch.softmax(lg, -1)
    v, i = torch.sort(lg, dim=-1, descending=True, stable=True)
    v, i = v[:, :k], i[:, :k]
    if routing == "renormalize":
        v = torch.softmax(v, -1)
    elif routing == "logsumexp":
        v = (v - torch.logsumexp(logits.double(), -1, keepdim=True)).exp()
    return v, i


@kernel_test
@pytest.mark.parametrize("routing", ["renormalize", "logsumexp", "softmax"])
@pytest.mark.parametrize(
    ("t", "e", "k"), [(1, 128, 8), (37, 512, 10), (130, 64, 6), (5, 8, 8)]
)
def test_router(routing, t, e, k):
    from helion_mlir_cpu_utils.vllm_moe import MoERouter

    g = torch.Generator().manual_seed(3)
    gate = (torch.randn((e, 256), generator=g) / 16).to(torch.bfloat16)
    x = torch.randn((t, 256), generator=g).to(torch.bfloat16)
    router = MoERouter(gate, k, routing)
    tw, tid = router(x)
    w, i = _route_low(x @ gate.t(), k, routing)
    assert tid.dtype == torch.int32 and tw.dtype == torch.float32
    assert torch.equal(tid.long(), i)
    torch.testing.assert_close(tw.double(), w, atol=1e-6, rtol=1e-5)


@kernel_test
def test_router_ties_go_to_the_lowest_expert():
    from helion_mlir_cpu_utils.vllm_moe import MoERouter

    router = MoERouter(torch.zeros((8, 64), dtype=torch.bfloat16), 3, "renormalize")
    logits = torch.zeros((3, 8), dtype=torch.bfloat16)
    logits[1, 3] = 1
    logits[2] = torch.tensor([1, 2, 2, 2, 0, 0, 2, 1])
    tw, tid = router.topk(logits)
    assert tid.tolist() == [[0, 1, 2], [3, 0, 1], [1, 2, 3]]
    torch.testing.assert_close(tw[0], torch.full((3,), 1 / 3))


def _router(e=8, k=3, routing="renormalize"):
    from helion_mlir_cpu_utils.vllm_moe import MoERouter

    gate = (torch.randn((e, 64), generator=torch.Generator().manual_seed(4)) / 8).to(
        torch.bfloat16
    )
    return MoERouter(gate, k, routing)


def _distinct_valid(tid, e):
    assert tid.dtype == torch.int32
    assert ((tid >= 0) & (tid < e)).all()
    assert all(len(set(row)) == len(row) for row in tid.tolist())


@kernel_test
@pytest.mark.parametrize("routing", ["renormalize", "logsumexp", "softmax"])
def test_router_nan_and_inf_rows(routing):
    """Ids stay k distinct experts in [0, E) for rows with NaN, all -inf, or
    -inf in all but two entries; NaN ranks first (as in torch.topk), and the
    weights follow the arithmetic (a NaN row gives NaN weights)."""
    nan, inf = float("nan"), float("inf")
    lg = torch.zeros((4, 8))
    lg[0, 5] = nan
    lg[1, :] = -inf
    lg[2, :6] = -inf
    lg[3, :] = nan
    tw, tid = _router(routing=routing).topk(lg)
    _distinct_valid(tid, 8)
    if routing != "softmax":  # a softmax over E spreads the NaN over the row
        assert tid[0, 0] == 5
    assert tw[0].isnan().all()
    assert set(tid[2, :2].tolist()) == {6, 7}
    if routing == "renormalize":
        torch.testing.assert_close(tw[2], torch.tensor([0.5, 0.5, 0.0]))
    assert tw[3].isnan().all()


def test_router_refusals():
    from helion_mlir_cpu_utils.vllm_moe import MoERouter

    gate = torch.zeros((8, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="routing"):
        MoERouter(gate, 2, "sigmoid")
    with pytest.raises(ValueError, match="top_k"):
        MoERouter(gate, 9)
    with pytest.raises(ValueError, match="logits"):
        MoERouter(gate, 2).topk(torch.zeros((3, 7)))


@kernel_test
def test_router_inference_mode_threads_and_no_tokens():
    router = _router()
    x = torch.randn((5, 64)).to(torch.bfloat16)
    tw, tid = router(x)
    with torch.inference_mode():
        tw2, tid2 = router(x)
    assert torch.equal(tid, tid2) and torch.equal(tw, tw2)
    results = []

    def work():
        for _ in range(5):
            a, b = router(x)
            results.append(torch.equal(b, tid) and torch.equal(a, tw))

    threads = [threading.Thread(target=work) for _ in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert results and all(results)
    tw0, tid0 = router(torch.zeros((0, 64), dtype=torch.bfloat16))
    assert tw0.shape == (0, 3) and tid0.shape == (0, 3)


@kernel_test
def test_experts_refuse_ids_outside_and_no_tokens():
    from helion_mlir_cpu_utils.vllm_moe import PrepackedMoE

    moe = PrepackedMoE(*_weights(8, 64, 32, False))
    x = torch.randn((2, 64)).to(torch.bfloat16)
    out = torch.empty_like(x)
    tw = torch.ones((2, 2))
    for bad in ([[0, 8], [1, 2]], [[-1, 0], [1, 2]]):
        with pytest.raises(IndexError, match=r"topk_ids out of range \[0, 8\)"):
            moe(out, x, tw, torch.tensor(bad, dtype=torch.int32))
    empty = torch.empty((0, 64), dtype=torch.bfloat16)
    assert (
        moe(empty, empty, torch.empty((0, 2)), torch.empty((0, 2), dtype=torch.int32))
        is empty
    )


@kernel_test
@pytest.mark.parametrize(("e", "t"), [(8, 3), (8, 40), (64, 1)])
def test_repeated_ids_in_a_row_stay_inside_the_buffers(e, t):
    """Repeated ids aren't allowed (vLLM's op doesn't check them either); a
    call with them runs without writing or reading outside the buffers, on
    the task grids' packed tiles (8 experts; at 40 tokens one expert gets
    more entries than tokens) and on the entry grids (64). On the task grids
    rows past the experts' tiles keep their sentinels."""
    from helion_mlir_cpu_utils.vllm_moe import PrepackedMoE

    moe = PrepackedMoE(*_weights(e, 64, 32, False))
    x = torch.randn((t, 64)).to(torch.bfloat16)
    out = torch.empty_like(x)
    tid = torch.full((t, 4), 7, dtype=torch.int32)
    moe(out, x, torch.ones((t, 4)), tid)
    assert out.isfinite().all()
    form = moe._forms[(t, 4)]
    assert form.slots is (e == 64)
    assert (form.tasks is not None) is (e == 8)
    if form.tasks is not None:
        used = int(form.ntile.sum()) * form.tm
        form.hs[used:] = 7.0
        form.ys[used:] = 7.0
        out2 = torch.empty_like(x)
        moe(out2, x, torch.ones((t, 4)), tid)
        assert torch.equal(out2, out)
        assert (form.hs[used:] == 7.0).all() and (form.ys[used:] == 7.0).all()


@kernel_test
def test_handle_made_in_inference_mode_called_outside():
    """The other order of test_inference_mode_both_orders_and_strided_out: the
    handle and its first call inside inference_mode, later calls outside."""
    from helion_mlir_cpu_utils.vllm_moe import PrepackedMoE

    w13, w2, _, _ = _weights(8, 64, 64, False)
    tw, tid = _routing(17, 8, 2)
    x = (torch.randn((17, 64)) / 4).to(torch.bfloat16)
    with torch.inference_mode():
        moe = PrepackedMoE(w13, w2)
        inside = torch.empty_like(x)
        moe(inside, x, tw, tid)
    outside = torch.empty_like(x)
    moe(outside, x, tw, tid)
    assert torch.equal(inside, outside)
    _check(outside, _ref64(x, w13, w2, None, None, tw, tid, "silu"))


@kernel_test
@pytest.mark.parametrize("routing", ["renormalize", "logsumexp"])
def test_router_order_is_first_max_order(routing):
    """The router's ids are the first k of the shared order of the kernels'
    first_max (NaN first, larger values, ties to the lower id), on logits
    with many ties, NaN entries and -inf entries, at a token count that is
    no bucket of a static compile (T a runtime size)."""
    g = torch.Generator().manual_seed(9)
    lg = torch.randint(-3, 4, (37, 64), generator=g).to(torch.bfloat16)
    lg[3, ::7] = float("nan")
    lg[5, :50] = float("-inf")
    lg[8] = float("-inf")
    router = _router(e=64, k=10, routing=routing)
    for rows in (lg, lg[:1], lg[:2]):
        tw, tid = router.topk(rows)
        assert torch.equal(tid.long(), first_max_order(rows.float())[:, :10])


@kernel_test
def test_experts_buffers_shared_across_token_counts(monkeypatch):
    """Token counts and handles share the expert storage (grown to the
    largest call), and calls after a growth, with a smaller count or on
    another handle stay right."""
    from helion_mlir_cpu_utils import vllm_moe as M

    monkeypatch.setattr(
        M,
        "_SCRATCH",
        [torch.empty(0, dtype=torch.bfloat16), torch.empty(0, dtype=torch.float32), 0],
    )
    w13, w2, _, _ = _weights(8, 64, 64, False)
    w13b, w2b, _, _ = _weights(8, 64, 64, False, seed=5)
    moe, other = M.PrepackedMoE(w13, w2), M.PrepackedMoE(w13b, w2b)
    for t in (5, 40, 5, 3, 40, 300, 5):
        x = (torch.randn((t, 64), generator=torch.Generator().manual_seed(t)) / 4).to(
            torch.bfloat16
        )
        tw, tid = _routing(t, 8, 2, seed=t)
        for h, a, b in ((moe, w13, w2), (other, w13b, w2b)):
            out = torch.empty_like(x)
            h(out, x, tw, tid)
            _check(out, _ref64(x, a, b, None, None, tw, tid, "silu"))
    storage = M._SCRATCH[0].untyped_storage().data_ptr()
    assert all(
        f.hs.untyped_storage().data_ptr() == storage
        for h in (moe, other)
        for f in h._forms.values()
        if f.generation == M._SCRATCH[2]
    )
    # The largest call's packed tiles: 300 tokens x top-2 in 32-row tiles,
    # at most (600 + 8 * 31) // 32 = 26 of them, x I.
    assert M._SCRATCH[0].numel() == 26 * 32 * 64
    assert moe._lock is other._lock


@kernel_test
def test_handles_of_other_sizes_grow_one_buffer(monkeypatch):
    """Two handles of other I and H in one process (as Qwen3-30B's then
    Gemma 4 26B's layers): the second call needs a larger ``hs`` but a
    smaller ``ys`` than the first; each call gets views of its own sizes
    and stays right."""
    from helion_mlir_cpu_utils import vllm_moe as M

    monkeypatch.setattr(
        M,
        "_SCRATCH",
        [torch.empty(0, dtype=torch.bfloat16), torch.empty(0, dtype=torch.float32), 0],
    )
    t, e, k = 5, 8, 2
    tw, tid = _routing(t, e, k)
    sizes = []
    for h, i in ((128, 64), (64, 128)):  # (hs, ys): (E cap 64, E cap 128), then swapped
        w13, w2, _, _ = _weights(e, h, i, False)
        x = (torch.randn((t, h), generator=torch.Generator().manual_seed(2)) / 4).to(
            torch.bfloat16
        )
        out = torch.empty_like(x)
        M.PrepackedMoE(w13, w2)(out, x, tw, tid)
        _check(out, _ref64(x, w13, w2, None, None, tw, tid, "silu"))
        sizes.append((M._SCRATCH[0].numel(), M._SCRATCH[1].numel()))
    # The second call grew hs and kept the larger ys.
    assert sizes == [(8 * 16 * 64, 8 * 16 * 128), (8 * 16 * 128, 8 * 16 * 128)]


@kernel_test
def test_a_growth_drops_every_form_of_the_old_storage(monkeypatch):
    """Another handle grows the shared storage: the next call of the first
    handle drops all its forms of the old storage, not only the called one's,
    so the old storage isn't held by forms of other token counts."""
    from helion_mlir_cpu_utils import vllm_moe as M

    monkeypatch.setattr(
        M,
        "_SCRATCH",
        [torch.empty(0, dtype=torch.bfloat16), torch.empty(0, dtype=torch.float32), 0],
    )
    e, k = 8, 2

    def call(moe, t, h, w13, w2):
        x = (torch.randn((t, h), generator=torch.Generator().manual_seed(t)) / 4).to(
            torch.bfloat16
        )
        tw, tid = _routing(t, e, k, seed=t)
        out = torch.empty_like(x)
        moe(out, x, tw, tid)
        _check(out, _ref64(x, w13, w2, None, None, tw, tid, "silu"))

    small, big = _weights(e, 64, 64, False), _weights(e, 64, 256, False, seed=5)
    first, other = M.PrepackedMoE(*small[:2]), M.PrepackedMoE(*big[:2])
    for t in (5, 40):
        call(first, t, 64, *small[:2])
    call(other, 40, 64, *big[:2])  # grows hs
    call(first, 5, 64, *small[:2])
    assert {f.generation for f in first._forms.values()} == {M._SCRATCH[2]}
    assert list(first._forms) == [(5, k)]


@kernel_test
def test_two_handles_on_two_threads():
    """Two handles (other weights and sizes) called from two threads at once
    share the lock and the expert storage; each stays right."""
    from helion_mlir_cpu_utils import vllm_moe as M

    runs = []
    for i, seed in ((64, 0), (128, 7)):
        w13, w2, _, _ = _weights(8, 64, i, False, seed=seed)
        x = (torch.randn((33, 64), generator=torch.Generator().manual_seed(i)) / 4).to(
            torch.bfloat16
        )
        tw, tid = _routing(33, 8, 2, seed=seed)
        want = _ref64(x, w13, w2, None, None, tw, tid, "silu")
        runs.append((M.PrepackedMoE(w13, w2), x, tw, tid, want))
    errors = []

    def work(moe, x, tw, tid, want):
        try:
            for _ in range(5):
                out = torch.empty_like(x)
                moe(out, x, tw, tid)
                _check(out, want)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work, args=r) for r in runs]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors


@kernel_test
@pytest.mark.parametrize("routing", ["renormalize", "logsumexp", "softmax"])
def test_router_without_a_gate(routing):
    """The top-k alone gives the router's results on given logits; calling it
    is refused."""
    from helion_mlir_cpu_utils.vllm_moe import MoERouter
    from helion_mlir_cpu_utils.vllm_prepared import ArgumentError

    g = torch.Generator().manual_seed(4)
    gate = (torch.randn((16, 64), generator=g) / 8).to(torch.bfloat16)
    logits = torch.randn((7, 16), generator=g).to(torch.bfloat16)
    alone = MoERouter.without_gate(16, 4, routing)
    for a, b in zip(alone.topk(logits), MoERouter(gate, 4, routing).topk(logits)):
        assert torch.equal(a, b)
    with pytest.raises(ArgumentError, match="without a gate"):
        alone(torch.zeros((1, 64), dtype=torch.bfloat16))


def test_pairs_chunk_rule():
    """K pairs per chunk: a multiple of an AMX step (16 pairs) dividing the
    pairs, its weight and row chunks within the 48 KiB L1D (no kernels)."""
    from helion_mlir_cpu_utils.vllm_moe import _pairs_chunk

    for pairs in (16, 64, 384, 704, 1024, 1440, 2560):
        for panel, weights in ((32, 2), (64, 1), (32, 1)):
            for tm in (16, 32):
                c = _pairs_chunk(pairs, panel, weights, tm)
                assert c % 16 == 0 and pairs % c == 0
                assert c == 16 or 4 * c * (weights * panel + tm) <= 48 << 10
                assert not any(
                    pairs % d == 0 and 4 * d * (weights * panel + tm) <= 48 << 10
                    for d in range(c + 16, pairs + 1, 16)
                )
                # Without reuse (fewer entries than threads): two AMX steps.
                assert _pairs_chunk(pairs, panel, weights, tm, False) == (
                    32 if pairs % 32 == 0 else 16
                )


@pytest.mark.parametrize("threads", [8, 32, 64, 128])
def test_expert_groups_follow_the_thread_count(monkeypatch, threads):
    """The grouped grid aims at three cells per thread (no kernels)."""
    from helion_mlir_cpu_utils import vllm_moe as M

    monkeypatch.setattr(M, "omp_threads", lambda: threads)
    form = M._Form.__new__(M._Form)
    form.experts, form.entries = 512, 10
    g = form._groups(32, 512)  # 16 panels
    cells = [16 * c for c in (1, 2, 4, 8, 16, 32, 64)]
    assert abs(16 * g - 3 * threads) == min(abs(c - 3 * threads) for c in cells)


def _run_forms(forms, values: dict, fallback: bool = False) -> None:
    """The forms' calls in order, their str args from ``values``: what a
    caller's sequence does with them (``fallback``: each form's fallback, the
    path of a refused call)."""
    from helion_mlir_cpu_utils.vllm_prepared import REFUSED

    for form in forms:
        args = [values[a] if isinstance(a, str) else a for a in form.args]
        if fallback or form.call(*args) is REFUSED:
            form.fallback(*args)


@kernel_test
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("t", [1, 2, 10, 37])
def test_forms_give_the_calls_bits(t, fallback, monkeypatch):
    """The experts' forms (the entry grids at 1-2 tokens, the expert groups,
    the task grids) and the router's, run with arguments bound once, give a
    call's bits, with a new routing per run that only the buffers carry; so
    do their fallbacks, called directly."""
    from helion_mlir_cpu_utils import vllm_moe as M

    monkeypatch.setattr(
        M,
        "_SCRATCH",
        [torch.empty(0, dtype=torch.bfloat16), torch.empty(0, dtype=torch.float32), 0],
    )
    e, h, i, k = 16, 64, 96, 2
    w13, w2, _, _ = _weights(e, h, i, False)
    moe = M.PrepackedMoE(w13, w2)
    router = M.MoERouter.without_gate(e, k)
    x = (torch.randn((t, h), generator=torch.Generator().manual_seed(2)) / 4).to(
        torch.bfloat16
    )
    logits = torch.randn((t, e), generator=torch.Generator().manual_seed(3))
    logits = logits.to(torch.bfloat16)
    assert moe.forms(t, k) is None  # nothing ran yet
    tw, tid = router.topk(logits)
    moe(torch.empty_like(x), x, tw, tid)
    forms, top = moe.forms(t, k), router.form(t)
    assert forms is not None and top is not None
    assert len(forms) == (6 if t * k > e else 4)
    kept_tw, kept_tid, out = (
        torch.empty_like(tw),
        torch.empty_like(tid),
        torch.empty_like(x),
    )
    values = {
        "logits": None,
        "topk_weights": kept_tw,
        "topk_ids": kept_tid,
        "ids": kept_tid.view(-1),
        "x pairs": x.view(t, h // 2, 2),
        "out": out,
    }
    for seed in range(3):
        logits = torch.randn((t, e), generator=torch.Generator().manual_seed(seed))
        values["logits"] = logits.to(torch.bfloat16)
        _run_forms([top], values, fallback)
        _run_forms(forms, values, fallback)
        tw, tid = router.topk(values["logits"])
        assert torch.equal(kept_tw, tw) and torch.equal(kept_tid, tid)
        want = torch.empty_like(x)
        moe(want, x, tw, tid)
        assert torch.equal(out, want)


@kernel_test
def test_forms_of_an_older_storage_are_none(monkeypatch):
    """Another handle grows the shared storage: the first handle's forms are
    gone (their keys name the old generation) until a call makes them again,
    on the new storage."""
    from helion_mlir_cpu_utils import vllm_moe as M

    monkeypatch.setattr(
        M,
        "_SCRATCH",
        [torch.empty(0, dtype=torch.bfloat16), torch.empty(0, dtype=torch.float32), 0],
    )
    e, k, t = 8, 2, 3
    small, big = _weights(e, 64, 64, False), _weights(e, 64, 256, False, seed=5)
    first, other = M.PrepackedMoE(*small[:2]), M.PrepackedMoE(*big[:2])
    tw, tid = _routing(t, e, k)
    x = (torch.randn((t, 64), generator=torch.Generator().manual_seed(1)) / 4).to(
        torch.bfloat16
    )
    first(torch.empty_like(x), x, tw, tid)
    before = first.forms(t, k)
    assert before is not None and before[0].key[-1] == M.generation()
    other(torch.empty_like(x), x, tw, tid)  # grows hs
    assert first.forms(t, k) is None
    first(torch.empty_like(x), x, tw, tid)
    after = first.forms(t, k)
    assert after is not None and after[0].key != before[0].key
