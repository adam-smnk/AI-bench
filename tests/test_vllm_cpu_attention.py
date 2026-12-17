"""Tests for the paged attention and MLA ops of helion_mlir_cpu_utils (vLLM's
CPU attention ops as Helion kernels): results against float64 definitions
(vLLM's test references in f64) with vLLM's tolerances, fp8 cache bytes
against torch's casts, edge lengths, and the wrappers' checks and thread
safety. The tests that compile kernels run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import math
import random
import threading

import pytest
import torch
from vllm_cpu_checks import kernel_test

ATOL, RTOL = 1.5e-2, 1e-2
NUM_BLOCKS = 48


def _pa():
    pytest.importorskip("helion_mlir_backend")
    from helion_mlir_cpu_utils import vllm_paged_attention

    return vllm_paged_attention


def _mla():
    pytest.importorskip("helion_mlir_backend")
    from helion_mlir_cpu_utils import vllm_mla

    return vllm_mla


def _alibi_slopes(n):
    c = 2 ** math.floor(math.log2(n))
    base = torch.tensor(2 ** (-(2 ** -(math.log2(c) - 3))), dtype=torch.float32)
    s = torch.pow(base, torch.arange(1, 1 + c, dtype=torch.int32))
    if c != n:
        eb = torch.tensor(2 ** (-(2 ** -(math.log2(2 * c) - 3))), dtype=torch.float32)
        extra = torch.arange(1, 1 + 2 * min(c, n - c), 2, dtype=torch.int32)
        s = torch.cat([s, torch.pow(eb, extra)])
    return s.float()


def _reference(
    q,
    kc,
    vc,
    qlens,
    kvlens,
    bt,
    scale,
    window=None,
    cap=None,
    slopes=None,
    sink=None,
    causal=None,
):
    """vLLM's ref_paged_attn in float64 (kc/vc logical [NB, BS, HK, D])."""
    outs, start = [], 0
    _, bs, hk, d = kc.shape
    for i, (ql, kl) in enumerate(zip(qlens, kvlens)):
        qq = q[start : start + ql].double() * scale
        idx = bt[i, : (kl + bs - 1) // bs].long()
        k = kc[idx].reshape(-1, hk, d)[:kl].double()
        v = vc[idx].reshape(-1, hk, d)[:kl].double()
        g = qq.shape[1] // hk
        k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
        a = torch.einsum("qhd,khd->hqk", qq, k)
        e = torch.ones(ql, kl)
        if causal is None or causal[i]:
            m = torch.triu(e, diagonal=kl - ql + 1).bool()
            if window is not None:
                m |= torch.triu(e, diagonal=kl - (ql + window) + 1).bool().logical_not()
        elif window is not None:
            m = (
                torch.triu(e, diagonal=1 - window + kl - ql).bool()
                ^ torch.triu(e, diagonal=window + kl - ql).bool()
            ).logical_not()
        else:
            m = e.logical_not()
        if cap is not None:
            a = cap * torch.tanh(a / cap)
        if slopes is not None:
            qp = (kl - ql) + torch.arange(ql)[None, :, None]
            a = a - slopes.double()[:, None, None] * (
                qp - torch.arange(kl)[None, None, :]
            )
        a = a.masked_fill(m, float("-inf"))
        if sink is not None:
            a = torch.cat((sink.double()[:, None, None].expand(-1, ql, 1), a), dim=-1)
        a = a.softmax(-1)
        if sink is not None:
            a = a[:, :, 1:]
        outs.append(torch.einsum("hqk,khd->qhd", a, v))
        start += ql
    return torch.cat(outs)


def _case(seq, heads, d, bs, dtype, seed=0, kv_dtype="auto"):
    g = torch.Generator().manual_seed(seed)
    hq, hk = heads
    qlens, kvlens = [s[0] for s in seq], [s[1] for s in seq]
    q = torch.randn(sum(qlens), hq, d, generator=g).to(dtype)
    kv = torch.randn(2, NUM_BLOCKS, bs, hk, d, generator=g).to(dtype)
    if kv_dtype != "auto":
        kv = kv.clamp(-1, 1)
    kc, vc = kv.unbind(0)
    cu = torch.tensor([0] + qlens, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    kvl = torch.tensor(kvlens, dtype=torch.int32)
    bt = torch.randint(
        0,
        NUM_BLOCKS,
        (len(seq), (max(kvlens) + bs - 1) // bs),
        generator=g,
        dtype=torch.int32,
    )
    return q, kc, vc, qlens, kvlens, cu, kvl, bt


def _caches(pa, kc, vc, isa, kv_dtype="auto"):
    nb, bs, hk, d = kc.shape
    dt = torch.uint8 if kv_dtype != "auto" else kc.dtype
    packed = torch.empty(nb, hk, bs, 2 * d, dtype=dt).view(nb, hk, 2 * bs, d)
    pk, pv = packed.chunk(2, dim=2)
    pa.reshape_and_cache(
        kc.reshape(-1, hk, d),
        vc.reshape(-1, hk, d),
        pk,
        pv,
        torch.arange(nb * bs, dtype=torch.int64),
        isa,
        kv_cache_dtype=kv_dtype,
    )
    return pk, pv


def _run(
    pa,
    q,
    pk,
    pv,
    cu,
    kvl,
    bt,
    isa,
    split,
    causal=True,
    window=-1,
    cap=0.0,
    slopes=None,
    sink=None,
    dyn=None,
    kv_dtype="auto",
):
    hq, d = q.shape[1], q.shape[2]
    hk = pk.shape[1]
    md = pa.get_scheduler_metadata(
        len(kvl), hq, hk, d, kvl, q.dtype, cu, causal, window, isa, split, dyn, kv_dtype
    )
    out = torch.empty_like(q)
    pa.attention_with_kv_cache(
        q,
        pk,
        pv,
        out,
        cu,
        kvl,
        d**-0.5,
        causal,
        slopes,
        window,
        bt,
        cap,
        md,
        sink,
        dyn,
        kv_cache_dtype=kv_dtype,
    )
    return out


def _check(out, ref):
    torch.testing.assert_close(out.double(), ref, atol=ATOL, rtol=RTOL)


DECODE = [(1, 213), (1, 1), (1, 129), (1, 7)]
MIXED = [
    (37, 300),
    (1, 128),
    (5, 5),
    (3, 16),
    (1, 127),
]  # partial blocks, q_len == kv_len


@kernel_test
@pytest.mark.parametrize(
    "dtype,isa",
    [
        (torch.bfloat16, "amx"),
        (torch.bfloat16, "vec"),
        (torch.float16, "vec"),
        (torch.float32, "vec"),
    ],
)
@pytest.mark.parametrize("heads", [(4, 4), (8, 2), (9, 3)])
@pytest.mark.parametrize("seq", [DECODE, MIXED], ids=["decode", "mixed"])
@pytest.mark.parametrize("split", [False, True])
def test_paged_attention_against_f64(dtype, isa, heads, seq, split):
    pa = _pa()
    q, kc, vc, ql, kl, cu, kvl, bt = _case(seq, heads, 96, 32, dtype)
    pk, pv = _caches(pa, kc, vc, isa)
    _check(
        _run(pa, q, pk, pv, cu, kvl, bt, isa, split),
        _reference(q, kc, vc, ql, kl, bt, 96**-0.5),
    )


@kernel_test
@pytest.mark.parametrize(
    "opts",
    [
        dict(window=16),
        dict(cap=50.0),
        dict(alibi=True),
        dict(sink=torch.bfloat16),
        dict(sink=torch.float32),
        dict(dyn=True),
        dict(dyn=True, window=16),
        dict(encoder=True),
        dict(encoder=True, window=8),
    ],
    ids=[
        "window",
        "softcap",
        "alibi",
        "sink_bf16",
        "sink_f32",
        "dynamic_causal",
        "dynamic_window",
        "encoder",
        "encoder_window",
    ],
)
def test_paged_attention_options(opts):
    pa = _pa()
    seq = [(4, 4), (37, 37), (1, 1)] if opts.get("encoder") else MIXED
    q, kc, vc, ql, kl, cu, kvl, bt = _case(seq, (8, 2), 128, 48, torch.bfloat16, seed=1)
    pk, pv = _caches(pa, kc, vc, "amx")
    hq = q.shape[1]
    slopes = _alibi_slopes(hq) if opts.get("alibi") else None
    sink = (15 * torch.rand(hq)).to(opts["sink"]) if "sink" in opts else None
    window = opts.get("window")
    dyn = [bool(i % 2) for i in range(len(seq))] if opts.get("dyn") else None
    causal_flags = [False] * len(seq) if opts.get("encoder") else dyn
    out = _run(
        pa,
        q,
        pk,
        pv,
        cu,
        kvl,
        bt,
        "amx",
        True,
        causal=not opts.get("encoder") and dyn is None,
        window=window or -1,
        cap=opts.get("cap", 0.0),
        slopes=slopes,
        sink=sink,
        dyn=torch.tensor(dyn, dtype=torch.int32) if dyn else None,
    )
    ref = _reference(
        q,
        kc,
        vc,
        ql,
        kl,
        bt,
        128**-0.5,
        window,
        opts.get("cap"),
        slopes,
        sink.float() if sink is not None else None,
        causal_flags,
    )
    _check(out, ref)


@kernel_test
@pytest.mark.parametrize(
    "kv_dtype,fp8", [("fp8_e4m3", torch.float8_e4m3fn), ("fp8_e5m2", torch.float8_e5m2)]
)
@pytest.mark.parametrize("isa", ["amx", "vec"])
def test_fp8_cache(kv_dtype, fp8, isa):
    """Bytes as torch's casts (round to nearest even), and attention against f64 of the
    dequantized cache (vLLM's fp8 tolerance)."""
    pa = _pa()
    info = torch.finfo(fp8)
    sub = info.tiny * info.eps
    vals = torch.tensor(
        [
            0,
            1 + info.eps / 2,
            1 + 1.5 * info.eps,
            2 - info.eps / 2,
            sub / 2,
            0.75 * sub,
            1.5 * sub,
            info.tiny - sub / 2,
        ]
    )
    key = torch.cat((vals, -vals)).repeat(2).reshape(1, 1, 32)
    k1 = torch.empty((1, 1, 32, 32), dtype=torch.uint8)
    v1 = torch.empty_like(k1)
    pa.reshape_and_cache(
        key, key, k1, v1, torch.tensor([0]), "vec", kv_cache_dtype=kv_dtype
    )
    want = key.to(fp8).view(torch.uint8).flatten()
    assert torch.equal(k1[0, 0, :, 0], want) and torch.equal(v1[0, 0, 0], want)
    q, kc, vc, ql, kl, cu, kvl, bt = _case(
        MIXED, (8, 2), 128, 32, torch.bfloat16, kv_dtype=kv_dtype
    )
    pk, pv = _caches(pa, kc, vc, isa, kv_dtype)
    out = _run(pa, q, pk, pv, cu, kvl, bt, isa, True, kv_dtype=kv_dtype)
    ref = _reference(q, kc.to(fp8).float(), vc.to(fp8).float(), ql, kl, bt, 128**-0.5)
    _check(out, ref)


@kernel_test
@pytest.mark.parametrize(
    "isa,dtype,kv_dtype,window,gap",
    [
        ("amx", torch.bfloat16, "auto", -1, 0),
        ("vec", torch.bfloat16, "auto", -1, 0),
        ("amx", torch.bfloat16, "fp8_e4m3", -1, 0),
        ("vec", torch.float16, "auto", 40, 0),
        ("amx", torch.bfloat16, "auto", -1, 8),
    ],
    ids=["amx", "vec", "amx_fp8", "vec_window", "unaligned_rows"],
)
def test_sub_blocks(monkeypatch, isa, dtype, kv_dtype, window, gap):
    """Blocks walked in sub-blocks (blocks of 48 rows as 3 x 16, SUB_BLOCK_MAX lowered for
    the test), with partial blocks, a KV split and a window; ``gap`` puts V at a row not
    a multiple of the sub-block in the K/V tensor (the views fall back to copies)."""
    pa = _pa()
    monkeypatch.setattr(pa, "SUB_BLOCK_MAX", 32)
    monkeypatch.setattr(pa, "SUB_BLOCK", 16)
    assert (
        pa._walk_block(48) == 16
        and pa._walk_block(32) == 32
        and pa._walk_block(37 * 2) == 74
    )
    q, kc, vc, ql, kl, cu, kvl, bt = _case(
        MIXED, (8, 2), 64, 48, dtype, seed=2, kv_dtype=kv_dtype
    )
    nb, bs, hk, d = kc.shape
    dt = torch.uint8 if kv_dtype != "auto" else dtype
    packed = torch.empty(nb, hk, 2 * bs + gap, d, dtype=dt)
    pk, pv = packed[:, :, :bs], packed[:, :, bs + gap :]
    pa.reshape_and_cache(
        kc.reshape(-1, hk, d),
        vc.reshape(-1, hk, d),
        pk,
        pv,
        torch.arange(nb * bs, dtype=torch.int64),
        isa,
        kv_cache_dtype=kv_dtype,
    )
    md = pa.get_scheduler_metadata(
        len(kvl), 8, hk, d, kvl, dtype, cu, True, window, isa, True, None, kv_dtype
    )
    out = torch.empty_like(q)
    pa.attention_with_kv_cache(
        q,
        pk,
        pv,
        out,
        cu,
        kvl,
        d**-0.5,
        True,
        None,
        window,
        bt,
        0.0,
        md,
        None,
        kv_cache_dtype=kv_dtype,
    )
    assert int(md.work[:, pa._KB1].max()) == -(-max(kl) // 16)  # in sub-blocks
    if kv_dtype != "auto":
        kc, vc = kc.to(torch.float8_e4m3fn).float(), vc.to(torch.float8_e4m3fn).float()
    _check(
        out, _reference(q, kc, vc, ql, kl, bt, 64**-0.5, window if window > 0 else None)
    )


@kernel_test
@pytest.mark.parametrize("isa,d", [("amx", 64), ("vec", 64), ("vec", 512)])
def test_plan_reused_for_fp8_cache(isa, d):
    """One plan for a bf16 cache and then for an fp8 one (the scratch buffers follow the
    plan); a head dim of 512 with vLLM's vec layout (its fp8 decode compiled for minutes
    when decoded column-major)."""
    pa = _pa()
    q, kc, vc, ql, kl, cu, kvl, bt = _case(
        MIXED, (8, 2), d, 32, torch.bfloat16, seed=3, kv_dtype="fp8_e4m3"
    )
    md = pa.get_scheduler_metadata(
        len(kvl), 8, 2, d, kvl, q.dtype, cu, True, -1, isa, True
    )
    bk, bv = _caches(pa, kc, vc, isa)
    out = torch.empty_like(q)
    pa.attention_with_kv_cache(
        q, bk, bv, out, cu, kvl, d**-0.5, True, None, -1, bt, 0.0, md, None
    )
    _check(out, _reference(q, kc, vc, ql, kl, bt, d**-0.5))
    pk, pv = _caches(pa, kc, vc, isa, "fp8_e4m3")
    pa.attention_with_kv_cache(
        q,
        pk,
        pv,
        out,
        cu,
        kvl,
        d**-0.5,
        True,
        None,
        -1,
        bt,
        0.0,
        md,
        None,
        kv_cache_dtype="fp8_e4m3",
    )
    f8 = torch.float8_e4m3fn
    _check(
        out, _reference(q, kc.to(f8).float(), vc.to(f8).float(), ql, kl, bt, d**-0.5)
    )


@kernel_test
def test_vnni_cache_layout():
    """amx bf16 caches hold their blocks in AMX's VNNI layouts: K as [D/2, BS, 2],
    V as [BS/2, D, 2], in the block's rows of the [NB, HK, BS, D] cache."""
    pa = _pa()
    q, kc, vc, ql, kl, cu, kvl, bt = _case(MIXED, (8, 2), 64, 32, torch.bfloat16)
    pk, pv = _caches(pa, kc, vc, "amx")
    nb, bs, hk, d = kc.shape
    k_ref = kc.permute(0, 2, 1, 3).reshape(nb, hk, bs, d // 2, 2).permute(0, 1, 3, 2, 4)
    v_ref = vc.permute(0, 2, 1, 3).reshape(nb, hk, bs // 2, 2, d).permute(0, 1, 2, 4, 3)
    assert torch.equal(pk.reshape(nb, hk, d // 2, bs, 2), k_ref)
    assert torch.equal(pv.reshape(nb, hk, bs // 2, d, 2), v_ref)
    # fp16 and fp8 amx caches, and blocks walked in sub-blocks, keep the plain layout.
    kc32 = torch.zeros(1, 2, 32, 64, dtype=torch.float16)
    assert not pa._vnni_cache("amx", kc32)
    assert not pa._vnni_cache("amx", kc32.to(torch.uint8))
    assert not pa._vnni_cache("vec", kc32.to(torch.bfloat16))
    assert not pa._vnni_cache("amx", torch.zeros(1, 1, 1024, 64, dtype=torch.bfloat16))


@kernel_test
@pytest.mark.parametrize("heads", [(4, 4), (8, 2)], ids=["one_row", "gqa"])
def test_vnni_cache_not_a_row_window(heads):
    """VNNI caches that aren't row windows of one contiguous tensor (here: a
    strided view) are written and read through contiguous copies, made again
    for every call (a later call sees what was written since); one plan for
    both kinds of cache."""
    pa = _pa()
    q, kc, vc, ql, kl, cu, kvl, bt = _case(MIXED, heads, 64, 32, torch.bfloat16)
    nb, bs, hk, d = kc.shape
    base = torch.zeros(nb, hk, d, bs, 2, dtype=torch.bfloat16)
    sk = base[..., 0].transpose(2, 3)  # [NB, HK, BS, D], not a row window
    sv = base[..., 1].transpose(2, 3)
    md = pa.get_scheduler_metadata(
        len(kvl), heads[0], hk, d, kvl, q.dtype, cu, True, -1, "amx", True
    )
    pk, pv = _caches(pa, kc, vc, "amx")
    slots = torch.arange(nb * bs, dtype=torch.int64)
    for scale in (1.0, -0.5, 2.0):
        k2, v2 = kc * scale, vc * scale
        pa.reshape_and_cache(
            k2.reshape(-1, hk, d), v2.reshape(-1, hk, d), sk, sv, slots, "amx"
        )
        ref = _reference(q, k2, v2, ql, kl, bt, d**-0.5)
        out = torch.empty_like(q)
        pa.attention_with_kv_cache(
            q, sk, sv, out, cu, kvl, d**-0.5, True, None, -1, bt, 0.0, md, None
        )
        _check(out, ref)
        pa.attention_with_kv_cache(
            q, pk, pv, out, cu, kvl, d**-0.5, True, None, -1, bt, 0.0, md, None
        )
        _check(out, _reference(q, kc, vc, ql, kl, bt, d**-0.5))


@kernel_test
@pytest.mark.parametrize("case", ["aligned", "offset", "negative", "random"])
def test_vnni_cache_writes_in_slot_groups(monkeypatch, case):
    """Groups of 16 tokens whose slots are consecutive from a multiple of 16 are
    written whole, other groups' tokens one by one (a start inside a group, a
    negative slot breaking a group, random slots), the tokens past the last
    group by the token kernel; the caches equal those of token-by-token writes,
    on a first call and on a repeated one (the fast path)."""
    pa = _pa()
    g = torch.Generator().manual_seed(5)
    nb, hk, bs, d, t = 4, 2, 32, 64, 56
    key = torch.randn(t, hk, d, generator=g).to(torch.bfloat16)
    value = torch.randn(t, hk, d, generator=g).to(torch.bfloat16)
    slots = torch.arange(t, dtype=torch.int64) + (37 if case == "offset" else 32)
    if case == "negative":
        slots[20] = -1
    if case == "random":
        slots = torch.randperm(nb * bs, generator=g)[:t]
    caches = []
    for group in (16, 1 << 30):
        monkeypatch.setattr(pa, "WRITE_GROUP", group)
        packed = torch.zeros(nb, hk, 2 * bs, d, dtype=torch.bfloat16)
        pk, pv = packed.chunk(2, dim=2)
        pa.reshape_and_cache(key, value, pk, pv, slots, "amx")
        caches.append(packed.clone())
        packed.zero_()
        pa.reshape_and_cache(key, value, pk, pv, slots, "amx")
        caches.append(packed)
    for c in caches[1:]:
        assert torch.equal(c, caches[0])
    k = caches[0][:, :, :bs].reshape(nb, hk, d // 2, bs, 2)
    s0 = int(slots[0])
    assert torch.equal(k[s0 // bs, 1, :, s0 % bs, :], key[0, 1].reshape(d // 2, 2))


# Ops that run what they call, if anything (``to`` of the same dtype is a
# no-op; a cast's copy is counted): their callees count, as in the model's op
# counter.
_THROUGH_OPS = {"aten::to", "aten::contiguous", "aten::reshape", "aten::flatten"}
# Ops that only make views or buffers: no computation on any values (only
# the outermost op of a call counts, as in the model's op counter).
_VIEW_OPS = {
    "aten::zeros",
    "aten::view",
    "aten::slice",
    "aten::select",
    "aten::as_strided",
    "aten::reshape",
    "aten::_reshape_alias",
    "aten::alias",
    "aten::empty",
    "aten::empty_strided",
    "aten::detach",
    "aten::unsqueeze",
    "aten::squeeze",
    "aten::transpose",
    "aten::permute",
    "aten::expand",
    "aten::narrow",
    "aten::chunk",
    "aten::split",
    "aten::lift_fresh",
    "aten::flatten",
    "aten::resolve_conj",  # (of Tensor.numpy(): no copy)
    "aten::resolve_neg",
}


@kernel_test
def test_prefill_of_uneven_requests_writes_without_torch_ops(monkeypatch):
    """A prefill step of four 500-token requests (Qwen3-30B-A3B's KV heads),
    each from its own blocks: the groups of 16 slots that aren't consecutive
    (across a request boundary, and the later requests' groups, shifted) are
    rewritten token by token, and no torch op computes in a repeated
    call (the fast path, as in a model's steps; the form's first call, not
    profiled, compiles and prepares). The caches equal those of
    token-by-token writes."""
    pa = _pa()
    g = torch.Generator().manual_seed(7)
    hk, bs, d, n, per = 4, 128, 128, 4, 500
    nb = n * 4
    t = n * per
    key = torch.randn(t, hk, d, generator=g).to(torch.bfloat16)
    value = torch.randn(t, hk, d, generator=g).to(torch.bfloat16)
    slots = torch.cat(
        [torch.arange(per, dtype=torch.int64) + r * 4 * bs for r in range(n)]
    )
    spans = []
    flagged = pa._write_bad_groups

    def spy(bad, *args):
        spans.append(int(bad.numpy()[:, 0].sum()))
        flagged(bad, *args)

    monkeypatch.setattr(pa, "_write_bad_groups", spy)
    caches = []
    for group in (pa.WRITE_GROUP, 1 << 30):
        monkeypatch.setattr(pa, "WRITE_GROUP", group)
        for call in range(2):
            packed = torch.zeros(nb, hk, 2 * bs, d, dtype=torch.bfloat16)
            pk, pv = packed.chunk(2, dim=2)
            if call == 0:
                pa.reshape_and_cache(key, value, pk, pv, slots, "amx")
            else:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU]
                ) as prof:
                    pa.reshape_and_cache(key, value, pk, pv, slots, "amx")
            caches.append(packed)
        ops = sorted(
            {
                e.name
                for e in prof.events()
                if e.name.startswith("aten::")
                and not (
                    e.cpu_parent
                    and e.cpu_parent.name.startswith("aten::")
                    and e.cpu_parent.name not in _THROUGH_OPS
                )
            }
            - _VIEW_OPS
            - _THROUGH_OPS
        )
        assert not ops, f"group {group}: torch ops {ops}"
    # groups of 16 slots that aren't consecutive from a multiple of 16: the
    # one across each request boundary and the later requests' shifted ones
    grp = slots[: t // 16 * 16].view(-1, 16)
    whole = (grp[:, 0] % 16 == 0) & (grp[:, 15] - grp[:, 0] == 15)
    assert spans and set(spans) == {int((~whole).sum())}, spans
    for c in caches[1:]:
        assert torch.equal(c, caches[0])


@kernel_test
@pytest.mark.parametrize(
    "isa,kv", [("amx", "auto"), ("vec", "auto"), ("amx", "fp8_e4m3")]
)
def test_decode_step_writes(isa, kv):
    """A decode step's few tokens (written by one serial program) land as
    when written with the step's tokens of other steps (a parallel write)."""
    pa = _pa()
    g = torch.Generator().manual_seed(11)
    nb, hk, bs, d, t = 4, 2, 32, 64, 40  # 80 rows: a parallel write
    key = torch.randn(t, hk, d, generator=g).to(torch.bfloat16).clamp(-1, 1)
    value = torch.randn(t, hk, d, generator=g).to(torch.bfloat16).clamp(-1, 1)
    slots = torch.randperm(nb * bs, generator=g)[:t]
    slots[5] = -1
    dt = torch.uint8 if kv != "auto" else torch.bfloat16
    caches = []
    for step in (t, 2, 1):
        packed = torch.zeros(nb, hk, 2 * bs, d, dtype=dt)
        pk, pv = packed.chunk(2, dim=2)
        for a in range(0, t, step):
            pa.reshape_and_cache(
                key[a : a + step],
                value[a : a + step],
                pk,
                pv,
                slots[a : a + step],
                isa,
                kv_cache_dtype=kv,
            )
        caches.append(packed)
    assert torch.equal(caches[1], caches[0])
    assert torch.equal(caches[2], caches[0])


@kernel_test
def test_attention_fast_path_across_steps():
    """As in a model: a new plan per step (vLLM makes its scheduler metadata
    every step) and several layers, each with its own caches. From the
    second step on every layer's call takes the fast path (no cache views
    made again), with the step's plan arrays as arguments; outputs against
    f64 each step."""
    pa = _pa()
    heads, d, bs, layers = (8, 2), 64, 32, 3
    seq = [(1, 200), (1, 70), (1, 130)]
    caches = []
    for i in range(layers):
        _, kc, vc, _, _, _, _, bt = _case(
            seq, heads, d, bs, torch.bfloat16, seed=40 + i
        )
        caches.append((kc, vc, bt, *_caches(pa, kc, vc, "amx")))
    made = []
    views = pa._vnni_views
    pa._vnni_views = lambda *a: made.append(1) or views(*a)
    try:
        for step in range(3):
            kl = [L - 2 + step for _, L in seq]
            kvl = torch.tensor(kl, dtype=torch.int32)
            cu = torch.arange(len(seq) + 1, dtype=torch.int32)
            q = torch.randn(len(seq), heads[0], d).to(torch.bfloat16)
            md = pa.get_scheduler_metadata(
                len(seq), heads[0], heads[1], d, kvl, q.dtype, cu, True, -1, "amx", True
            )
            made.clear()
            for kc, vc, bt, pk, pv in caches:
                out = torch.empty_like(q)
                pa.attention_with_kv_cache(
                    q, pk, pv, out, cu, kvl, d**-0.5, True, None, -1, bt, 0.0, md, None
                )
                _check(out, _reference(q, kc, vc, [1] * len(seq), kl, bt, d**-0.5))
            assert step == 0 or not made
    finally:
        pa._vnni_views = views


@kernel_test
def test_decode_plans_reused_while_block_counts_hold():
    """Decode steps whose requests keep their block counts reuse the last
    plan's items (the kernel reads the KV lengths from seq_lens); a step that
    crosses a block boundary gets new items. Outputs against f64 each step."""
    pa = _pa()
    heads, d, bs = (8, 2), 64, 32
    _, kc, vc, _, _, _, _, bt = _case(
        [(1, 100), (1, 60)], heads, d, bs, torch.bfloat16, seed=51
    )
    pk, pv = _caches(pa, kc, vc, "amx")
    cu = torch.arange(3, dtype=torch.int32)
    works = []
    for kl in ([60, 33], [61, 34], [63, 40], [65, 40]):  # the last crosses a block
        kvl = torch.tensor(kl, dtype=torch.int32)
        q = torch.randn(2, heads[0], d).to(torch.bfloat16)
        md = pa.get_scheduler_metadata(
            2, heads[0], heads[1], d, kvl, q.dtype, cu, True, -1, "amx", True
        )
        out = torch.empty_like(q)
        pa.attention_with_kv_cache(
            q, pk, pv, out, cu, kvl, d**-0.5, True, None, -1, bt, 0.0, md, None
        )
        _check(out, _reference(q, kc, vc, [1, 1], kl, bt, d**-0.5))
        works.append(md.work)
    assert works[1] is works[0] and works[2] is works[0]
    assert works[3] is not works[0]


def _write_natives(pa) -> int:
    kernels = (pa._write_kernel(), pa._write_kernel(1), pa._write_groups_kernel())
    if hasattr(pa, "_write_kv_kernel"):  # K and V in one launch
        kernels += (pa._write_kv_kernel(), pa._write_kv_kernel(1))
    return sum(
        e.call.native_calls
        for key, e in pa._PREPARED.items()
        if key[0] in kernels and e.native
    )


@kernel_test
@pytest.mark.parametrize("t,grouped", [(1, False), (4, False), (16, False), (40, True)])
def test_writes_of_fused_qkv_rows_run_natively(t, grouped, monkeypatch):
    """K and V as vLLM passes them, views of its fused qkv projection's rows
    (Llama 3.1 8B: 32 + 8 + 8 heads of 128, rows strided by all heads), are
    written by native calls from the second call on, without copies of the
    rows (a prefill's by groups too), and land as dense rows do."""
    pa = _pa()
    g = torch.Generator().manual_seed(13)
    nb, hq, hk, bs, d = 4, 32, 8, 128, 128
    qkv = torch.randn(t, (hq + 2 * hk) * d, generator=g).to(torch.bfloat16)
    key = qkv[:, hq * d : (hq + hk) * d].view(t, hk, d)
    value = qkv[:, (hq + hk) * d :].view(t, hk, d)
    assert t == 1 or not value.is_contiguous()
    if grouped:
        slots = torch.arange(bs, bs + t)
    else:
        slots = torch.randperm(nb * bs, generator=g)[:t]
    packed = torch.zeros(nb, hk, 2 * bs, d, dtype=torch.bfloat16)
    pk, pv = packed.chunk(2, dim=2)
    pa.reshape_and_cache(key, value, pk, pv, slots, "amx")
    before = _write_natives(pa)
    copies = []
    contiguous = torch.Tensor.contiguous

    def counted(x, *args, **kwargs):
        if x.untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr():
            copies.append(x.shape)
        return contiguous(x, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", counted)
    pa.reshape_and_cache(key, value, pk, pv, slots, "amx")
    monkeypatch.undo()
    assert _write_natives(pa) > before
    assert t == 1 or not copies
    dense = torch.zeros_like(packed)
    dk, dv = dense.chunk(2, dim=2)
    pa.reshape_and_cache(key.contiguous(), value.contiguous(), dk, dv, slots, "amx")
    assert torch.equal(packed, dense)


@kernel_test
def test_negative_slots_are_skipped():
    pa = _pa()
    kc = torch.zeros(2, 1, 32, 32, dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    x = torch.ones(3, 1, 32, dtype=torch.bfloat16)
    pa.reshape_and_cache(x, x, kc, vc, torch.tensor([5, -1, 40]), "amx")
    assert int((kc != 0).sum()) == 2 * 32 and int((vc != 0).sum()) == 2 * 32


@kernel_test
def test_refusals_and_recovery():
    """Mismatched shapes and dtypes raise; a bad call fixes nothing for the next ones."""
    pa = _pa()
    q, kc, vc, ql, kl, cu, kvl, bt = _case(DECODE, (8, 2), 96, 32, torch.bfloat16)
    pk, pv = _caches(pa, kc, vc, "amx")
    md = pa.get_scheduler_metadata(
        len(kvl), 8, 2, 96, kvl, q.dtype, cu, True, -1, "amx", False
    )
    out = torch.empty_like(q)
    with pytest.raises(ValueError):
        pa.attention_with_kv_cache(
            q[:-1], pk, pv, out[:-1], cu, kvl, 0.1, True, None, -1, bt, 0, md, None
        )
    with pytest.raises(TypeError):
        pa.attention_with_kv_cache(
            q.float(),
            pk,
            pv,
            out.float(),
            cu,
            kvl,
            0.1,
            True,
            None,
            -1,
            bt,
            0,
            md,
            None,
        )
    with pytest.raises(TypeError):
        pa.attention_with_kv_cache(
            q, pk, pv, out, cu, kvl, 0.1, True, None, -1, bt, 0, object(), None
        )
    with pytest.raises(NotImplementedError):
        pa.reshape_and_cache(
            q, q, pk, pv, torch.arange(4), "amx", kv_cache_dtype="nvfp4"
        )
    pa.attention_with_kv_cache(
        q, pk, pv, out, cu, kvl, 96**-0.5, True, None, -1, bt, 0, md, None
    )
    _check(out, _reference(q, kc, vc, ql, kl, bt, 96**-0.5))


@kernel_test
def test_inference_mode_and_threads():
    """One plan used inside and outside inference mode, in both orders, and from two
    threads at once; the output is written in place (same storage)."""
    pa = _pa()
    q, kc, vc, ql, kl, cu, kvl, bt = _case(MIXED, (8, 2), 96, 32, torch.bfloat16)
    pk, pv = _caches(pa, kc, vc, "amx")
    ref = _reference(q, kc, vc, ql, kl, bt, 96**-0.5)
    md = pa.get_scheduler_metadata(
        len(kvl), 8, 2, 96, kvl, q.dtype, cu, True, -1, "amx", True
    )

    def call():
        out = torch.empty_like(q)
        ptr = out.data_ptr()
        pa.attention_with_kv_cache(
            q, pk, pv, out, cu, kvl, 96**-0.5, True, None, -1, bt, 0, md, None
        )
        assert out.data_ptr() == ptr
        return out

    _check(call(), ref)
    with torch.inference_mode():
        _check(call(), ref)
    _check(call(), ref)
    results = [None, None]

    def worker(i):
        results[i] = [call() for _ in range(3)]

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for rs in results:
        for r in rs:
            _check(r, ref)


def _latent_ref(q, keys, scale, rank):
    s = (q.double() @ keys.double().T) * scale
    return torch.softmax(s, dim=-1) @ keys[:, :rank].double()


def _latent_cache(seq_lens, bs=32, width=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = len(seq_lens)
    mb = (max(seq_lens) + bs - 1) // bs
    kv = torch.randn(n * mb * bs, width, generator=g).to(torch.bfloat16)
    bt = torch.randperm(n * mb, generator=g).view(n, mb).to(torch.int64)
    r2t = (bt.unsqueeze(-1) * bs + torch.arange(bs)).reshape(n, -1).contiguous()
    return kv, r2t


@kernel_test
@pytest.mark.parametrize("seq_lens", [[1], [5], [1, 300, 33], [64, 1, 129, 7]])
def test_mla_decode(seq_lens):
    mla = _mla()
    kv, r2t = _latent_cache(seq_lens)
    n = len(seq_lens)
    q = torch.randn(n, 4, 96).to(torch.bfloat16)
    o = torch.zeros(n, 4, 64, dtype=torch.bfloat16)
    kvf = kv.view(-1, 1, 96)
    mla.mla_decode(
        q,
        kvf,
        kvf[..., :64],
        o,
        None,
        None,
        None,
        torch.zeros(n, 4, 4, 65),
        r2t,
        torch.arange(n),
        torch.tensor(seq_lens),
        96**-0.5,
        0.0,
        False,
        0,
        None,
        None,
    )
    for i, L in enumerate(seq_lens):
        torch.testing.assert_close(
            o[i].double(),
            _latent_ref(q[i], kv[r2t[i, :L]], 96**-0.5, 64),
            atol=2e-2,
            rtol=2e-2,
        )


@kernel_test
@pytest.mark.parametrize(
    "pre,ext", [([0], [9]), ([64], [17]), ([0, 40, 128], [23, 5, 31]), ([3, 0], [1, 1])]
)
def test_mla_extend(pre, ext):
    mla = _mla()
    seq = [p + e for p, e in zip(pre, ext)]
    kv, r2t = _latent_cache(seq)
    esl = torch.cumsum(torch.tensor([0, *ext[:-1]]), dim=0)
    kx = torch.randn(sum(ext), 96).to(torch.bfloat16)
    for i in range(len(pre)):
        kv[r2t[i, pre[i] : pre[i] + ext[i]]] = kx[int(esl[i]) : int(esl[i]) + ext[i]]
    q = torch.randn(sum(ext), 4, 96).to(torch.bfloat16)
    o = torch.empty(sum(ext), 4, 64, dtype=torch.bfloat16)
    kvf, k3 = kv.view(-1, 1, 96), kx.unsqueeze(1)
    mla.mla_extend(
        q,
        k3,
        k3[..., :64],
        o,
        kvf,
        kvf[..., :64],
        r2t,
        torch.arange(len(pre)),
        torch.tensor(seq),
        torch.tensor(ext),
        esl,
        max(ext),
        96**-0.5,
        0.0,
        False,
        0,
        None,
        None,
        None,
    )
    for i, (p, e) in enumerate(zip(pre, ext)):
        s = int(esl[i])
        for t in range(e):
            ref = _latent_ref(q[s + t], kv[r2t[i, : p + t + 1]], 96**-0.5, 64)
            torch.testing.assert_close(o[s + t].double(), ref, atol=2e-2, rtol=2e-2)


@kernel_test
def test_mla_cache_write_and_refusals():
    mla = _mla()
    cache = torch.zeros(8, 16, 96, dtype=torch.bfloat16)
    kv_c = torch.randn(37, 64).to(torch.bfloat16)
    k_pe = torch.randn(37, 32).to(torch.bfloat16)
    slots = torch.randperm(128)[:37]
    mla.concat_and_cache(kv_c, k_pe, cache, slots)
    flat = cache.view(-1, 96)
    assert torch.equal(flat[slots], torch.cat([kv_c, k_pe], dim=-1))
    untouched = torch.ones(128, dtype=torch.bool)
    untouched[slots] = False
    assert bool((flat[untouched] == 0).all())
    q = torch.randn(1, 4, 96).to(torch.bfloat16)
    kvf = flat.view(-1, 1, 96)
    o = torch.zeros(1, 4, 64, dtype=torch.bfloat16)
    args = (
        torch.zeros(1, 4, 4, 65),
        torch.arange(128).view(1, -1),
        torch.arange(1),
        torch.tensor([5]),
        0.1,
        0.0,
        False,
    )
    with pytest.raises(NotImplementedError):
        mla.mla_decode(
            q, kvf, kvf[..., :64], o, None, None, None, *args, 16, None, None
        )
    with pytest.raises(TypeError):
        mla.mla_decode(
            q.float(), kvf, kvf[..., :64], o, None, None, None, *args, 0, None, None
        )


@kernel_test
@pytest.mark.parametrize("vnni", [False, True])
@pytest.mark.parametrize(
    "n,b,p,out_dim", [(8, 32, 32, 32), (3, 37, 64, 96), (2, 1, 128, 32)]
)
def test_bmm_cpu(vnni, n, b, p, out_dim):
    """vLLM's bmm_cpu (mat2 [N, L, P], out-features L) against f64, plain and with
    convert_weight_packed's VNNI weights, with ragged row counts; a strided (head-major
    view of a token-major) mat1 and out as MLA's absorbed projections pass them."""
    mla = _mla()
    g = torch.Generator().manual_seed(n * b + p)
    x = torch.randn(b, n, p, generator=g).to(torch.bfloat16)
    w = torch.randn(n, out_dim, p, generator=g).to(torch.bfloat16)
    ref = torch.bmm(x.transpose(0, 1).double(), w.double().transpose(1, 2))
    mat2 = mla.convert_weight_packed(w) if vnni else w
    assert mat2.shape == w.shape
    out = torch.empty(b, n, out_dim, dtype=torch.bfloat16)
    mla.bmm_cpu(out.transpose(0, 1), x.transpose(0, 1), mat2, vnni, None)
    torch.testing.assert_close(out.transpose(0, 1).double(), ref, atol=2e-2, rtol=2e-2)
    out2 = torch.empty(n, b, out_dim, dtype=torch.bfloat16)
    mla.bmm_cpu(out2, x.transpose(0, 1).contiguous(), mat2, vnni, None)
    assert torch.equal(out2, out.transpose(0, 1))


@kernel_test
def test_bmm_cpu_refusals():
    mla = _mla()
    a = torch.zeros(2, 4, 8, dtype=torch.bfloat16)
    w = torch.zeros(2, 32, 8, dtype=torch.bfloat16)
    out = torch.empty(2, 4, 32, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError):
        mla.bmm_cpu(out, a, w, False, torch.ones(2))
    with pytest.raises(ValueError):
        mla.bmm_cpu(out, a, w[:, :16], False, None)
    with pytest.raises(TypeError):
        mla.bmm_cpu(out.float(), a.float(), w.float(), False, None)
    with pytest.raises(ValueError):
        mla.convert_weight_packed(torch.zeros(2, 32, 7, dtype=torch.bfloat16))


@pytest.mark.parametrize("threads, nsplit", [(8, 11), (48, 16), (64, 32)])
def test_kv_split_follows_omp_threads(monkeypatch, threads, nsplit):
    """The KV splits are about all blocks / (OMP_NUM_THREADS x
    SPLIT_PER_THREAD) (at least SPLIT_MIN_BLOCKS, but one where the threads are
    enough for every block): one request of 32 blocks on 2 KV heads, 64 blocks in
    all, gives splits of 3 at 8 threads (11 splits), of 2 at 48 (16) and of 1 at
    64 (32)."""
    pa = _pa()
    monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
    kvl = torch.tensor([32 * 128], dtype=torch.int32)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    md = pa.get_scheduler_metadata(
        1, 8, 2, 128, kvl, torch.bfloat16, cu, True, -1, "amx", True, block_size=128
    )
    assert md.nsplit == nsplit


@kernel_test
def test_cache_writes_refuse_slots_past_the_cache():
    """A slot past the cache raises IndexError (and ValueError) before any
    write; negative slots are skipped, as vLLM's. The caches are the first
    blocks (rows) of parents with one more, so a write past them lands in
    the parents' guard."""
    pa, mla = _pa(), _mla()
    k = torch.randn(3, 2, 16, dtype=torch.bfloat16)
    for isa in ("amx", "vec"):
        kp = torch.zeros(5, 2, 8, 16, dtype=torch.bfloat16)
        vp = torch.zeros_like(kp)
        kc, vc = kp[:4], vp[:4]
        with pytest.raises(IndexError) as raised:
            pa.reshape_and_cache(k, k, kc, vc, torch.tensor([0, 32, 1]), isa)
        assert isinstance(raised.value, ValueError)
        assert not kp.any() and not vp.any()
        pa.reshape_and_cache(k, k, kc, vc, torch.tensor([31, -1, 0]), isa)
        assert kc.any() and not kp[4].any() and not vp[4].any()
        # A repeated call (the fast path, no host check) skips a slot past
        # the cache in the kernels: nothing lands in the guard.
        pa.reshape_and_cache(k, k, kc, vc, torch.tensor([0, 32, 1]), isa)
        assert not kp[4].any() and not vp[4].any()
    parent = torch.zeros(3, 4, 24, dtype=torch.bfloat16)
    cache = parent[:2]
    kv_c, k_pe = (
        torch.randn(3, 16, dtype=torch.bfloat16),
        torch.randn(3, 8, dtype=torch.bfloat16),
    )
    with pytest.raises(IndexError):
        mla.concat_and_cache(kv_c, k_pe, cache, torch.tensor([0, 8, 1]))
    assert not parent.any()
    mla.concat_and_cache(kv_c, k_pe, cache, torch.tensor([7, -1, 0]))
    assert torch.equal(cache.reshape(-1, 24)[7], torch.cat([kv_c[0], k_pe[0]]))
    assert not parent[2].any()


def _guarded(nb, hk, bs, d, kv):
    """Caches of ``nb`` blocks that are the first blocks of parents with one
    more (the guard): K and V windows of one base for ``kv``, else two
    tensors. Returns the caches and the guards."""
    if kv:
        base = torch.zeros(nb + 1, hk, 2 * bs, d, dtype=torch.bfloat16)
        kc, vc = base[:nb].chunk(2, dim=2)
        return kc, vc, (base[nb],)
    kp = torch.zeros(nb + 1, hk, bs, d, dtype=torch.bfloat16)
    vp = torch.zeros_like(kp)
    return kp[:nb], vp[:nb], (kp[nb], vp[nb])


@kernel_test
@pytest.mark.parametrize(
    "case", ["write-amx", "write-vec", "kv-serial", "kv", "groups"]
)
def test_slots_past_the_cache_skipped_by_every_write(case):
    """Each write kernel (_write for VNNI and row-major caches, the serial and
    parallel K+V writes, the grouped write) skips a slot past the cache once
    the form's first call (which raises) is done: the later call writes the
    other tokens as a write without that slot does, natively, and nothing
    lands in the parents' guard block."""
    pa = _pa()
    nb, hk, bs, d = 4, 2, 32, 16
    t = {"write-amx": 12, "write-vec": 12, "kv-serial": 3, "kv": 12, "groups": 32}
    t = t[case]
    isa = "vec" if case == "write-vec" else "amx"
    kv = case.startswith("kv")
    g = torch.Generator().manual_seed(17)
    key = torch.randn(t, hk, d, generator=g).to(torch.bfloat16)
    value = torch.randn(t, hk, d, generator=g).to(torch.bfloat16)
    if case == "groups":
        good = torch.arange(t)
        bad = torch.cat([torch.arange(16), torch.arange(nb * bs, nb * bs + 16)])
    else:
        good = torch.randperm(nb * bs, generator=g)[:t]
        bad = good.clone()
        bad[1] = nb * bs
    kc, vc, guards = _guarded(nb, hk, bs, d, kv)
    with pytest.raises(IndexError):
        pa.reshape_and_cache(key, value, kc, vc, bad, isa)
    assert not kc.any() and not vc.any()
    pa.reshape_and_cache(key, value, kc, vc, good, isa)
    keep = bad < nb * bs
    rk, rv, _ = _guarded(nb, hk, bs, d, kv)
    pa.reshape_and_cache(key[keep], value[keep], rk, rv, bad[keep], isa)
    kc.zero_()
    vc.zero_()
    before = _write_natives(pa)
    pa.reshape_and_cache(key, value, kc, vc, bad, isa)
    assert _write_natives(pa) > before
    assert all(not x.any() for x in guards)
    assert torch.equal(kc, rk) and torch.equal(vc, rv)


@kernel_test
def test_write_forms_key_the_token_count_only_for_groups(monkeypatch):
    """Writes into row-major caches make one fast form for every token count
    past a group; VNNI caches written by groups make one per token count.
    Fast forms are dropped oldest first, one at a time, and
    clear_fast_paths forgets them all."""
    pa = _pa()
    nb, hk, bs, d = 4, 2, 32, 16
    g = torch.Generator().manual_seed(19)
    x = torch.randn(40, hk, d, generator=g).to(torch.bfloat16)
    for isa, forms in (("vec", 1), ("amx", 3)):
        kc, vc, _ = _guarded(nb, hk, bs, d, False)
        n0 = len(pa._WRITE_FAST)
        for t in (16, 24, 32):
            for _ in range(2):
                pa.reshape_and_cache(x[:t], x[:t], kc, vc, torch.arange(t), isa)
        assert len(pa._WRITE_FAST) - n0 == forms
    monkeypatch.setattr(pa, "FAST_ENTRIES", len(pa._WRITE_FAST))
    oldest, newest = list(pa._WRITE_FAST)[0], list(pa._WRITE_FAST)[-1]
    kc, vc, _ = _guarded(nb, hk, bs, d, False)
    pa.reshape_and_cache(x[:3], x[:3], kc, vc, torch.arange(3), "amx")
    assert oldest not in pa._WRITE_FAST and newest in pa._WRITE_FAST
    assert len(pa._WRITE_FAST) == pa.FAST_ENTRIES
    pa.clear_fast_paths()
    assert not pa._WRITE_FAST and not pa._ATTN_FAST
    assert not pa._ATTN_LAYERS and not pa._WRITE_LAYERS
    pa.reshape_and_cache(x[:3], x[:3], kc, vc, torch.arange(3), "amx")
    pa.reshape_and_cache(x[:3], x[:3], kc, vc, torch.arange(3), "amx")
    assert len(pa._WRITE_FAST) == 1


@kernel_test
def test_attention_into_a_permuted_output():
    """A transposed (dense, permuted) output is written as a contiguous one,
    on the first call and later ones, against f64."""
    pa = _pa()
    heads, d, bs = (8, 2), 64, 32
    q, kc, vc, qlens, kvlens, cu, kvl, bt = _case(
        MIXED, heads, d, bs, torch.bfloat16, seed=53
    )
    pk, pv = _caches(pa, kc, vc, "amx")
    ref = _reference(q, kc, vc, qlens, kvlens, bt, d**-0.5)
    md = pa.get_scheduler_metadata(
        len(kvl), heads[0], heads[1], d, kvl, q.dtype, cu, True, -1, "amx", True
    )
    for _ in range(2):
        out = torch.empty(heads[0], q.size(0), d, dtype=q.dtype).transpose(0, 1)
        pa.attention_with_kv_cache(
            q, pk, pv, out, cu, kvl, d**-0.5, True, None, -1, bt, 0.0, md, None
        )
        _check(out, ref)


@kernel_test
def test_attention_fast_path_checks_shapes():
    """After a layer's calls take the fast paths, an output or a query whose
    shape doesn't match raises as on the first call (a shorter output would
    be written past its end), and the next good call is still right."""
    pa = _pa()
    heads, d, bs = (8, 2), 64, 32
    q, kc, vc, qlens, kvlens, cu, kvl, bt = _case(
        DECODE, heads, d, bs, torch.bfloat16, seed=55
    )
    pk, pv = _caches(pa, kc, vc, "amx")
    ref = _reference(q, kc, vc, qlens, kvlens, bt, d**-0.5)
    md = pa.get_scheduler_metadata(
        len(kvl), heads[0], heads[1], d, kvl, q.dtype, cu, True, -1, "amx", True
    )

    def call(query, out):
        pa.attention_with_kv_cache(
            query, pk, pv, out, cu, kvl, d**-0.5, True, None, -1, bt, 0.0, md, None
        )

    for _ in range(3):  # the slow path, the fast path, the layer path
        out = torch.empty_like(q)
        call(q, out)
        _check(out, ref)
    with pytest.raises(ValueError):
        call(q, torch.empty(q.size(0) - 1, *q.shape[1:], dtype=q.dtype))
    with pytest.raises(ValueError):
        call(q, torch.empty(q.size(0), heads[0] // 2, d, dtype=q.dtype))
    with pytest.raises(ValueError):
        call(q[:, : heads[0] // 2], torch.empty_like(q[:, : heads[0] // 2]))
    out = torch.empty_like(q)
    call(q, out)
    _check(out, ref)


def _plan_spec(rnd, nreq):
    seq = []
    for _ in range(nreq):
        ql = 1 if rnd.random() < 0.6 else rnd.randint(1, 300)
        seq.append((ql, ql + (rnd.randint(0, 5000) if rnd.random() < 0.9 else 0)))
    return seq


@pytest.mark.parametrize(
    "requests,kv,block,splits,busiest",
    [
        (1, 250, 128, 1, 2),  # 8 pairs of 2 blocks: a split would save one block
        (1, 500, 128, 4, 1),  # enough threads for every block
        (1, 2048, 128, 8, 2),
        (4, 500, 128, 2, 2),
        (8, 500, 128, 1, 4),  # even without splits
        (16, 500, 128, 1, 8),
        (1, 40, 16, 1, 3),  # would save 2 blocks, but of 16 tokens
        (1, 500, 16, 16, 4),
    ],
)
def test_decode_splits_only_where_they_pay(
    requests, kv, block, splits, busiest, monkeypatch
):
    """KV splits of a decode step of equal lengths on 64 threads, and the blocks of
    the thread with most (OpenMP's static chunks of the grid order)."""
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    pa = _pa()
    cu = torch.arange(requests + 1, dtype=torch.int32)
    kvl = torch.full((requests,), kv, dtype=torch.int32)
    plan = pa.get_scheduler_metadata(
        requests, 32, 8, 128, kvl, torch.bfloat16, cu, True, -1, "amx", True
    )
    pa._plan_items(plan, block)
    blocks = plan.work[:, pa._KB1] - plan.work[:, pa._KB0]
    assert plan.nsplit == splits
    assert int(blocks.sum()) == requests * -(-kv // block)
    per = -(-plan.buffers["order"].size(0) // 64)
    threads = blocks[plan.buffers["order"][:, 0].long()].split(per)
    assert max(int(t.sum()) for t in threads) == busiest


def test_plan_of_a_step_without_queries():
    """A step without queries (an empty or a zero query_start_loc) gets a plan
    without items. No kernel runs."""
    pa = _pa()
    for qsl in (torch.empty(0, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)):
        kvl = torch.empty(0, dtype=torch.int32)
        plan = pa.get_scheduler_metadata(
            0, 8, 2, 64, kvl, torch.bfloat16, qsl, True, -1, "amx", True, block_size=16
        )
        assert plan.work.shape[0] == 0 and plan.tok.shape[0] == 0


@pytest.mark.parametrize("few", [False, True])
def test_numpy_plans_equal_the_loop(few, monkeypatch):
    """Plans of more than PLAN_LOOP_MAX requests, or of more than
    PLAN_LOOP_TOKENS tokens (``few``: up to PLAN_LOOP_MAX requests, prefills
    of up to 2048 tokens among them), are built in numpy: the same items,
    tokens, phase-2 tokens and grid order as the Python loop over random
    steps (mixed lengths, windows, dynamic causal, splits, thread counts,
    block sizes up to sub-blocks), and these plans don't take the loop. No
    kernel runs."""
    pa = _pa()
    rnd = random.Random(6 if few else 5)
    loop = pa._plan_items_loop

    def no_loop(*_):
        raise AssertionError("this plan was built by the loop")

    monkeypatch.setattr(pa, "_plan_items_loop", no_loop)
    for _ in range(150):
        monkeypatch.setenv("OMP_NUM_THREADS", str(rnd.choice([1, 8, 64, 96])))
        if few:
            seq = _plan_spec(rnd, rnd.randint(1, pa.PLAN_LOOP_MAX))
            ql = rnd.randint(pa.PLAN_LOOP_TOKENS + 1, 2048)
            seq[rnd.randrange(len(seq))] = (ql, ql + rnd.choice([0, 0, 37, 3000]))
        else:
            seq = _plan_spec(rnd, rnd.randint(pa.PLAN_LOOP_MAX + 1, 60))
        hq, hk = rnd.choice([(32, 8), (8, 2), (4, 4), (16, 1), (28, 4)])
        cu = torch.tensor([0] + [s[0] for s in seq]).cumsum(0, dtype=torch.int32)
        kvl = torch.tensor([s[1] for s in seq], dtype=torch.int32)
        causal, split = rnd.random() < 0.8, rnd.random() < 0.6
        window = rnd.choice([-1, -1, 64, 700])
        dyn = torch.tensor([rnd.random() < 0.5 for _ in seq])
        dyn = dyn if rnd.random() < 0.2 else None
        bs = rnd.choice([16, 32, 128, 1024, 2048])
        a, b = (
            pa.get_scheduler_metadata(
                len(seq),
                hq,
                hk,
                64,
                kvl,
                torch.bfloat16,
                cu,
                causal,
                window,
                "amx",
                split,
                dyn,
            )
            for _ in range(2)
        )
        loop(a, bs)
        pa._plan_items_built(b, bs)
        assert (a.q_tile, a.nsplit) == (b.q_tile, b.nsplit)
        for x, y in (
            (a.work, b.work),
            (a.tok, b.tok),
            (a.buffers["tok2"], b.buffers["tok2"]),
            (a.buffers["order"], b.buffers["order"]),
        ):
            assert torch.equal(x, y)


@kernel_test
@pytest.mark.parametrize("isa,dtype", [("amx", torch.bfloat16), ("vec", torch.float32)])
def test_step_of_many_requests(isa, dtype):
    """A step of 20 requests (decodes, prefills and extends; its plan built in
    numpy) against f64."""
    pa = _pa()
    heads, d, bs = (8, 2), 64, 32
    rnd = random.Random(7)
    seq = []
    for i in range(20):
        ql = rnd.randint(1, 40) if i % 3 == 0 else 1
        seq.append((ql, ql + rnd.randint(0, 300)))
    q, kc, vc, qlens, kvlens, cu, kvl, bt = _case(seq, heads, d, bs, dtype, seed=57)
    pk, pv = _caches(pa, kc, vc, isa)
    out = _run(pa, q, pk, pv, cu, kvl, bt, isa, True)
    _check(out, _reference(q, kc, vc, qlens, kvlens, bt, d**-0.5))


def _compiles(kernel) -> int:
    """Compiles of a Helion kernel so far (one per bound kernel and config)."""
    return sum(len(bk._compile_cache) for bk in kernel._bound_kernels.values())


@kernel_test
@pytest.mark.parametrize("isa,dtype", [("amx", torch.bfloat16), ("vec", torch.float32)])
def test_one_compile_across_token_counts(isa, dtype):
    """Test that the cache writes and the attention kernel compile once per
    form for any token count: decode steps of 1, 3 and 13 requests (with
    their own KV split counts), then prefill and extend steps of 5, 17 and 2
    tokens (one form; 17 leaves a partial query tile), against f64, and that
    later calls of each form run natively."""
    pa = _pa()
    heads, d, bs = (8, 2), 80, 32  # a head size of its own in this file
    attn = pa._attention_kernel()
    writes = (pa._write_kernel(), pa._write_kernel(1), pa._write_groups_kernel())
    a0, w0 = _compiles(attn), [_compiles(k) for k in writes]
    steps = [
        [(1, 40)],
        [(1, 213), (1, 1), (1, 129)],
        [(1, 7 + 31 * i) for i in range(13)],
        [(5, 5)],
        [(17, 300)],
        [(2, 2), (1, 9)],
    ]
    for i, seq in enumerate(steps):
        q, kc, vc, ql, kl, cu, kvl, bt = _case(seq, heads, d, bs, dtype, seed=i)
        pk, pv = _caches(pa, kc, vc, isa)
        _check(
            _run(pa, q, pk, pv, cu, kvl, bt, isa, True),
            _reference(q, kc, vc, ql, kl, bt, d**-0.5),
        )
    # Attention: a decode form and a prefill/extend form; each write kernel
    # (parallel, serial for a few rows, VNNI groups) one form per cache (K, V).
    assert _compiles(attn) - a0 == 2
    for kernel, c0 in zip(writes, w0):
        assert _compiles(kernel) - c0 <= 2
    natives = [
        e.call.native_calls
        for key, e in pa._PREPARED.items()
        if key[0] is attn and e.native
    ]
    assert sum(natives) >= len(steps) - 2


@kernel_test
def test_attention_without_options_runs_natively():
    """Without ALiBi slopes and sinks, the second call of a form takes the
    native prepared call: the two stand-ins are distinct tensors (a native
    plan takes no tensor twice; one stand-in for both kept every call on
    the general path)."""
    pa = _pa()
    q, kc, vc, ql, kl, cu, kvl, bt = _case(DECODE, (4, 4), 48, 32, torch.bfloat16)
    pk, pv = _caches(pa, kc, vc, "amx")

    def native_calls():
        kernel = pa._attention_kernel()
        return sum(
            e.call.native_calls
            for key, e in pa._PREPARED.items()
            if key[0] is kernel and e.native
        )

    _run(pa, q, pk, pv, cu, kvl, bt, "amx", True)
    before = native_calls()
    out = _run(pa, q, pk, pv, cu, kvl, bt, "amx", True)
    assert native_calls() > before
    _check(out, _reference(q, kc, vc, ql, kl, bt, 48**-0.5))


def test_exp_makes_no_denormals():
    """The weights' exp: 8e-4 of torch's where weights matter, 0 for masked
    scores, and a normal number in between (a denormal costs a microcode assist
    per vector; the squarings before the last one are larger)."""
    pa = _pa()
    near = torch.linspace(-8, 0, 100001)
    rel = pa._exp_bf16(near).double() / near.double().exp() - 1
    assert rel.abs().max() < 8e-4
    far = torch.linspace(-200, -8, 200001)
    far = torch.cat([far, torch.tensor([-3.4028234663852886e38, -73.0, -73.00001])])
    out = pa._exp_bf16(far)
    assert (out[far < -73] == 0).all()
    assert (out[far >= -73] >= torch.finfo(torch.float32).tiny).all()


def _errors_by_split(monkeypatch, seeds):
    """Per seed, the largest error against f64 (relative to the largest output) of
    decode steps whose items walk all 16 blocks of a request, and one block each."""
    pa = _pa()
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    monkeypatch.setattr(pa, "SPLIT_MIN_BLOCKS", 1)
    seq, errors = [(1, 2048)] * 4, []
    for seed in seeds:
        q, kc, vc, ql, kl, cu, kvl, bt = _case(
            seq, (8, 2), 128, 128, torch.bfloat16, seed
        )
        q = q * 2  # peaked weights: a few of them carry a row
        ref = _reference(q, kc, vc, ql, kl, bt, 128**-0.5)
        pk, pv = _caches(pa, kc, vc, "amx")
        row = []
        for split, nsplit in ((False, 1), (True, 16)):
            pa._DECODE_PLANS.clear()
            md = pa.get_scheduler_metadata(
                4, 8, 2, 128, kvl, q.dtype, cu, True, -1, "amx", split, block_size=128
            )
            assert md.nsplit == nsplit
            out = _run(pa, q, pk, pv, cu, kvl, bt, "amx", split)
            row.append(((out.double() - ref).abs().max() / ref.abs().max()).item())
        errors.append(row)
    return torch.tensor(errors)


@kernel_test
def test_error_does_not_grow_with_the_blocks_of_an_item(monkeypatch):
    """Weights are rounded to bf16 against the row's running maximum: an item of
    many blocks must be as accurate as items of one block."""
    many, one = _errors_by_split(monkeypatch, range(8)).mean(0)
    assert many < 1.2 * one
