"""Tests for the paged attention and MLA ops of helion_mlir_cpu_utils (vLLM's
CPU attention ops as Helion kernels): results against float64 definitions
(vLLM's test references in f64) with vLLM's tolerances, fp8 cache bytes
against torch's casts, edge lengths, and the wrappers' checks and thread
safety. The kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import math
import os
import threading

import pytest
import torch

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1 to run",
)
pytestmark = kernel_test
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


def test_negative_slots_are_skipped():
    pa = _pa()
    kc = torch.zeros(2, 1, 32, 32, dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    x = torch.ones(3, 1, 32, dtype=torch.bfloat16)
    pa.reshape_and_cache(x, x, kc, vc, torch.tensor([5, -1, 40]), "amx")
    assert int((kc != 0).sum()) == 2 * 32 and int((vc != 0).sum()) == 2 * 32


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


@pytest.mark.parametrize("threads, nsplit", [(8, 4), (64, 16)])
def test_kv_split_follows_omp_threads(monkeypatch, threads, nsplit):
    """The KV split's chunks are about all blocks / OMP_NUM_THREADS (at least
    SPLIT_MIN_BLOCKS): one request of 32 blocks on 2 KV heads, 64 blocks in
    all, gives chunks of 8 at 8 threads (4 splits) and of 2 at 64 (16)."""
    pa = _pa()
    monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
    kvl = torch.tensor([32 * 128], dtype=torch.int32)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    md = pa.get_scheduler_metadata(
        1, 8, 2, 128, kvl, torch.bfloat16, cu, True, -1, "amx", True, block_size=128
    )
    assert md.nsplit == nsplit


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
