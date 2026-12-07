"""Tests for the Helion kernels of the layers vLLM runs as ``forward_native``
under Inductor on x86: RMSNorm (plain, fused add, Gemma-style;
``helion_mlir_cpu_utils.vllm_norm``), q/k split + per-head norm + NeoX RoPE
(``vllm_rope``) and the embedding gather (``vllm_embed``).

Outputs are checked against f64 with vLLM's tolerances (``vllm/ir/
tolerances.py``: bf16 atol 1e-3 rtol 1.6e-2, f32 1e-5 / 1.3e-6, f16 the
RMSNorm override 1e-2 / 2e-3), at the models' sizes and ragged ones that leave
partial tiles. The kernels compile, so these tests run only with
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

TOL = {
    torch.bfloat16: (1e-3, 1.6e-2),
    torch.float16: (1e-2, 2e-3),
    torch.float32: (1e-5, 1.3e-6),
}


def _close(out, ref):
    atol, rtol = TOL[out.dtype]
    torch.testing.assert_close(out.double(), ref, atol=atol, rtol=rtol, check_dtype=False)


def _rms64(x, w, eps, plus_one=False):
    w = w.double() + (1.0 if plus_one else 0.0)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _vn():
    from helion_mlir_cpu_utils import vllm_norm

    return vllm_norm


@kernel_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("rows, hidden", [(1, 2048), (7, 896), (23, 2304), (130, 1024), (5, 300)])
@pytest.mark.parametrize("plus_one", [False, True])
def test_rms_norm(rows, hidden, dtype, plus_one):
    """Test RMSNorm and fused add + RMSNorm against f64, twice per shape
    (the second call takes the prepared native call)."""
    vn = _vn()
    torch.manual_seed(0)
    for _ in range(2):
        x = torch.randn(rows, hidden, dtype=dtype)
        r = torch.randn(rows, hidden, dtype=dtype)
        w = torch.randn(hidden, dtype=dtype) * (0.1 if plus_one else 1.0)
        out = vn.gemma_rms_norm(x, w, 1e-6) if plus_one else vn.rms_norm(x, w, 1e-6)
        _close(out, _rms64(x.double(), w, 1e-6, plus_one))
        if plus_one:
            out, total = vn.gemma_fused_add_rms_norm(x, r, w, 1e-6)
        else:
            out, total = vn.fused_add_rms_norm(x, r, w, 1e-6)
        s = x.double() + r.double()
        _close(out, _rms64(s, w, 1e-6, plus_one))
        _close(total, s)


@kernel_test
def test_rms_norm_edges():
    """Test zero rows, no weight, rank 3, strided input, empty input."""
    vn = _vn()
    x = torch.randn(9, 256, dtype=torch.bfloat16)
    x[::2] = 0
    w = torch.randn(256, dtype=torch.bfloat16)
    _close(vn.rms_norm(x, w, 1e-5), _rms64(x.double(), w, 1e-5))
    _close(vn.rms_norm(x, None, 1e-5), _rms64(x.double(), torch.ones(256), 1e-5))
    x3 = torch.randn(2, 3, 256, dtype=torch.bfloat16)
    _close(vn.rms_norm(x3, w, 1e-5), _rms64(x3.double(), w, 1e-5))
    xs = torch.randn(5, 512, dtype=torch.bfloat16)[:, :256]
    _close(vn.rms_norm(xs, w, 1e-5), _rms64(xs.double(), w, 1e-5))
    e = vn.rms_norm(torch.empty(0, 256, dtype=torch.bfloat16), w, 1e-5)
    assert e.shape == (0, 256)
    o, t = vn.fused_add_rms_norm(x, x, w, 1e-5)  # same tensor twice
    _close(t, 2 * x.double())
    _close(o, _rms64(2 * x.double(), w, 1e-5))


@kernel_test
def test_norm_wrappers_refuse_mismatches():
    """Test refusals: variance_size, dtype, weight shape, residual shape."""
    vn = _vn()
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    w = torch.randn(64, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError):
        vn.rms_norm(x, w, 1e-6, 4)
    with pytest.raises(TypeError):
        vn.rms_norm(x.double(), w, 1e-6)
    with pytest.raises(ValueError):
        vn.rms_norm(x, w[:32], 1e-6)
    with pytest.raises(ValueError):
        vn.fused_add_rms_norm(x, x[:2], w, 1e-6)
    assert not vn.rms_norm_supports_args(x, w, 1e-6, 4)
    assert vn.rms_norm_supports_args(x, w, 1e-6)


@kernel_test
@pytest.mark.parametrize("first_inference", [False, True])
def test_norm_inference_mode_both_orders(first_inference):
    """Test the norm inside and outside torch.inference_mode, in both orders."""
    vn = _vn()
    x = torch.randn(6, 192, dtype=torch.bfloat16)
    w = torch.randn(192, dtype=torch.bfloat16)
    for inference in (first_inference, not first_inference):
        with torch.inference_mode(inference):
            _close(vn.rms_norm(x, w, 1e-6), _rms64(x.double(), w, 1e-6))


@kernel_test
def test_norm_two_threads_fresh_outputs():
    """Test two threads on one prepared call, and fresh outputs per call."""
    vn = _vn()
    w = torch.randn(320, dtype=torch.bfloat16)
    vn.fused_add_rms_norm(torch.randn(11, 320, dtype=torch.bfloat16),
                          torch.randn(11, 320, dtype=torch.bfloat16), w, 1e-6)
    errors = []

    def work(seed):
        g = torch.Generator().manual_seed(seed)
        try:
            for _ in range(20):
                x = torch.randn(11, 320, generator=g).bfloat16()
                r = torch.randn(11, 320, generator=g).bfloat16()
                o, t = vn.fused_add_rms_norm(x, r, w, 1e-6)
                _close(o, _rms64(x.double() + r.double(), w, 1e-6))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=work, args=(s,)) for s in (1, 2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors, errors
    x = torch.randn(11, 320, dtype=torch.bfloat16)
    a = vn.rms_norm(x, w, 1e-6)
    b = vn.rms_norm(x, w, 1e-6)
    assert a.data_ptr() != b.data_ptr()


@kernel_test
def test_norm_odd_first_call_keeps_native_path():
    """Test that a strided first call doesn't fix the slow path."""
    vn = _vn()
    w = torch.randn(128, dtype=torch.bfloat16)
    xs = torch.randn(13, 256, dtype=torch.bfloat16)[:, :128]
    _close(vn.rms_norm(xs, w, 1e-6), _rms64(xs.double(), w, 1e-6))
    x = xs.contiguous()
    _close(vn.rms_norm(x, w, 1e-6), _rms64(x.double(), w, 1e-6))
    key = ("rms", x.dtype, x.shape, w.dtype, 1e-6, False)
    assert key in vn._PREPARED and vn._PREPARED[key].call is not None


def _rope64(qkv, pos, cache, hq, hkv, d, qw, kw, eps):
    t, half = qkv.shape[0], d // 2
    x = qkv.double().view(t, -1, d)
    c = cache.double()[pos.long()]
    cos, sin = c[:, None, :half], c[:, None, half:]
    outs = []
    for xs, w in ((x[:, :hq], qw), (x[:, hq:hq + hkv], kw)):
        if w is not None:
            xs = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps) * w.double()
        x1, x2 = xs[..., :half], xs[..., half:]
        outs.append(torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1).reshape(t, -1))
    return outs


@kernel_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "tokens, hq, hkv, d, norm",
    [(1, 32, 8, 128, True), (7, 16, 8, 128, True), (23, 32, 8, 64, False),
     (130, 14, 2, 64, False), (65, 32, 8, 128, True)],
)
def test_qk_norm_rope(tokens, hq, hkv, d, norm, dtype):
    """Test q/k split + per-head norm + NeoX RoPE against f64, positions
    including the cache's first and last rows."""
    from helion_mlir_cpu_utils.vllm_rope import qk_norm_rope

    torch.manual_seed(0)
    qkv = torch.randn(tokens, (hq + 2 * hkv) * d, dtype=dtype)
    cache = torch.randn(4096, d, dtype=dtype)
    pos = torch.randint(0, 4096, (tokens,))
    pos[0] = 4095
    pos[-1] = 0
    qw = torch.randn(d, dtype=dtype) if norm else None
    kw = torch.randn(d, dtype=dtype) if norm else None
    q, k = qk_norm_rope(qkv, pos, cache, hq, hkv, d, qw, kw, 1e-6)
    rq, rk = _rope64(qkv, pos, cache, hq, hkv, d, qw, kw, 1e-6)
    _close(q, rq)
    _close(k, rk)


@kernel_test
def test_qk_norm_rope_refuses():
    from helion_mlir_cpu_utils.vllm_rope import qk_norm_rope

    qkv = torch.randn(3, 48 * 64, dtype=torch.bfloat16)
    pos = torch.zeros(3, dtype=torch.int64)
    with pytest.raises(NotImplementedError):  # partial rotary
        qk_norm_rope(qkv, pos, torch.randn(10, 32).bfloat16(), 32, 8, 64)
    with pytest.raises(ValueError):
        qk_norm_rope(qkv, pos[:2], torch.randn(10, 64).bfloat16(), 32, 8, 64)
    with pytest.raises(ValueError):
        qk_norm_rope(qkv, pos, torch.randn(10, 64).bfloat16(), 30, 8, 64)


@kernel_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens, vocab, hidden", [(1, 1000, 2048), (7, 5000, 2304), (130, 300, 96)])
@pytest.mark.parametrize("scaled", [False, True])
def test_embedding(tokens, vocab, hidden, dtype, scaled):
    """Test the gather exactly (scaled: within tolerance), ids at both ends."""
    from helion_mlir_cpu_utils.vllm_embed import embedding

    torch.manual_seed(0)
    w = torch.randn(vocab, hidden, dtype=dtype)
    ids = torch.randint(0, vocab, (tokens,))
    ids[0] = vocab - 1
    ids[-1] = 0
    s = torch.tensor([hidden ** 0.5]).to(dtype) if scaled else None
    out = embedding(ids, w, s)
    if scaled:
        _close(out, w[ids].double() * s.double())
    else:
        assert torch.equal(out, w[ids])


@kernel_test
def test_qk_norm_rope_prepared_and_refused_paths():
    """Test that the second call (prepared native call) equals the first,
    that a strided qkv takes the checked path with the same result, and that
    the prepared call ran natively."""
    from helion_mlir_cpu_utils import vllm_rope as vr

    torch.manual_seed(1)
    qkv = torch.randn(9, 48 * 128, dtype=torch.bfloat16)
    cache = torch.randn(512, 128, dtype=torch.bfloat16)
    pos = torch.randint(0, 512, (9,))
    qw, kw = torch.randn(128).bfloat16(), torch.randn(128).bfloat16()
    q1, k1 = vr.qk_norm_rope(qkv, pos, cache, 32, 8, 128, qw, kw)
    q2, k2 = vr.qk_norm_rope(qkv, pos, cache, 32, 8, 128, qw, kw)
    assert torch.equal(q1, q2) and torch.equal(k1, k2)
    assert q1.data_ptr() != q2.data_ptr()
    wide = torch.zeros(9, 2 * 48 * 128, dtype=torch.bfloat16)
    wide[:, : 48 * 128] = qkv
    q3, k3 = vr.qk_norm_rope(wide[:, : 48 * 128], pos, cache, 32, 8, 128, qw, kw)
    assert torch.equal(q1, q3) and torch.equal(k1, k3)
    key = (qkv.dtype, tuple(qkv.shape), 32, 8, 128, tuple(cache.shape), pos.dtype, True, 1e-6)
    assert vr._PREPARED[key].call.native_calls >= 1


@kernel_test
def test_embedding_scale_forms_and_refusals():
    """Test a 0-d scale (vLLM's normalizer buffer) and a [1] scale, and refusals."""
    from helion_mlir_cpu_utils.vllm_embed import embedding

    w = torch.randn(300, 96, dtype=torch.bfloat16)
    ids = torch.randint(0, 300, (13,))
    for s in (torch.tensor(9.75).bfloat16(), torch.tensor([9.75]).bfloat16()):
        for _ in range(2):
            _close(embedding(ids, w, s), w[ids].double() * 9.75)
    with pytest.raises(ValueError):
        embedding(ids.view(1, -1), w)
    with pytest.raises(ValueError):
        embedding(ids, w, torch.ones(2, dtype=torch.bfloat16))
