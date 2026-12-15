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
    torch.testing.assert_close(
        out.double(), ref, atol=atol, rtol=rtol, check_dtype=False
    )


def _rms64(x, w, eps, plus_one=False):
    w = w.double() + (1.0 if plus_one else 0.0)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _vn():
    from helion_mlir_cpu_utils import vllm_norm

    return vllm_norm


@kernel_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "rows, hidden", [(1, 2048), (7, 896), (23, 2304), (130, 1024), (5, 300)]
)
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
def test_inference_mode_both_orders(first_inference):
    """Test each wrapper prepared inside or outside torch.inference_mode, then
    called in the other mode, with inputs made in the calling mode (a shape
    of its own per order, so each order prepares afresh)."""
    from helion_mlir_cpu_utils.vllm_embed import embedding
    from helion_mlir_cpu_utils.vllm_rope import qk_norm_rope

    vn = _vn()
    rows = 6 if first_inference else 10
    for inference in (first_inference, not first_inference, first_inference):
        with torch.inference_mode(inference):
            x = torch.randn(rows, 192, dtype=torch.bfloat16)
            w = torch.randn(192, dtype=torch.bfloat16)
            _close(vn.rms_norm(x, w, 1e-6), _rms64(x.double(), w, 1e-6))
            qkv = torch.randn(rows, 6 * 64, dtype=torch.bfloat16)
            cache = torch.randn(32, 64, dtype=torch.bfloat16)
            pos = torch.randint(0, 32, (rows,))
            q, k = qk_norm_rope(qkv, pos, cache, 4, 1, 64)
            rq, rk = _rope64(qkv, pos, cache, 4, 1, 64, None, None, 1e-6)
            _close(q, rq)
            _close(k, rk)
            table = torch.randn(50, 96, dtype=torch.bfloat16)
            ids = torch.randint(0, 50, (rows,))
            assert torch.equal(embedding(ids, table), table[ids])


@kernel_test
def test_norm_two_threads_fresh_outputs():
    """Test two threads on one prepared call (96 rows: a parallel region per call), and
    fresh outputs per call."""
    vn = _vn()
    w = torch.randn(320, dtype=torch.bfloat16)
    vn.fused_add_rms_norm(
        torch.randn(96, 320, dtype=torch.bfloat16),
        torch.randn(96, 320, dtype=torch.bfloat16),
        w,
        1e-6,
    )
    errors = []

    def work(seed):
        g = torch.Generator().manual_seed(seed)
        try:
            for _ in range(20):
                x = torch.randn(96, 320, generator=g).bfloat16()
                r = torch.randn(96, 320, generator=g).bfloat16()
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
    key = ("rms", x.dtype, 128, w.dtype, 1e-6, False)
    e = vn._CALLS.get(key)
    assert e is not None and e.call is not None
    vn.rms_norm(x, w, 1e-6)
    assert e.call.native_calls >= 1


def _rope64(qkv, pos, cache, hq, hkv, d, qw, kw, eps):
    t, half = qkv.shape[0], d // 2
    x = qkv.double().view(t, -1, d)
    c = cache.double()[pos.long()]
    cos, sin = c[:, None, :half], c[:, None, half:]
    outs = []
    for xs, w in ((x[:, :hq], qw), (x[:, hq : hq + hkv], kw)):
        if w is not None:
            xs = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps) * w.double()
        x1, x2 = xs[..., :half], xs[..., half:]
        outs.append(
            torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1).reshape(t, -1)
        )
    return outs


@kernel_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "tokens, hq, hkv, d, norm",
    [
        (1, 32, 8, 128, True),
        (7, 16, 8, 128, True),
        (23, 32, 8, 64, False),
        (130, 14, 2, 64, False),
        (65, 32, 8, 128, True),
        (5, 40, 8, 128, True),
        (3, 14, 2, 64, True),
    ],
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
@pytest.mark.parametrize("norm", [False, True])
def test_q_and_k_rotate_in_parallel(norm):
    """(Both loops, whatever adds up the norm's squares.)"""
    import helion.language as hl
    from vllm_cpu_checks import assert_parallel

    from helion_mlir_cpu_utils import vllm_rope as vr

    bf16 = {"dtype": torch.bfloat16}
    args = (
        torch.zeros(2, 48, 2, 64, **bf16),
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(4096, 2, 64, **bf16),
        torch.zeros(2, 64, **bf16),
        torch.zeros(2, 64, **bf16),
        torch.zeros(2, 32, 2, 64, **bf16),
        torch.zeros(2, 8, 2, 64, **bf16),
    )
    pieces = vr.norm_pieces(128) if norm else 0
    bound = (hl.constexpr(c) for c in (32, 1e-6, norm, pieces))
    kernel = vr._rope_qk_kernel(vr._tiles(32, 128) + vr._tiles(8, 128))
    assert_parallel(kernel, (*args, *bound), 2)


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
@pytest.mark.parametrize(
    "tokens, vocab, hidden", [(1, 1000, 2048), (7, 5000, 2304), (130, 300, 96)]
)
@pytest.mark.parametrize("scaled", [False, True])
def test_embedding(tokens, vocab, hidden, dtype, scaled):
    """Test the gather exactly (scaled: within tolerance), ids at both ends."""
    from helion_mlir_cpu_utils.vllm_embed import embedding

    torch.manual_seed(0)
    w = torch.randn(vocab, hidden, dtype=dtype)
    ids = torch.randint(0, vocab, (tokens,))
    ids[0] = vocab - 1
    ids[-1] = 0
    s = torch.tensor([hidden**0.5]).to(dtype) if scaled else None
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
    key = (
        qkv.dtype,
        qkv.shape[1],
        32,
        8,
        128,
        tuple(cache.shape),
        cache.dtype,
        pos.dtype,
        True,
        1e-6,
    )
    assert vr._CALLS.get(key).call.native_calls >= 1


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


@kernel_test
def test_out_of_range_indices_raise():
    """Test that ids and positions out of range raise, on the first call and
    after a prepared call exists (vLLM's paths raise too)."""
    from helion_mlir_cpu_utils.vllm_embed import embedding
    from helion_mlir_cpu_utils.vllm_rope import qk_norm_rope

    w = torch.randn(40, 32, dtype=torch.bfloat16)
    for _ in range(2):
        embedding(torch.tensor([0, 39, 5]), w)
    for bad in ([0, 40, 5], [-1, 3, 5]):
        with pytest.raises(IndexError):
            embedding(torch.tensor(bad), w)
    qkv = torch.randn(3, 6 * 64, dtype=torch.bfloat16)
    cache = torch.randn(16, 64, dtype=torch.bfloat16)
    for _ in range(2):
        qk_norm_rope(qkv, torch.tensor([0, 15, 3]), cache, 4, 1, 64)
    for bad in ([0, 16, 3], [-2, 1, 3]):
        with pytest.raises(IndexError):
            qk_norm_rope(qkv, torch.tensor(bad), cache, 4, 1, 64)


@kernel_test
def test_rope_positions_written_untracked_read_inside_the_cache():
    """Test that positions written out of range where torch's version counter does not
    see it (a numpy view) after a checked call with the same tensor read row 0, nothing
    outside the cache (the host check is skipped for an unchanged version); a torch write
    still raises. Sizes keep the cache small so an unguarded read would leave it."""
    from helion_mlir_cpu_utils.vllm_rope import qk_norm_rope

    qkv = torch.randn(3, 6 * 64, dtype=torch.bfloat16)
    cache = torch.randn(16, 64, dtype=torch.bfloat16)
    pos = torch.tensor([0, 15, 3])
    for _ in range(2):
        qk_norm_rope(qkv, pos, cache, 4, 1, 64)
    version = pos._version
    view = pos.numpy()
    for bad in (1 << 40, -(1 << 40), 16, -1):
        view[1] = bad
        assert pos._version == version  # the write is invisible to torch
        q, k = qk_norm_rope(qkv, pos, cache, 4, 1, 64)
        rq, rk = _rope64(
            qkv, torch.tensor([0, 0, 3]), cache, 4, 1, 64, None, None, 1e-6
        )
        _close(q, rq)
        _close(k, rk)
    pos[1] = 16  # a torch write bumps the version: checked again
    with pytest.raises(IndexError):
        qk_norm_rope(qkv, pos, cache, 4, 1, 64)


@kernel_test
def test_one_token_odd_strides_keep_native_path():
    """Test that a first call at T = 1 with a size-1 dim of another stride
    (torch calls it contiguous) doesn't fix the slow path: later dense calls
    run natively."""
    from helion_mlir_cpu_utils import vllm_embed as ve
    from helion_mlir_cpu_utils import vllm_rope as vr

    vn = _vn()
    w = torch.randn(256, dtype=torch.bfloat16)
    wide = torch.randn(1, 512, dtype=torch.bfloat16)
    odd = wide[:, :256]
    assert odd.is_contiguous() and odd.stride() != (256, 1)
    _close(vn.rms_norm(odd, w, 1e-6), _rms64(odd.double(), w, 1e-6))
    _close(
        vn.fused_add_rms_norm(odd, odd, w, 1e-6)[0], _rms64(2 * odd.double(), w, 1e-6)
    )
    x = torch.empty(odd.shape, dtype=odd.dtype).copy_(odd)  # dense strides
    assert x.stride() == (256, 1)
    for _ in range(2):
        _close(vn.rms_norm(x, w, 1e-6), _rms64(x.double(), w, 1e-6))
        vn.fused_add_rms_norm(x, x.clone(), w, 1e-6)
    assert (
        vn._CALLS.get(("rms", x.dtype, 256, w.dtype, 1e-6, False)).call.native_calls
        >= 1
    )
    assert (
        vn._CALLS.get(("add", x.dtype, 256, w.dtype, 1e-6, False)).call.native_calls
        >= 1
    )
    qkv_wide = torch.randn(1, 2 * 6 * 64, dtype=torch.bfloat16)
    qkv_odd = qkv_wide[:, : 6 * 64]
    cache = torch.randn(16, 64, dtype=torch.bfloat16)
    pos_odd = torch.tensor([[3, 7]])[:, 0]
    assert pos_odd.is_contiguous() and pos_odd.stride() != (1,)
    vr.qk_norm_rope(qkv_odd, pos_odd, cache, 4, 1, 64)
    qkv = torch.empty(qkv_odd.shape, dtype=qkv_odd.dtype).copy_(qkv_odd)
    pos = torch.empty(pos_odd.shape, dtype=pos_odd.dtype).copy_(pos_odd)
    for _ in range(2):
        q, k = vr.qk_norm_rope(qkv, pos, cache, 4, 1, 64)
    rq, rk = _rope64(qkv, pos, cache, 4, 1, 64, None, None, 1e-6)
    _close(q, rq)
    key = (qkv.dtype, 384, 4, 1, 64, (16, 64), cache.dtype, pos.dtype, False, 1e-6)
    assert vr._CALLS.get(key).call.native_calls >= 1
    table = torch.randn(30, 64, dtype=torch.bfloat16)
    ve.embedding(torch.tensor([[4, 5]])[:, 0], table)
    ids = torch.tensor([4])
    for _ in range(2):
        assert torch.equal(ve.embedding(ids, table), table[ids])
    key = (ids.dtype, table.dtype, (30, 64), None)
    assert ve._CALLS.get(key).call.native_calls >= 1


@kernel_test
def test_refusals_after_preparation():
    """Test that mismatched arguments still raise once a prepared call of the
    form exists (the native call refuses them, the checked path raises)."""
    from helion_mlir_cpu_utils.vllm_embed import embedding
    from helion_mlir_cpu_utils.vllm_rope import qk_norm_rope

    vn = _vn()
    x = torch.randn(9, 128, dtype=torch.bfloat16)
    w = torch.randn(128, dtype=torch.bfloat16)
    for _ in range(2):
        vn.rms_norm(x, w, 1e-6)
        vn.fused_add_rms_norm(x, x.clone(), w, 1e-6)
    with pytest.raises(ValueError):
        vn.rms_norm(x, w[:64], 1e-6)
    with pytest.raises(ValueError):
        vn.fused_add_rms_norm(x, x.float(), w, 1e-6)
    with pytest.raises(ValueError):
        vn.fused_add_rms_norm(x, x[:4].clone(), w, 1e-6)
    qkv = torch.randn(5, 6 * 64, dtype=torch.bfloat16)
    cache = torch.randn(16, 64, dtype=torch.bfloat16)
    pos = torch.randint(0, 16, (5,))
    qw = torch.randn(64, dtype=torch.bfloat16)
    for _ in range(2):
        qk_norm_rope(qkv, pos, cache, 4, 1, 64, qw, qw.clone())
        qk_norm_rope(qkv, pos, cache, 4, 1, 64)
    with pytest.raises(
        ValueError
    ):  # k weight alone, after a prepared call without norm
        qk_norm_rope(qkv, pos, cache, 4, 1, 64, None, qw)
    with pytest.raises(ValueError):
        qk_norm_rope(qkv, pos, cache, 4, 1, 64, qw, qw[:32].clone())
    with pytest.raises(TypeError):
        qk_norm_rope(qkv, pos.double(), cache, 4, 1, 64, qw, qw.clone())
    table = torch.randn(30, 64, dtype=torch.bfloat16)
    ids = torch.tensor([1, 2, 3])
    for _ in range(2):
        embedding(ids, table)
    with pytest.raises(ValueError):
        embedding(ids.float(), table)


@kernel_test
def test_same_tensor_twice_after_preparation():
    """Test x and residual as one tensor once the form is prepared."""
    vn = _vn()
    x = torch.randn(70, 512, dtype=torch.bfloat16)
    w = torch.randn(512, dtype=torch.bfloat16)
    for _ in range(2):
        vn.fused_add_rms_norm(x.clone(), x.clone(), w, 1e-6)
    o, t = vn.fused_add_rms_norm(x, x, w, 1e-6)
    _close(t, 2 * x.double())
    _close(o, _rms64(2 * x.double(), w, 1e-6))


@kernel_test
def test_fused_add_permuted_rank3():
    """Test fused add RMSNorm on a permuted dense [T, H, d] input after its
    form is prepared: dense outputs of x's shape, against f64."""
    vn = _vn()
    w = torch.randn(64, dtype=torch.bfloat16)
    x = torch.randn(5, 3, 64, dtype=torch.bfloat16)
    vn.fused_add_rms_norm(x, x.clone(), w, 1e-6)  # prepares the form
    x = torch.randn(3, 5, 64, dtype=torch.bfloat16).transpose(0, 1)
    r = torch.randn(5, 3, 64, dtype=torch.bfloat16)
    assert not x.is_contiguous()
    out, total = vn.fused_add_rms_norm(x, r, w, 1e-6)
    s = x.double() + r.double()
    assert out.shape == total.shape == x.shape
    _close(total, s)
    _close(out, _rms64(total.double(), w, 1e-6))


@kernel_test
def test_rank3_and_empty_hidden():
    """Test the per-head form [T, H, d] (prepared like 2-D) and hidden 0."""
    vn = _vn()
    x = torch.randn(7, 16, 128, dtype=torch.bfloat16)
    w = torch.randn(128, dtype=torch.bfloat16)
    for _ in range(2):
        _close(vn.rms_norm(x, w, 1e-6), _rms64(x.double(), w, 1e-6))
    assert (
        vn._CALLS.get(("rms", x.dtype, 128, w.dtype, 1e-6, False)).call.native_calls
        >= 1
    )
    assert vn.rms_norm(
        torch.empty(3, 0, dtype=torch.bfloat16),
        torch.empty(0, dtype=torch.bfloat16),
        1e-6,
    ).shape == (3, 0)


@kernel_test
def test_two_threads_rope_and_embedding():
    """Test two threads on one prepared RoPE call and one embedding call, at
    shapes with parallel regions."""
    from helion_mlir_cpu_utils.vllm_embed import embedding
    from helion_mlir_cpu_utils.vllm_rope import qk_norm_rope

    cache = torch.randn(256, 128, dtype=torch.bfloat16)
    table = torch.randn(1000, 1024, dtype=torch.bfloat16)
    qkv0 = torch.randn(96, 48 * 128, dtype=torch.bfloat16)
    qk_norm_rope(qkv0, torch.randint(0, 256, (96,)), cache, 32, 8, 128)
    embedding(torch.randint(0, 1000, (96,)), table)
    errors = []

    def work(seed):
        g = torch.Generator().manual_seed(seed)
        try:
            for _ in range(10):
                qkv = torch.randn(96, 48 * 128, generator=g).bfloat16()
                pos = torch.randint(0, 256, (96,), generator=g)
                q, k = qk_norm_rope(qkv, pos, cache, 32, 8, 128)
                rq, rk = _rope64(qkv, pos, cache, 32, 8, 128, None, None, 1e-6)
                _close(q, rq)
                _close(k, rk)
                ids = torch.randint(0, 1000, (96,), generator=g)
                assert torch.equal(embedding(ids, table), table[ids])
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=work, args=(s,)) for s in (1, 2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors, errors


@kernel_test
def test_int32_indices():
    """Test int32 positions and ids against f64 / exact."""
    from helion_mlir_cpu_utils.vllm_embed import embedding
    from helion_mlir_cpu_utils.vllm_rope import qk_norm_rope

    qkv = torch.randn(9, 48 * 64, dtype=torch.bfloat16)
    cache = torch.randn(100, 64, dtype=torch.bfloat16)
    pos = torch.randint(0, 100, (9,), dtype=torch.int32)
    q, k = qk_norm_rope(qkv, pos, cache, 32, 8, 64)
    rq, rk = _rope64(qkv, pos, cache, 32, 8, 64, None, None, 1e-6)
    _close(q, rq)
    _close(k, rk)
    table = torch.randn(70, 64, dtype=torch.bfloat16)
    ids = torch.randint(0, 70, (9,), dtype=torch.int32)
    assert torch.equal(embedding(ids, table), table[ids.long()])


def test_tiles_do_not_depend_on_the_token_count(monkeypatch):
    """The tiles of the runtime-size kernels (RMSNorm, fused add, RoPE, the
    embedding) are a function of the fixed sizes alone, so one compile
    serves every token count: chunks of rows of about 16384 elements, a
    power of 2, whatever OMP_NUM_THREADS is."""
    from helion_mlir_cpu_utils import vllm_embed as ve
    from helion_mlir_cpu_utils import vllm_rope as vr

    vn = _vn()
    for threads in (8, 64):
        monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
        assert vn._chunk_rows(4096) == (4, 1)
        assert vn._chunk_rows(896) == (16, 1)
        assert vn._chunk_rows(20000) == (1, 1)
        assert vr._tiles(32, 128) == (4, 1, 32)
        assert vr._tiles(8, 64) == (32, 1, 8)
        assert ve._tiles(2048) == (8, 1, 2048)


@kernel_test
def test_norm_without_weight_takes_the_prepared_path():
    """A missing weight (ones) is planned like a given one: the second call
    of the form runs natively."""
    vn = _vn()
    x = torch.randn(5, 256, dtype=torch.bfloat16)
    for _ in range(2):
        _close(vn.rms_norm(x, None, 1e-6), _rms64(x.double(), torch.ones(256), 1e-6))
    entry = vn._CALLS.get(("rms", x.dtype, 256, None, 1e-6, False))
    assert entry is not None and entry.call.native_calls >= 1


def _compiles(kernel) -> int:
    """Compiles of a Helion kernel so far (one per bound kernel and config)."""
    return sum(len(bk._compile_cache) for bk in kernel._bound_kernels.values())


@kernel_test
def test_one_compile_across_token_counts():
    """Test that RMSNorm (plain and Gemma) and the embedding compile once per
    form for any token count (prime included), and that every later call of
    the form runs natively."""
    from helion_mlir_cpu_utils import vllm_embed as ve

    vn = _vn()
    hidden, counts = 352, (1, 3, 23, 130, 1)  # a hidden size of its own
    norm = vn._rms_norm_rows_kernel(vn._chunk_rows(hidden))
    embed = ve._embed_kernel(ve._tiles(hidden))
    table = torch.randn(77, hidden, dtype=torch.bfloat16)
    w = torch.randn(hidden, dtype=torch.bfloat16)
    norm0, embed0 = _compiles(norm), _compiles(embed)
    for t in counts:
        x = torch.randn(t, hidden, dtype=torch.bfloat16)
        _close(vn.rms_norm(x, w, 1e-6), _rms64(x.double(), w, 1e-6))
        _close(vn.gemma_rms_norm(x, w, 1e-6), _rms64(x.double(), w, 1e-6, True))
        ids = torch.randint(0, 77, (t,))
        assert torch.equal(ve.embedding(ids, table), table[ids])
    # Two forms of the norm kernel (plain, Gemma), one of the embedding.
    assert _compiles(norm) - norm0 == 2
    assert _compiles(embed) - embed0 == 1
    calls = len(counts) - 1  # the first call of a form prepares it
    for key in (
        ("rms", torch.bfloat16, hidden, torch.bfloat16, 1e-6, False),
        ("rms", torch.bfloat16, hidden, torch.bfloat16, 1e-6, True),
    ):
        assert vn._CALLS.get(key).call.native_calls >= calls
    key = (torch.int64, torch.bfloat16, (77, hidden), None)
    assert ve._CALLS.get(key).call.native_calls >= calls


@kernel_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_runtime_tokens_partial_chunk(dtype):
    """Test a token count that leaves a partial chunk (hidden 2048: chunks of
    8 rows; 23 = 2 x 8 + 7), after the form was prepared at another count, on
    the native path: RMSNorm, Gemma RMSNorm and the scaled embedding."""
    from helion_mlir_cpu_utils import vllm_embed as ve

    vn = _vn()
    hidden = 2048
    assert vn._chunk_rows(hidden)[0] == 8 and ve._tiles(hidden)[0] == 8
    w = torch.randn(hidden, dtype=dtype)
    table = torch.randn(300, hidden, dtype=dtype)
    scale = torch.tensor(1.5, dtype=dtype)
    for t in (5, 23):
        x = torch.randn(t, hidden, dtype=dtype)
        _close(vn.rms_norm(x, w, 1e-6), _rms64(x.double(), w, 1e-6))
        _close(vn.gemma_rms_norm(x, w, 1e-6), _rms64(x.double(), w, 1e-6, True))
        ids = torch.randint(0, 300, (t,))
        _close(ve.embedding(ids, table, scale), table[ids].double() * 1.5)
    native = vn._CALLS.get(("rms", dtype, hidden, dtype, 1e-6, False)).call
    assert native.native_calls >= 1
    key = (torch.int64, dtype, (300, hidden), ())
    assert ve._CALLS.get(key).call.native_calls >= 1


@kernel_test
def test_one_compile_across_token_counts_add_and_rope():
    """Test that fused add RMSNorm (plain, Gemma) and the q/k norm + RoPE
    kernel (with and without the norm) compile once per form for any token
    count, the row counts of their tensors tied, and run natively later."""
    from helion_mlir_cpu_utils import vllm_rope as vr

    vn = _vn()
    hidden, counts = 352, (1, 3, 23, 130, 1)
    add = vn._add_rms_norm_rows_kernel(vn._ADD_TILES)
    hq, hkv, d = 6, 2, 32
    rope = vr._rope_qk_kernel(vr._tiles(hq, d) + vr._tiles(hkv, d))
    w = torch.randn(hidden, dtype=torch.bfloat16)
    cache = torch.randn(64, d, dtype=torch.bfloat16)
    qw, kw = torch.randn(d).bfloat16(), torch.randn(d).bfloat16()
    add0, rope0 = _compiles(add), _compiles(rope)
    for t in counts:
        x = torch.randn(t, hidden, dtype=torch.bfloat16)
        r = torch.randn(t, hidden, dtype=torch.bfloat16)
        s = x.double() + r.double()
        for plus in (False, True):
            f = vn.gemma_fused_add_rms_norm if plus else vn.fused_add_rms_norm
            out, total = f(x, r, w, 1e-6)
            _close(out, _rms64(s, w, 1e-6, plus))
            _close(total, s)
        qkv = torch.randn(t, (hq + 2 * hkv) * d, dtype=torch.bfloat16)
        pos = torch.randint(0, 64, (t,))
        for weights in ((None, None), (qw, kw)):
            q, k = vr.qk_norm_rope(qkv, pos, cache, hq, hkv, d, *weights)
            rq, rk = _rope64(qkv, pos, cache, hq, hkv, d, *weights, 1e-6)
            _close(q, rq)
            _close(k, rk)
    assert _compiles(add) - add0 == 2
    assert _compiles(rope) - rope0 == 2
    calls = len(counts) - 1
    for plus in (False, True):
        key = ("add", torch.bfloat16, hidden, torch.bfloat16, 1e-6, plus)
        assert vn._CALLS.get(key).call.native_calls >= calls
    width = (hq + 2 * hkv) * d
    for norm in (False, True):
        key = (
            torch.bfloat16,
            width,
            hq,
            hkv,
            d,
            (64, d),
            torch.bfloat16,
            torch.int64,
            norm,
            1e-6,
        )
        assert vr._CALLS.get(key).call.native_calls >= calls


@kernel_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_runtime_tokens_partial_chunk_add_and_rope(dtype):
    """Test token counts that leave partial chunks after the form was
    prepared at another count, on the native path: fused add RMSNorm
    (hidden 2048: chunks of 8 rows; 23 = 2 x 8 + 7) and RoPE (32 x 128 q:
    chunks of 4 tokens; 8 x 128 k: chunks of 16)."""
    from helion_mlir_cpu_utils import vllm_rope as vr

    vn = _vn()
    hidden = 2048
    w = torch.randn(hidden, dtype=dtype)
    cache = torch.randn(300, 128, dtype=dtype)
    for t in (5, 23):
        x = torch.randn(t, hidden, dtype=dtype)
        r = torch.randn(t, hidden, dtype=dtype)
        out, total = vn.fused_add_rms_norm(x, r, w, 1e-6)
        _close(out, _rms64(x.double() + r.double(), w, 1e-6))
        _close(total, x.double() + r.double())
        qkv = torch.randn(t, 48 * 128, dtype=dtype)
        pos = torch.randint(0, 300, (t,))
        q, k = vr.qk_norm_rope(qkv, pos, cache, 32, 8, 128)
        rq, rk = _rope64(qkv, pos, cache, 32, 8, 128, None, None, 1e-6)
        _close(q, rq)
        _close(k, rk)
    key = ("add", dtype, hidden, dtype, 1e-6, False)
    assert vn._CALLS.get(key).call.native_calls >= 1
    key = (dtype, 48 * 128, 32, 8, 128, (300, 128), dtype, torch.int64, False, 1e-6)
    assert vr._CALLS.get(key).call.native_calls >= 1
