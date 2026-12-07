"""Tests for ``RuntimeRowsLinear``: the bf16 linear handle with the token count a
runtime size (one compile per row bucket, any row count in it)."""

import os
import threading

import pytest
import torch

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1 to run",
)


def _bf16(n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, k, generator=g) / k**0.5).to(torch.bfloat16)


def _ref(x, w, bias=None):
    out = x.double() @ w.double().T
    return out if bias is None else out + bias.double()


def _close(out, ref):
    err = (out.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-30)
    assert err < 1e-2, err


ROWS = (1, 2, 3, 7, 16, 17, 31, 32, 33, 64, 83, 257)


@kernel_test
@pytest.mark.parametrize("n,k", [(256, 128), (96, 64), (1001, 15), (40, 62)])
def test_any_rows(n, k):
    """Whole and ragged N, even and odd K, rows across and inside buckets."""
    from helion_mlir_cpu_utils.linear_rows import RuntimeRowsLinear

    w = _bf16(n, k, seed=n + k)
    h = RuntimeRowsLinear(w)
    for rows in ROWS:
        x = _bf16(rows, k, seed=rows)
        out = h(x)
        assert out.shape == (rows, n) and out.dtype == torch.bfloat16
        _close(out, _ref(x, w))


@kernel_test
def test_one_compile_serves_a_bucket():
    from helion_mlir_backend._compiler.mlir import driver
    from helion_mlir_cpu_utils.linear_rows import RuntimeRowsLinear

    h = RuntimeRowsLinear(_bf16(256, 128))
    h(_bf16(5, 128))  # the first bucket: compiles
    count = [0]
    original = driver.compile_kernel

    def counted(*a, **kw):
        count[0] += 1
        return original(*a, **kw)

    driver.compile_kernel = counted
    try:
        top = h.buckets[0][0]
        for rows in range(1, top + 1):
            _close(h(_bf16(rows, 128, seed=rows)), _ref(_bf16(rows, 128, seed=rows), h.weight))
    finally:
        driver.compile_kernel = original
    assert count[0] == 0
    assert h._made[0].plain.native_calls >= top


@kernel_test
def test_bias_in_place_copied_and_none():
    from helion_mlir_cpu_utils.linear_rows import RuntimeRowsLinear

    w = _bf16(256, 128, seed=3)
    h = RuntimeRowsLinear(w)
    b1, b2 = _bf16(1, 256, seed=4)[0], _bf16(1, 256, seed=5)[0]
    for rows in (3, 40):
        x = _bf16(rows, 128, seed=rows)
        _close(h(x, b1), _ref(x, w, b1))
        _close(h(x, b2), _ref(x, w, b2))  # another bias: the buffer
        _close(h(x), _ref(x, w))
        b1.mul_(2)  # current values are used
        _close(h(x, b1), _ref(x, w, b1))
    ragged = RuntimeRowsLinear(_bf16(100, 64, seed=6))
    b = _bf16(1, 100, seed=7)[0]
    x = _bf16(9, 64, seed=8)
    _close(ragged(x, b), _ref(x, ragged.weight, b))


@kernel_test
def test_refusals_and_fallbacks():
    from helion_mlir_cpu_utils.linear_rows import RuntimeRowsLinear

    w = _bf16(64, 32)
    h = RuntimeRowsLinear(w)
    with pytest.raises(ValueError):
        h(_bf16(3, 31))
    with pytest.raises(ValueError):
        h(_bf16(3, 32), torch.zeros(63, dtype=torch.bfloat16))
    x = _bf16(6, 64)[:, ::2]  # strided: the fallback
    _close(h(x), _ref(x, w))
    xf = torch.randn(4, 32)
    torch.testing.assert_close(h(xf), xf @ w.float().T, atol=1e-2, rtol=1e-2)
    assert h(_bf16(0, 32)).shape == (0, 64)


@kernel_test
def test_inference_mode_both_orders_and_threads():
    from helion_mlir_cpu_utils.linear_rows import RuntimeRowsLinear

    w = _bf16(128, 63, seed=9)  # odd K: the staging buffer is shared
    h = RuntimeRowsLinear(w)
    with torch.inference_mode():
        x = _bf16(5, 63)
        _close(h(x), _ref(x, w))
    x = _bf16(7, 63)
    _close(h(x), _ref(x, w))
    errors = []

    def work(seed):
        try:
            for rows in (1, 9, 20, 3):
                x = _bf16(rows, 63, seed=seed + rows)
                _close(h(x), _ref(x, w))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work, args=(s,)) for s in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


@kernel_test
def test_result_is_fresh():
    from helion_mlir_cpu_utils.linear_rows import RuntimeRowsLinear

    h = RuntimeRowsLinear(_bf16(64, 32))
    x = _bf16(4, 32)
    a, b = h(x), h(x)
    assert a.data_ptr() != b.data_ptr()


@kernel_test
def test_odd_k_with_a_copied_bias():
    """Odd K (staged) with a bias that is copied into the padded buffer (a
    ragged N, or a second bias): regression, the call took the bucket's lock
    twice and hung (vLLM's test shape 1023 x 491 with bias)."""
    from helion_mlir_cpu_utils.linear_rows import RuntimeRowsLinear

    for n, k in ((1023, 491), (64, 63)):
        w = _bf16(n, k, seed=n)
        h = RuntimeRowsLinear(w)
        b1, b2 = _bf16(1, n, seed=1)[0], _bf16(1, n, seed=2)[0]
        for rows in (1, 5, 40):
            x = _bf16(rows, k, seed=rows)
            _close(h(x, b1), _ref(x, w, b1))
            _close(h(x, b2), _ref(x, w, b2))


@kernel_test
@pytest.mark.parametrize(("n", "k", "second_bias"), [(1023, 491, False), (256, 128, True), (256, 128, False)])
def test_steady_call_does_not_wait_for_a_first_call(monkeypatch, n, k, second_bias):
    """A steady call on a prepared bucket (in-place bias, or a copied one: a
    ragged N or a second bias) completes while another thread's first call
    of a new bucket is held inside its compile (stood in for by an event):
    it must not take the handle-wide lock the first call holds. As
    PrepackedLinear's test of the same name."""
    from helion_mlir_cpu_utils import linear_rows
    from helion_mlir_cpu_utils.linear_rows import RuntimeRowsLinear

    w = _bf16(n, k, seed=30)
    h = RuntimeRowsLinear(w)
    x, x_new = _bf16(5, k, seed=31), _bf16(40, k, seed=32)
    first_bias, bias = _bf16(1, n, seed=33)[0], _bf16(1, n, seed=34)[0]
    if second_bias:
        _close(h(x, first_bias), _ref(x, w, first_bias))  # takes the in-place call
    _close(h(x, bias), _ref(x, w, bias))  # prepares this bias's path
    assert h._bucket(40) != h._bucket(5)

    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    real = linear_rows.prepacked_rows_call

    def held(*args, **kwargs):
        entered.set()
        release.wait(60)
        return real(*args, **kwargs)

    monkeypatch.setattr(linear_rows, "prepacked_rows_call", held)
    first = threading.Thread(target=lambda: h(x_new, bias))
    first.start()
    try:
        assert entered.wait(60)

        def steady():
            h(x, bias)
            done.set()

        threading.Thread(target=steady, daemon=True).start()
        assert done.wait(60), "the steady call waited for the first call"
    finally:
        release.set()
        first.join()
    _close(h(x_new, bias), _ref(x_new, w, bias))


@kernel_test
def test_in_place_bias_after_a_storage_swap():
    """The in-place bias with new storage (``bias.data = t``): the new values
    are used (the prepared call still points at the old storage). As
    PrepackedLinear's test of the same name."""
    from helion_mlir_cpu_utils.linear_rows import RuntimeRowsLinear

    w = _bf16(256, 128, seed=35)
    h = RuntimeRowsLinear(w)
    x, bias = _bf16(3, 128, seed=36), _bf16(1, 256, seed=37)[0]
    _close(h(x, bias), _ref(x, w, bias))
    with torch.no_grad():
        bias.data = _bf16(1, 256, seed=38)[0]
    _close(h(x, bias), _ref(x, w, bias))
