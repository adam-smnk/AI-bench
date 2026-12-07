"""Tests for the bf16 linear op of the vllm_cpu suite: ``PrepackedLinear``, the
form of vLLM's ``create_onednn_mm`` handle and ``onednn_mm`` op.

Every bf16 case of vLLM's ``tests/kernels/test_onednn.py`` is checked against
f64 with that test's tolerance (``assert_close``'s bf16 defaults), and so are
the paths around it: rows short of a register tile, an odd K, a ragged N, a
bias changed between calls. The kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import functools
import importlib
import os
import threading

import pytest
import torch

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1 to run",
)

# test_onednn.py: NK_FACTORS and the union of its two M_FACTORS lists.
NK = [(256, 128), (4096, 4096), (16384, 4096), (64128, 4096), (1023, 491), (1001, 15)]
MS = [1, 16, 17, 31, 32, 64, 128]
ATOL, RTOL = 1e-5, 1.6e-2


@functools.cache
def _handle(n, k):
    """Weight, bias and handle of an N x K case, as test_onednn.py builds them
    (shared by its M and bias cases: the 64128 x 4096 weight is 525 MB)."""
    from helion_mlir_cpu_utils import PrepackedLinear

    torch.manual_seed(0)
    weight = torch.rand((n, k), dtype=torch.bfloat16) * 1.5
    bias = torch.rand((n,), dtype=torch.bfloat16) * 5
    return weight, bias, PrepackedLinear(weight)


def _check(handle, x, weight, bias):
    got = handle(x, bias)
    ref = x.double() @ weight.double().T
    if bias is not None:
        ref = ref + bias.double()
    assert got.dtype == x.dtype
    assert got.shape == ref.shape
    torch.testing.assert_close(got.double(), ref, atol=ATOL, rtol=RTOL)


@kernel_test
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("m", MS)
@pytest.mark.parametrize(("n", "k"), NK)
def test_onednn_cases(n, k, m, use_bias):
    """Test the bf16 cases of vLLM's test_onednn.py against f64, twice: the
    second call runs the prepared call, with new values in x."""
    weight, bias, handle = _handle(n, k)
    torch.manual_seed(m)
    for _ in range(2):
        x = torch.rand((m, k), dtype=torch.bfloat16) * 1.5
        _check(handle, x, weight, bias if use_bias else None)


@kernel_test
@pytest.mark.parametrize(("m", "n", "k"), [(17, 1023, 491), (1, 256, 128)])
def test_bias_changes_are_seen(m, n, k):
    """Test a bias changed in place between calls is used (read in place, or
    copied into a padded buffer per call where N is ragged), and another bias
    at the same row count."""
    torch.manual_seed(1)
    weight = torch.randn((n, k), dtype=torch.bfloat16)
    bias = torch.randn((n,), dtype=torch.bfloat16)
    x = torch.randn((m, k), dtype=torch.bfloat16)
    from helion_mlir_cpu_utils import PrepackedLinear

    handle = PrepackedLinear(weight)
    _check(handle, x, weight, bias)
    bias.mul_(-3).add_(1)
    _check(handle, x, weight, bias)
    _check(handle, x, weight, None)
    # Another bias at the same row count (the first one may be read in place).
    other = torch.randn((n,), dtype=torch.bfloat16)
    _check(handle, x, weight, other)
    _check(handle, x, weight, bias)


@kernel_test
def test_other_inputs_take_the_general_path():
    """Test a strided x, another row count and an f32 x after a prepared call."""
    from helion_mlir_cpu_utils import PrepackedLinear

    torch.manual_seed(2)
    weight = torch.randn((1001, 15), dtype=torch.bfloat16)
    handle = PrepackedLinear(weight)
    x = torch.randn((17, 15), dtype=torch.bfloat16)
    _check(handle, x, weight, None)
    wide = torch.randn((17, 30), dtype=torch.bfloat16)
    _check(handle, wide[:, ::2], weight, None)
    _check(handle, torch.randn((5, 15), dtype=torch.bfloat16), weight, None)
    got = handle(x.float())
    torch.testing.assert_close(got, x.float() @ weight.float().T, atol=1e-4, rtol=1e-4)


@kernel_test
@pytest.mark.parametrize("rows", [5, 16, 300])
def test_odd_k_layers(rows):
    """Test linear and linear_affine with an odd K, now packed as VNNI with a
    zero K column: staged (few rows) and on the general path (many rows)."""
    from helion_mlir_cpu_utils import linear
    from helion_mlir_cpu_utils import linear_affine

    torch.manual_seed(3)
    layer = torch.nn.Linear(15, 70).to(torch.bfloat16)
    scale = torch.randn(70, dtype=torch.bfloat16)
    shift = torch.randn(70, dtype=torch.bfloat16)
    x = torch.randn((rows, 15), dtype=torch.bfloat16)
    ref = x.double() @ layer.weight.double().T + layer.bias.double()
    with torch.no_grad():
        cache = None
        for _ in range(2):
            got, cache = linear(x, layer, cache=cache)
            torch.testing.assert_close(got.double(), ref, atol=ATOL, rtol=RTOL)
        cache = None
        for _ in range(2):
            got, cache = linear_affine(x, layer, scale, shift, cache=cache)
            want = (ref * scale.double() + shift.double()).to(torch.bfloat16)
            torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


def _bf16(*shape, seed):
    torch.manual_seed(seed)
    return torch.randn(shape, dtype=torch.bfloat16)


@kernel_test
def test_k_mismatch_is_refused():
    """Test an x whose K differs from the weight's is refused, also where
    both round up to the same packed K (500 against 491)."""
    from helion_mlir_cpu_utils import PrepackedLinear

    handle = PrepackedLinear(_bf16(1023, 491, seed=4))
    handle(_bf16(17, 491, seed=5))
    with pytest.raises(ValueError, match="491"):
        handle(_bf16(17, 500, seed=6))


@kernel_test
def test_bias_contract():
    """Test a broadcast [1] bias and a bias of another dtype are refused."""
    from helion_mlir_cpu_utils import PrepackedLinear

    handle = PrepackedLinear(_bf16(256, 128, seed=7))
    x = _bf16(17, 128, seed=8)
    with pytest.raises(ValueError, match="bias"):
        handle(x, torch.ones(1, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="bias"):
        handle(x, torch.ones(256, dtype=torch.float32))


@kernel_test
def test_weight_is_copied_at_construction():
    """Test every row count uses the weight as it was at construction: row
    counts prepared after an in-place change of the caller's weight (another
    panel width, the f32 fallback) too."""
    from helion_mlir_cpu_utils import PrepackedLinear

    weight = _bf16(4096, 256, seed=9)
    original = weight.clone()
    handle = PrepackedLinear(weight)
    _check(handle, _bf16(1, 256, seed=10), original, None)
    weight.mul_(-2)
    for rows in (1, 300, 1024):
        _check(handle, _bf16(rows, 256, seed=rows), original, None)
    x = _bf16(3, 256, seed=11).float()
    torch.testing.assert_close(handle(x), x @ original.float().T, atol=1e-3, rtol=1e-3)


@kernel_test
@pytest.mark.parametrize("first_inside", [True, False])
@pytest.mark.parametrize(
    ("m", "n", "k"), [(17, 1023, 491), (1, 256, 128), (32, 256, 128)]
)
def test_inference_mode_either_order(first_inside, m, n, k):
    """Test calls prepared in torch.inference_mode() work outside it, and the
    other way round: the handle's bias buffer and a staged call's activation
    buffer are written per call. Through linear() too."""
    from helion_mlir_cpu_utils import PrepackedLinear
    from helion_mlir_cpu_utils import linear

    weight, bias = _bf16(n, k, seed=12), _bf16(n, seed=13)
    layer = torch.nn.Linear(k, n).to(torch.bfloat16)
    handle, cache = PrepackedLinear(weight), None
    for inside in (first_inside, not first_inside, first_inside):
        x = _bf16(m, k, seed=14 + inside)
        mode = torch.inference_mode() if inside else torch.no_grad()
        with mode:
            _check(handle, x, weight, bias)
            got, cache = linear(x, layer, cache=cache)
            ref = x.double() @ layer.weight.double().T + layer.bias.double()
            torch.testing.assert_close(got.double(), ref, atol=ATOL, rtol=RTOL)


@kernel_test
@pytest.mark.parametrize(("m", "n", "k"), [(17, 1023, 491), (1, 4096, 4096)])
def test_two_threads_on_one_handle(m, n, k):
    """Test two threads calling one handle at once, each with its own x and
    bias at the same row count (one prepared call, one staging buffer and one
    bias buffer): each gets its own result, bit for bit."""
    from helion_mlir_cpu_utils import PrepackedLinear

    weight = _bf16(n, k, seed=15)
    handle = PrepackedLinear(weight)
    inputs = [(_bf16(m, k, seed=16 + i), _bf16(n, seed=18 + i)) for i in range(2)]
    want = [handle(x, b).clone() for x, b in inputs]
    errors = []

    def worker(i):
        x, b = inputs[i]
        for _ in range(300):
            if not torch.equal(handle(x, b), want[i]):
                errors.append(i)
                return

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


@kernel_test
@pytest.mark.parametrize(
    ("m", "n", "k"), [(17, 4096, 256), (1, 256, 128), (17, 1023, 491)]
)
def test_threads_with_two_biases(m, n, k):
    """Test three threads on one row count: one bias read in place (the first
    contiguous one, where N is whole panels), a second bias copied into the
    padded buffer, and no bias: each gets its own result, bit for bit."""
    from helion_mlir_cpu_utils import PrepackedLinear

    weight = _bf16(n, k, seed=20)
    handle = PrepackedLinear(weight)
    strided = _bf16(n, 2, seed=23)[:, 0]
    calls = [
        (_bf16(m, k, seed=21), _bf16(n, seed=22)),
        (_bf16(m, k, seed=24), strided),
        (_bf16(m, k, seed=25), None),
    ]
    for x, b in calls:
        _check(handle, x, weight, b)
    want = [handle(x, b).clone() for x, b in calls]
    errors = []

    def worker(i):
        x, b = calls[i]
        for _ in range(200):
            if not torch.equal(handle(x, b), want[i]):
                errors.append(i)
                return

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


@kernel_test
def test_strided_first_bias_keeps_in_place_path_open():
    """Test a strided first bias doesn't stop a later contiguous one from
    being read in place, and both give the right result."""
    from helion_mlir_cpu_utils import PrepackedLinear

    weight = _bf16(256, 128, seed=26)
    handle = PrepackedLinear(weight)
    x = _bf16(3, 128, seed=27)
    strided = _bf16(256, 2, seed=28)[:, 1]
    _check(handle, x, weight, strided)
    contiguous = _bf16(256, seed=29)
    _check(handle, x, weight, contiguous)
    entry = next(iter(handle._calls.values()))
    assert entry.direct_bias is contiguous
    contiguous.mul_(2)
    _check(handle, x, weight, contiguous)


@kernel_test
@pytest.mark.parametrize("bias", [False, True])
def test_zero_rows(bias):
    """An empty batch (0 rows) gives an empty [0, N] result, as vLLM's
    onednn_mm; the handle stays right for later row counts. Regression: a
    row tile of 0 rows divided by zero (ZeroDivisionError in
    matmul.prepacked_b_call)."""
    from helion_mlir_cpu_utils import PrepackedLinear

    weight = torch.randn(64, 32).to(torch.bfloat16)
    b = torch.randn(64).to(torch.bfloat16) if bias else None
    handle = PrepackedLinear(weight)
    out = handle(torch.empty(0, 32, dtype=torch.bfloat16), b)
    assert out.shape == (0, 64) and out.dtype == torch.bfloat16
    x = torch.randn(3, 32).to(torch.bfloat16)
    want = x.float() @ weight.float().T + (b.float() if bias else 0)
    torch.testing.assert_close(handle(x, b).float(), want, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("n", "k", "second_bias"), [(1023, 491, False), (256, 128, True)]
)
def test_steady_call_does_not_wait_for_a_first_call(monkeypatch, n, k, second_bias):
    """Test a steady call with a copied bias (a ragged N, or a second bias of a
    whole-panel N) on a prepared row count completes while another thread's
    first call on a new row count is held inside its preparation (the slow
    pack and compile, stood in for by an event): it must not take the
    handle-wide lock the first call holds."""
    from helion_mlir_cpu_utils import PrepackedLinear

    # The module: the package exports a function of the same name.
    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    weight = _bf16(n, k, seed=30)
    handle = PrepackedLinear(weight)
    x, x_new = _bf16(17, k, seed=31), _bf16(5, k, seed=32)
    first_bias, bias = _bf16(n, seed=33), _bf16(n, seed=34)
    if second_bias:
        _check(handle, x, weight, first_bias)  # takes the in-place call
    _check(handle, x, weight, bias)  # prepares the copy path

    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    real = linear_mod.prepacked_b_call

    def held(x_arg, *args, **kwargs):
        if int(x_arg.shape[0]) == 5:
            entered.set()
            release.wait(60)
        return real(x_arg, *args, **kwargs)

    monkeypatch.setattr(linear_mod, "prepacked_b_call", held)
    first = threading.Thread(target=lambda: handle(x_new, bias))
    first.start()
    try:
        assert entered.wait(60)

        def steady():
            handle(x, bias)
            done.set()

        threading.Thread(target=steady, daemon=True).start()
        assert done.wait(60), "the steady call waited for the first call"
    finally:
        release.set()
        first.join()
    _check(handle, x_new, weight, bias)


@kernel_test
def test_in_place_bias_after_a_storage_swap():
    """Test the in-place bias with new storage (``bias.data = t``): the new
    values are used (the prepared view still points at the old storage)."""
    from helion_mlir_cpu_utils import PrepackedLinear

    weight = _bf16(256, 128, seed=35)
    handle = PrepackedLinear(weight)
    x, bias = _bf16(3, 128, seed=36), _bf16(256, seed=37)
    _check(handle, x, weight, bias)
    with torch.no_grad():
        bias.data = _bf16(256, seed=38)
    _check(handle, x, weight, bias)
