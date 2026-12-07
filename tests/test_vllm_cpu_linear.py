"""Tests for the bf16 linear op of the vllm_cpu suite: ``PrepackedLinear``, the
form of vLLM's ``create_onednn_mm`` handle and ``onednn_mm`` op.

Every bf16 case of vLLM's ``tests/kernels/test_onednn.py`` is checked against
f64 with that test's tolerance (``assert_close``'s bf16 defaults), and so are
the paths around it: rows short of a register tile, an odd K, a ragged N, a
bias changed between calls. The kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import functools
import os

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
    """Test a bias changed in place between calls is used (it is copied into
    a padded buffer per call where N is ragged)."""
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
