"""Tests for the Helion kernels of vLLM's CPU ops (``helion_mlir_cpu_utils.vllm_ops``).

The cases are those of vLLM's own CPU kernel tests (``test_cpu_activation.py``,
``test_cpu_gdn_ops.py``, ``test_cpu_fused_sampling.py``) plus ragged sizes that
leave partial tiles. Outputs are checked against f64 with the vLLM tests'
tolerances. The kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import math
import os

import pytest
import torch

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1 to run",
)

GATED = ["silu_and_mul", "gelu_and_mul", "gelu_tanh_and_mul"]
UNARY = ["gelu_new", "gelu_fast", "gelu_quick"]
# vLLM's get_default_atol / get_default_rtol.
TOL = {torch.bfloat16: (1e-3, 1.6e-2), torch.float32: (1e-5, 1.3e-6)}


def _activation64(op, x):
    x = x.double()
    if op in GATED:
        g, u = x.chunk(2, dim=-1)
        if op == "silu_and_mul":
            return g / (1 + torch.exp(-g)) * u
        if op == "gelu_and_mul":
            return 0.5 * g * (1 + torch.special.erf(g / math.sqrt(2))) * u
        x = g
    if op == "gelu_quick":
        return x / (1 + torch.exp(-1.702 * x))
    if op == "gelu_fast":
        return 0.5 * x * (1 + torch.tanh(x * 0.7978845608 * (1 + 0.044715 * x * x)))
    inner = math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)
    out = 0.5 * x * (1 + torch.tanh(inner))
    return out * u if op in GATED else out


def _vllm_ops():
    from helion_mlir_cpu_utils import vllm_ops

    return vllm_ops


# vLLM's shapes (7 and 83 tokens, d 512 and 2048) and a d off the 512 tile.
@kernel_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens, d", [(7, 512), (7, 2048), (83, 512), (83, 2048), (5, 300)])
@pytest.mark.parametrize("op", GATED + UNARY)
def test_activation(op, tokens, d, dtype):
    """Test each activation within vLLM's tolerance of f64, into ``out``."""
    torch.manual_seed(0)
    x = torch.randn(tokens, 2 * d if op in GATED else d, dtype=dtype)
    out = torch.full((tokens, d), float("nan"), dtype=dtype)
    for _ in range(2):  # the first call compiles, the second takes the prepared call
        got = _vllm_ops().activation(op, out, x)
        assert got is out
        atol, rtol = TOL[dtype]
        torch.testing.assert_close(got.double(), _activation64(op, x), atol=atol, rtol=rtol)
        out.fill_(float("nan"))


def _gating64(A_log, a, b, dt_bias):
    x = a.double() + dt_bias.double()
    g = -torch.exp(A_log.double()) * torch.where(x > 20, x, torch.log1p(torch.exp(x)))
    return g.unsqueeze(0), torch.sigmoid(b.double()).unsqueeze(0)


@kernel_test
@pytest.mark.parametrize("tokens, heads", [(1, 4), (1, 8), (9, 4), (9, 8), (33, 13)])
def test_fused_gdn_gating(tokens, heads):
    """Test g (f32) and beta (bf16) at vLLM's test tolerances, with a in the
    linear branch of softplus too."""
    torch.manual_seed(12345)
    a = torch.rand(tokens, heads).bfloat16()
    a[0, 0] = 25.0  # softplus(x) = x above its threshold of 20
    b = torch.rand(tokens, heads).bfloat16()
    A_log = torch.rand(heads)
    dt_bias = torch.rand(heads).bfloat16()
    g, beta = _vllm_ops().fused_gdn_gating(A_log, a, b, dt_bias)
    g64, beta64 = _gating64(A_log, a, b, dt_bias)
    assert (g.dtype, beta.dtype) == (torch.float32, torch.bfloat16)
    assert g.shape == beta.shape == (1, tokens, heads)
    torch.testing.assert_close(g.double(), g64, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(beta.double(), beta64, atol=5e-3, rtol=5e-3)


# vLLM's shapes, and vocabularies that leave a partial chunk of the 4096 tile.
@kernel_test
@pytest.mark.parametrize(
    "rows, vocab",
    [(b, v) for v in (32000, 49152, 128256) for b in (1, 4, 16)] + [(3, 1000), (5, 4097)],
)
def test_greedy_argmax(rows, vocab):
    """Test the first index of each row's maximum, int64, as torch.argmax."""
    torch.manual_seed(0)
    logits = torch.randn(rows, vocab)
    logits[0, vocab // 3] = logits[0, vocab - 1] = 1e3  # a tie: the first wins
    if rows > 1:
        logits[1, vocab - 2] = math.nan  # a NaN wins, as in torch.argmax
    if rows > 2:
        logits[2] = -math.inf  # all -inf: the first
    got = _vllm_ops().greedy_argmax(logits)
    assert got.dtype == torch.int64
    assert torch.equal(got, logits.double().argmax(dim=-1))
