"""Tests for the Helion models of the motif and fused problems of the vllm_cpu suite.

The outputs are checked against the f64 formulations of ``test_vllm_cpu_suite``. The
kernels compile, so these tests run only with ``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import os

import pytest
from test_vllm_cpu_suite import MODEL_PROBLEMS
from test_vllm_cpu_suite import SECOND_FORMULATIONS
from test_vllm_cpu_suite import SUITE
import torch

from ai_bench.harness import core as ai_hc
from ai_bench.harness import runner as ai_hr

CPU = torch.device("cpu")
# Decode steps have a few rows, rarely a multiple of a tile.
ROWS = (1, 12, 13, 33)

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1 to run",
)


def _models(problem, dtype, rows=None):
    """Model, reference and inputs of the ci variants, or of the first with ``rows``."""
    torch_runner, helion_runner = (
        ai_hr.KernelBenchRunner(suite=SUITE, device=CPU, backend=backend)
        for backend in (ai_hc.Backend.PYTORCH, ai_hc.Backend.HELION_MLIR)
    )
    spec = torch_runner.load_spec(torch_runner.specs / f"{problem}.yaml")
    variants = [dict(v, dtype=dtype) for v in ai_hc.expand_variants(spec["ci"])]
    if rows is not None:
        variants = [dict(variants[0], dims={**variants[0]["dims"], "ROWS": rows})]
    inits = torch_runner.get_spec_inits(spec)
    for variant in variants:
        models = []
        for runner in (helion_runner, torch_runner):
            torch.manual_seed(0)
            cls = runner.load_model(runner.kernels / f"{problem}.py")
            models.append(runner.init_model(cls, variant, inits))
        yield *models, ai_hc.get_inputs(variant, spec["inputs"])


def _run(fn, inputs):
    with torch.no_grad():
        out = fn(*inputs)
    return out if isinstance(out, tuple) else (out,)


def _check(problem, model, ref, inputs):
    """At most twice as far from f64 as the reference, or f32 rounding errors."""
    exact = _run(lambda *x: SECOND_FORMULATIONS[problem](ref, *x), inputs)
    for got, expected, value in zip(
        _run(model, inputs), _run(ref, inputs), exact, strict=True
    ):
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        limit = 2 * (expected.double() - value).abs().max() + 2e-6 * value.abs().max()
        assert (got.double() - value).abs().max() <= limit


@pytest.mark.parametrize("problem", MODEL_PROBLEMS)
def test_weights_are_the_references(problem):
    """Test the same seed gives the reference's parameters."""
    for model, ref, _ in _models(problem, "float32"):
        ours, theirs = model.state_dict(), ref.state_dict()
        assert list(ours) == list(theirs)
        assert all(torch.equal(ours[name], theirs[name]) for name in ours)


@kernel_test
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("problem", MODEL_PROBLEMS)
def test_ci_variants(problem, dtype):
    """Test the ci variants, and a second call after the weights changed."""
    for model, ref, inputs in _models(problem, dtype):
        _check(problem, model, ref, inputs)
        with torch.no_grad():
            for p in (*model.parameters(), *ref.parameters()):
                p.mul_(0.5).add_(0.25)
        _check(problem, model, ref, inputs)


@kernel_test
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("problem", MODEL_PROBLEMS)
def test_row_counts(problem, rows):
    """Test numbers of rows that don't fill the tiles, in bf16."""
    for model, ref, inputs in _models(problem, "bfloat16", rows):
        _check(problem, model, ref, inputs)
