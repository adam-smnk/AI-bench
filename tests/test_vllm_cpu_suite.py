"""Tests for the vllm_cpu problem suite and the suite parameter of the harness.

The suite's problems run through the same runner and CLIs as KernelBench's,
with their specs and PyTorch references in the repository. Models are only
built and run at the sizes of the 'ci' variants.
"""

import math
from unittest import mock

import pytest
import torch

from ai_bench import cli
from ai_bench import cli_compare
from ai_bench.harness import core as ai_hc
from ai_bench.harness import runner as ai_hr
from ai_bench.harness.runner import benchmark_compare
from ai_bench.harness.runner.benchmark_compare import check_correctness
from ai_bench.utils import finder

SUITE = "vllm_cpu"


def _problems() -> list[str]:
    """Names of the suite's problems as 'group/name'."""
    root = finder.specs() / SUITE
    return sorted(
        f"{group.name}/{spec.stem}"
        for group in root.iterdir()
        if group.is_dir()
        for spec in group.glob("*.yaml")
    )


PROBLEMS = _problems()
RUNNER_PROBLEMS = [p for p in PROBLEMS if p.startswith("runner/")]
# Their outputs hold -inf.
FILTERS = [
    "runner/04_min_p",
    "runner/12_logit_bias",
    "runner/18_grammar_bitmask",
    "runner/20_bad_words",
    "runner/22_top_k_top_p",
]
MODEL_PROBLEMS = [p for p in PROBLEMS if p not in RUNNER_PROBLEMS]
RUNNER = ai_hr.KernelRunner(spec_type=ai_hc.SpecKey.V_CI)


@pytest.fixture(autouse=True)
def _reset_finder():
    """Ensure finder global path config never leaks between tests."""
    finder.reset_configuration()
    yield
    finder.reset_configuration()


def _load(problem: str):
    """Load a problem's reference class and spec."""
    group, name = problem.split("/")
    model_cls = RUNNER.load_model(
        finder.references_dir() / SUITE / group / f"{name}.py"
    )
    spec = RUNNER.load_spec(finder.specs() / SUITE / group / f"{name}.yaml")
    return model_cls, spec


def _build(problem: str, category: str, index: int = 0, dtype=None):
    """Build the model and inputs of a variant."""
    model_cls, spec = _load(problem)
    variant = dict(ai_hc.expand_variants(spec[category])[index])
    if dtype:
        variant[ai_hc.VKey.TYPE] = dtype
    model = RUNNER.init_model(model_cls, variant, RUNNER.get_spec_inits(spec))
    torch.manual_seed(0)
    inputs = ai_hc.get_inputs(variant, spec[ai_hc.SpecKey.INS])
    return model, inputs, variant


class TestSuiteHarness:
    """The suite parameter of the runner and the CLIs."""

    def test_problems_listed(self):
        """Test the suite has the expected groups and problems."""
        assert PROBLEMS == [
            "fused/mlp_swiglu",
            "motif/01_linear",
            "motif/01_linear_bias",
            "motif/04_fused_add_rms_norm",
            "motif/04_rms_norm",
            "motif/06_gelu_and_mul",
            "motif/06_silu_and_mul",
            "motif/11_lm_head",
            "ops/01_gelu_and_mul",
            "ops/02_gelu_new",
            "ops/03_gelu_fast",
            "ops/04_gelu_quick",
            "ops/05_fused_gdn_gating",
            "ops/10_causal_conv1d_update",
            "ops/11_causal_conv1d_fwd",
            "ops/12_gdn_decode",
            "runner/01_greedy_sample",
            "runner/02_sampled_and_rejected",
            "runner/03_temperature",
            "runner/04_min_p",
            "runner/05_token_logprobs",
            "runner/06_token_ranks",
            "runner/07_logprob_token_ids",
            "runner/08_gather_block_table",
            "runner/09_combine_tokens",
            "runner/10_add_computed_tokens",
            "runner/11_post_update",
            "runner/12_logit_bias",
            "runner/13_gumbel_sample",
            "runner/14_positions_and_lengths",
            "runner/15_prefill_tokens",
            "runner/16_slot_mapping",
            "runner/17_prompt_token_ids",
            "runner/18_grammar_bitmask",
            "runner/19_penalties",
            "runner/20_bad_words",
            "runner/21_write_rows",
            "runner/22_top_k_top_p",
        ]

    def test_runner_directories(self, tmp_path):
        """Test the suite selects specs and references; KernelBench is default."""
        runner = ai_hr.KernelBenchRunner(suite=SUITE)
        assert runner.specs == finder.specs() / SUITE
        assert runner.kernels == finder.references_dir() / SUITE
        assert [p.name for p in runner.get_spec_dirs()] == [
            "fused",
            "motif",
            "ops",
            "runner",
        ]

        (tmp_path / "KernelBench").mkdir()
        finder.configure(kernels_dir=tmp_path)
        default = ai_hr.KernelBenchRunner()
        assert default.suite == "KernelBench"
        assert default.specs == finder.specs() / "KernelBench"
        assert default.kernels == tmp_path / "KernelBench"

    def test_backend_directory_follows_suite(self, tmp_path):
        """Test a backend's kernels are looked up under the suite's name."""
        (tmp_path / "cpu" / SUITE).mkdir(parents=True)
        finder.configure(helion_mlir_kernels_dir=tmp_path)
        runner = ai_hr.KernelBenchRunner(backend=ai_hc.Backend.HELION_MLIR, suite=SUITE)
        assert runner.kernels == tmp_path / "cpu" / SUITE
        with pytest.raises(ValueError, match="Missing kernels directory"):
            ai_hr.KernelBenchRunner(backend=ai_hc.Backend.HELION_MLIR)

    def test_runner_runs_every_problem(self):
        """Test the runner visits each spec of the suite with its reference."""
        runner = ai_hr.KernelBenchRunner(spec_type=ai_hc.SpecKey.V_CI, suite=SUITE)
        with mock.patch.object(
            ai_hr.KernelRunner, "run_kernel_spec", return_value=None
        ) as run:
            runner.run_kernels()
        visited = sorted(
            f"{c.args[1].parent.name}/{c.args[1].stem}" for c in run.call_args_list
        )
        assert visited == PROBLEMS
        for call in run.call_args_list:
            kernel, spec = call.args
            assert kernel.is_file()
            assert kernel.with_suffix("") == (
                finder.references_dir() / SUITE / spec.parent.name / spec.stem
            )

    def test_cli_runs_suite(self):
        """Test ai-bench runs the whole suite on the 'ci' variants."""
        assert cli.main(["--no-env", "--ci", "--suite", SUITE]) == 0

    def test_cli_suite_is_forwarded(self):
        """Test --suite reaches the runner, with KernelBench as the default."""
        with mock.patch("ai_bench.cli.runner.KernelBenchRunner") as runner_cls:
            runner_cls.return_value = mock.MagicMock()
            cli.main(["--no-env"])
            assert runner_cls.call_args.kwargs["suite"] == "KernelBench"
            cli.main(["--no-env", "--suite", SUITE])
            assert runner_cls.call_args.kwargs["suite"] == SUITE

    def test_compare_choices(self):
        """Test the compare CLI offers the suite's problems."""
        assert cli_compare.get_problem_choices(SUITE) == PROBLEMS
        parser = cli_compare.create_parser(["--suite", SUITE])
        assert parser.parse_args(
            ["--suite", SUITE, "--problem", "motif/01_linear"]
        ).problem == ("motif/01_linear")
        with pytest.raises(SystemExit):
            parser.parse_args(["--suite", SUITE, "--problem", "level1/19_ReLU"])

    def test_compare_forwards_suite(self):
        """Test ai-bench-compare passes the suite on, defaulting to KernelBench."""
        with (
            mock.patch.object(
                cli_compare, "benchmark_problem", return_value={}
            ) as bench,
            mock.patch.object(cli_compare, "print_comparison"),
        ):
            cli_compare.main(["--suite", SUITE, "--problem", "motif/01_linear"])
            assert bench.call_args.kwargs["suite"] == SUITE
            assert bench.call_args.kwargs["problem"] == "motif/01_linear"
        assert cli_compare.create_parser([]).get_default("suite") == "KernelBench"

    def test_compare_runs_problem(self):
        """Test a suite problem goes through benchmark_problem and passes."""
        with mock.patch.object(benchmark_compare.logger, "warning") as warn:
            results = benchmark_compare.benchmark_problem(
                problem="motif/04_fused_add_rms_norm",
                device=torch.device("cpu"),
                spec_type=ai_hc.SpecKey.V_CI,
                backends=[ai_hc.Backend.PYTORCH],
                suite=SUITE,
            )
        assert len(results["variants"]) == 3
        assert all(v.backends[str(ai_hc.Backend.PYTORCH)] for v in results["variants"])
        warn.assert_not_called()


class TestSpecsAndReferences:
    """Every spec has a reference that its dims can build and run."""

    def test_no_orphans(self):
        """Test specs and references are in one-to-one correspondence."""
        refs = sorted(
            f"{p.parent.name}/{p.stem}"
            for p in (finder.references_dir() / SUITE).glob("*/*.py")
        )
        assert refs == PROBLEMS

    @pytest.mark.parametrize("problem", PROBLEMS)
    def test_ci_runs(self, problem):
        """Test the model builds from the spec's inits and runs on ci inputs."""
        _, spec = _load(problem)
        for index in range(len(ai_hc.expand_variants(spec["ci"]))):
            model, inputs, variant = _build(problem, "ci", index)
            with torch.no_grad():
                out = model(*inputs)
            outs = out if isinstance(out, tuple) else (out,)
            assert not any(torch.isnan(o).any() for o in outs)
            if problem not in FILTERS:
                assert all(torch.isfinite(o).all() for o in outs)

    @pytest.mark.parametrize("problem", PROBLEMS)
    def test_bench_variants_consistent(self, problem):
        """Test the bench-cpu dims cover inputs and inits, without running them."""
        _, spec = _load(problem)
        variants = ai_hc.expand_variants(spec["bench-cpu"])
        assert 1 <= len(variants) <= 6
        for variant in variants:
            dims = variant[ai_hc.VKey.DIMS]
            for param in variant[ai_hc.VKey.PARAMS]:
                ai_hc.input_shape(spec["inputs"][param], dims)
            ai_hc.get_inits(variant, spec.get("inits", []))
            assert ai_hc.get_mem_bytes(variant) > 0
            if problem in MODEL_PROBLEMS:
                assert variant[ai_hc.VKey.TYPE] == "bfloat16"
                assert ai_hc.get_atol(variant) >= 5e-3

    def test_ci_shapes_are_ragged(self):
        """Test ci variants have row counts and sizes off the vector widths."""
        for problem in PROBLEMS:
            _, spec = _load(problem)
            variants = ai_hc.expand_variants(spec["ci"])
            # The rows: ROWS, or the ops' batch or tokens.
            dims = variants[0][ai_hc.VKey.DIMS]
            rows = next(k for k in ("ROWS", "BATCH", "TOKENS") if k in dims)
            assert any(v[ai_hc.VKey.DIMS][rows] % 2 == 1 for v in variants)
            sizes = [
                n
                for v in variants
                for k, n in v[ai_hc.VKey.DIMS].items()
                if k != rows and isinstance(n, int) and not isinstance(n, bool)
            ]
            assert any(n % 32 for n in sizes)

    def test_seed_fidelity_of_weights(self):
        """Test weights come from the seed in a fixed order."""
        a, _, _ = _build("fused/mlp_swiglu", "ci")
        torch.manual_seed(1)
        b, _, _ = _build("fused/mlp_swiglu", "ci")
        assert list(a.state_dict()) == ["gate_up_proj.weight", "down_proj.weight"]
        assert list(b.state_dict()) == list(a.state_dict())


def _rms64(model, x, residual=None):
    """RMSNorm by explicit sums in f64."""
    weight = model.weight.double() + (1.0 if model.gemma else 0.0)
    x = x.double()
    if residual is not None:
        x = x + residual.double()
    mean_sq = (x * x).sum(-1, keepdim=True) / x.shape[-1]
    y = x / torch.sqrt(mean_sq + model.eps) * weight
    return (y, x) if residual is not None else y


def _linear64(model, x):
    weight = next(iter(model.parameters())).double()
    return x.double() @ weight.T


def _linear_bias64(model, x):
    return x.double() @ model.linear.weight.double().T + model.linear.bias.double()


def _silu64(model, x):
    a, b = x.double().chunk(2, dim=-1)
    return a / (1 + torch.exp(-a)) * b


def _gelu64(model, x):
    a, b = x.double().chunk(2, dim=-1)
    inner = math.sqrt(2 / math.pi) * (a + 0.044715 * a**3)
    return 0.5 * a * (1 + torch.tanh(inner)) * b


def _gelu_erf64(model, x):
    a, b = x.double().chunk(2, dim=-1)
    return 0.5 * a * (1 + torch.special.erf(a / math.sqrt(2))) * b


def _gelu_new64(model, x):
    x = x.double()
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def _gelu_fast64(model, x):
    x = x.double()
    return 0.5 * x * (1 + torch.tanh(x * 0.7978845608 * (1 + 0.044715 * x * x)))


def _gelu_quick64(model, x):
    x = x.double()
    return x / (1 + torch.exp(-1.702 * x))


def _gdn_gating64(model, A_log, a, b, dt_bias):
    x = a.double() + dt_bias.double()
    softplus = torch.where(x > 20, x, torch.log(1 + torch.exp(x)))
    g = -torch.exp(A_log.double()) * softplus
    return g.unsqueeze(0), (1 / (1 + torch.exp(-b.double()))).unsqueeze(0)


def _mlp64(model, x):
    gate, up = (x.double() @ model.gate_up_proj.weight.double().T).chunk(2, dim=-1)
    return (gate / (1 + torch.exp(-gate)) * up) @ model.down_proj.weight.double().T


def _conv_update64(model, x, state, weight, bias, idx):
    """A loop over rows and taps; the state as it was before the step."""
    out, new = torch.empty(x.shape, dtype=torch.float64), state.double().clone()
    width = weight.size(1)
    for r, slot in enumerate(idx.tolist()):
        taps = [state[slot, :, j].double() for j in range(width - 1)] + [x[r].double()]
        y = bias.double() + sum(weight[:, j].double() * taps[j] for j in range(width))
        out[r] = y / (1 + torch.exp(-y))
        new[slot] = torch.stack(taps[1:], dim=1)
    return out, new


def _conv_fwd64(model, x, weight, bias, state, starts, slots, init):
    """A loop over tokens and taps; positions before a sequence read its
    initial state or zeros."""
    width = weight.size(1)
    out = torch.empty(int(starts[-1]), x.size(1), dtype=torch.float64)
    new = state.double().clone()
    for s, slot in enumerate(slots.tolist()):
        a, b = int(starts[s]), int(starts[s + 1])
        old = (
            state[slot].double()
            if init[s]
            else torch.zeros(x.size(1), width - 1, dtype=torch.float64)
        )

        def tap(i, a=a, old=old):
            return x[i].double() if i >= a else old[:, width - 1 + i - a]

        for t in range(a, b):
            y = bias.double() + sum(
                weight[:, j].double() * tap(t - width + 1 + j) for j in range(width)
            )
            out[t] = y / (1 + torch.exp(-y))
        new[slot] = torch.stack(
            [tap(b - width + 1 + j) for j in range(width - 1)], dim=1
        )
    return out, new


def _gdn_decode64(model, q, k, v, a, b, A_log, dt_bias, state, idx):
    """Per row and value head, with the state as a K x V matrix."""
    heads, group = v.size(2), v.size(2) // q.size(2)
    out = torch.empty(v.size(1), 1, heads, v.size(3), dtype=torch.float64)
    new = state.double().clone()
    for r, slot in enumerate(idx.tolist()):
        for h in range(heads):
            x = float(a[r, h]) + float(dt_bias[h])
            g = -math.exp(float(A_log[h])) * (x if x > 20 else math.log1p(math.exp(x)))
            beta = 1 / (1 + math.exp(-float(b[r, h])))
            qv, kv = q[0, r, h // group].double(), k[0, r, h // group].double()
            qv = qv / torch.sqrt(qv @ qv + 1e-5) / math.sqrt(q.size(-1))
            kv = kv / torch.sqrt(kv @ kv + 1e-5)
            m = state[slot, h].double() * math.exp(g)
            m = m + torch.outer(kv, (v[0, r, h].double() - kv @ m) * beta)
            out[r, 0, h] = qv @ m
            new[slot, h] = m
    return out, new


SECOND_FORMULATIONS = {
    "motif/01_linear": _linear64,
    "motif/01_linear_bias": _linear_bias64,
    "motif/04_rms_norm": _rms64,
    "motif/04_fused_add_rms_norm": _rms64,
    "motif/06_gelu_and_mul": _gelu64,
    "motif/06_silu_and_mul": _silu64,
    "motif/11_lm_head": _linear64,
    "ops/01_gelu_and_mul": _gelu_erf64,
    "ops/02_gelu_new": _gelu_new64,
    "ops/03_gelu_fast": _gelu_fast64,
    "ops/04_gelu_quick": _gelu_quick64,
    "ops/05_fused_gdn_gating": _gdn_gating64,
    "ops/10_causal_conv1d_update": _conv_update64,
    "ops/11_causal_conv1d_fwd": _conv_fwd64,
    "ops/12_gdn_decode": _gdn_decode64,
    "fused/mlp_swiglu": _mlp64,
}


# Outputs whose dtype isn't the inputs' (by output index).
F32_OUTPUTS = {
    "ops/05_fused_gdn_gating": {0: torch.float32},
    "ops/12_gdn_decode": {1: torch.float32},
}


class TestAgainstF64:
    """Each reference equals a second formulation in f64."""

    def test_every_problem_has_a_formulation(self):
        """Test no problem is left without a second formulation."""
        assert sorted(SECOND_FORMULATIONS) == MODEL_PROBLEMS

    @pytest.mark.parametrize("problem", MODEL_PROBLEMS)
    def test_f32(self, problem):
        """Test the f32 reference agrees with f64 on all ci variants."""
        _, spec = _load(problem)
        for index in range(len(ai_hc.expand_variants(spec["ci"]))):
            model, inputs, _ = _build(problem, "ci", index)
            with torch.no_grad():
                out = model(*[x.clone() for x in inputs])  # some update inputs
            expected = SECOND_FORMULATIONS[problem](model, *inputs)
            outs = out if isinstance(out, tuple) else (out,)
            exps = expected if isinstance(expected, tuple) else (expected,)
            assert len(outs) == len(exps)
            for got, exp in zip(outs, exps):
                assert got.dtype == torch.float32
                torch.testing.assert_close(got.double(), exp, rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize("problem", MODEL_PROBLEMS)
    def test_bf16_within_spec_tolerance(self, problem):
        """Test the bf16 reference meets the bench-cpu tolerances against f64."""
        _, spec = _load(problem)
        bench = ai_hc.expand_variants(spec["bench-cpu"])[0]
        model, inputs, _ = _build(problem, "ci", 0, dtype="bfloat16")
        with torch.no_grad():
            out = model(*[x.clone() for x in inputs])  # some update inputs
        expected = SECOND_FORMULATIONS[problem](model, *inputs)
        outs = out if isinstance(out, tuple) else (out,)
        exps = expected if isinstance(expected, tuple) else (expected,)
        for index, (got, exp) in enumerate(zip(outs, exps)):
            dtype = F32_OUTPUTS.get(problem, {}).get(index, torch.bfloat16)
            assert got.dtype == dtype
            exp = exp.to(dtype)
            assert torch.allclose(
                got, exp, rtol=ai_hc.get_rtol(bench), atol=ai_hc.get_atol(bench)
            )

    def test_gemma_weight_offset(self):
        """Test the Gemma form scales by 1 + w and the plain form by w."""
        plain, inputs, _ = _build("motif/04_rms_norm", "ci", 0)
        gemma = type(plain)(plain.weight.numel(), plain.eps, True)
        with torch.no_grad():
            gemma.weight.copy_(plain.weight - 1.0)
            torch.testing.assert_close(gemma(*inputs), plain(*inputs))


class TestTupleComparison:
    """check_correctness compares every output."""

    def test_wrong_second_output_is_caught(self):
        """Test a wrong residual output of the fused norm fails the check."""
        model, inputs, _ = _build("motif/04_fused_add_rms_norm", "ci")
        with torch.no_grad():
            ref = model(*inputs)
        assert isinstance(ref, tuple) and len(ref) == 2
        assert check_correctness(ref, tuple(t.clone() for t in ref), 1e-2, 1e-5)
        wrong = (ref[0].clone(), ref[1] + 1.0)
        assert not check_correctness(ref, wrong, 1e-2, 1e-5)
        wrong = (ref[0] + 1.0, ref[1].clone())
        assert not check_correctness(ref, wrong, 1e-2, 1e-5)

    def test_structure_mismatch_is_a_failure(self):
        """Test a different length, type or shape returns False, not raises."""
        a, b = torch.ones(2, 3), torch.ones(2, 3)
        assert check_correctness([a, b], (a, b), 1e-2, 1e-5)
        assert not check_correctness((a, b), (a,), 1e-2, 1e-5)
        assert not check_correctness((a, b), a, 1e-2, 1e-5)
        assert not check_correctness(a, (a, b), 1e-2, 1e-5)
        assert not check_correctness((a, b), (a, torch.ones(3, 2)), 1e-2, 1e-5)
        assert not check_correctness((a, b), (a, "text"), 1e-2, 1e-5)

    def test_nested_outputs(self):
        """Test nested tuples are compared element by element."""
        a, b, c = torch.ones(2), torch.zeros(3), torch.ones(1)
        assert check_correctness((a, (b, c)), (a, (b, c)), 1e-2, 1e-5)
        assert not check_correctness((a, (b, c)), (a, (b, c + 1)), 1e-2, 1e-5)

    def test_tensor_comparison_unchanged(self):
        """Test single tensors are checked as before."""
        a = torch.ones(4)
        assert check_correctness(a, a * 1.001, 1e-2, 1e-5)
        assert not check_correctness(a, a * 1.1, 1e-2, 1e-5)
        assert not check_correctness(a, torch.ones(5), 1e-2, 1e-5)
