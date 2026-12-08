"""Tests for the runner problems of the vllm_cpu suite.

The references are checked against loops written from the definitions, and the
Triton and Helion kernels against the references. The kernels compile, so their
tests run only with ``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import math
import os

import pytest
import torch

from ai_bench.harness import core as ai_hc
from ai_bench.harness import runner as ai_hr
from ai_bench.utils import finder

SUITE = "vllm_cpu"
GROUP = "runner"
PROBLEMS = sorted(p.stem for p in (finder.specs() / SUITE / GROUP).glob("*.yaml"))
CPU = torch.device("cpu")
INF = float("inf")
NAN = float("nan")

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1 to run",
)


def _cases(problem, backend=ai_hc.Backend.PYTORCH):
    """Model and inputs of every ci variant."""
    ref = ai_hr.KernelBenchRunner(suite=SUITE, device=CPU)
    runner = ai_hr.KernelBenchRunner(suite=SUITE, device=CPU, backend=backend)
    spec = ref.load_spec(ref.specs / GROUP / f"{problem}.yaml")
    model_cls = runner.load_model(runner.kernels / GROUP / f"{problem}.py")
    for variant in ai_hc.expand_variants(spec["ci"]):
        model = runner.init_model(model_cls, variant, runner.get_spec_inits(spec))
        torch.manual_seed(0)
        yield model, ai_hc.get_inputs(variant, spec["inputs"])


def _run(model, inputs):
    """Outputs as a tuple, from copies of the inputs."""
    with torch.no_grad():
        out = model(*[x.clone() for x in inputs])
    return out if isinstance(out, tuple) else (out,)


def _assert_same(got, expected):
    assert len(got) == len(expected)
    for g, e in zip(got, expected):
        exact = {} if e.is_floating_point() else {"rtol": 0, "atol": 0}
        torch.testing.assert_close(g, e, equal_nan=True, **exact)


def _greedy(logits, idx, temperature, seeds, pos):
    best = []
    for row in logits.tolist():
        nans = [i for i, x in enumerate(row) if math.isnan(x)]
        best.append(nans[0] if nans else row.index(max(row)))
    return (torch.tensor(best),)


def _counts(num_sampled, seq_lens, cu, idx, prefill_len):
    sampled, rejected = [], []
    for i, slot in enumerate(idx.tolist()):
        done = seq_lens[i].item() >= prefill_len[slot].item()
        sampled.append(num_sampled[i].item() if done else 0)
        rejected.append((cu[i + 1] - cu[i]).item() - sampled[i] if done else 0)
    return tuple(torch.tensor(x, dtype=torch.int32) for x in (sampled, rejected))


def _temperature(logits, idx, temperature):
    out = logits.double()
    for i, slot in enumerate(idx.tolist()):
        out[i] /= temperature[slot].item() or 1.0
    return (out.to(logits.dtype),)


def _min_p(logits, idx, min_p):
    out = logits.clone()
    for i, slot in enumerate(idx.tolist()):
        probs = torch.softmax(logits[i].double(), 0)
        out[i, probs < min_p[slot].item() * probs.max() * (1 - 1e-6)] = -INF
    return (out,)


def _logprobs(logits, token_ids):
    logits = logits.double()
    total = torch.exp(logits).sum(-1, keepdim=True)
    rows = torch.arange(len(logits))[:, None]
    return ((logits[rows, token_ids] - total.log()).float(),)


def _ranks(logits, token_ids):
    rows = zip(logits.tolist(), token_ids.tolist())
    return (torch.tensor([sum(x >= row[t] for x in row) for row, t in rows]),)


def _block_table(idx, table, num_blocks, batch):
    out = torch.zeros_like(batch)
    for i, slot in enumerate(idx.tolist()):
        n = num_blocks[slot].item()
        out[i, :n] = table[slot, :n]
    return (out,)


def _combine(input_ids, idx, last_sampled, starts, seq_lens, prefill_len):
    out = input_ids.clone()
    for i, slot in enumerate(idx.tolist()):
        if seq_lens[i] > prefill_len[slot]:
            out[starts[i + 1] - 1] = last_sampled[slot, 0]
    return starts[1:].long() - 1, out


def _add_computed(idx, num_computed, starts):
    out = num_computed.clone()
    for i, slot in enumerate(idx.tolist()):
        out[slot] += starts[i + 1] - starts[i]
    return (out,)


def _post_update(
    idx, computed, last, counts, sampled, num_sampled, num_rejected, starts, ids, length
):
    out = [x.clone() for x in (computed, last, counts, ids, length)]
    computed, last, counts, ids, length = out
    for i, slot in enumerate(idx.tolist()):
        computed[slot] += starts[i + 1] - starts[i] - num_rejected[i]
        if num_sampled[i] > 0:
            token = sampled[i, 0].item()
            last[slot, 0] = token
            ids[slot, length[slot].item()] = token
            counts[slot, token] += 1
            length[slot] += 1
    return tuple(out)


def _logit_bias(
    logits,
    idx,
    pos,
    num_allowed,
    allowed_ids,
    num_bias,
    bias_ids,
    bias,
    min_lens,
    num_stop,
    stop_ids,
):
    out = logits.clone()
    for i, slot in enumerate(idx.tolist()):
        allowed = allowed_ids[slot, : num_allowed[slot]].tolist()
        if allowed:
            out[i] = torch.tensor(
                [x if t in allowed else -INF for t, x in enumerate(logits[i].tolist())]
            )
        for j in range(num_bias[slot]):
            out[i, bias_ids[slot, j]] += bias[slot, j]
        if pos[i] + 1 < min_lens[slot]:
            out[i, stop_ids[slot, : num_stop[slot]].long()] = -INF
    return (out,)


def _hash(seed, pos, token):
    """MurmurHash3 of four 32-bit words, in Python integers."""
    mask = 0xFFFFFFFF

    def rotl(value, shift):
        return (value << shift | value >> (32 - shift)) & mask

    h = 0
    for key in (seed & mask, seed >> 32 & mask, pos & mask, token):
        key = rotl(key * 0xCC9E2D51 & mask, 15) * 0x1B873593 & mask
        h = (rotl(h ^ key, 13) * 5 + 0xE6546B64) & mask
    h ^= 16
    h = (h ^ h >> 16) * 0x85EBCA6B & mask
    h = (h ^ h >> 13) * 0xC2B2AE35 & mask
    return h ^ h >> 16


def _gumbel(logits, idx, temperature, seeds, pos):
    best = []
    for i, slot in enumerate(idx.tolist()):
        row = logits[i].tolist()
        if temperature[slot] != 0:
            for token in range(len(row)):
                u = (_hash(seeds[slot].item(), pos[i].item(), token) + 0.5) / 2**32
                row[token] -= math.log(-math.log1p(-u))
        best.append(row.index(max(row)))
    return (torch.tensor(best),)


def _positions(idx, starts, num_computed, pos, seq_lens):
    pos, lengths = pos.clone(), torch.zeros_like(seq_lens)
    for i, slot in enumerate(idx.tolist()):
        before = num_computed[slot].item()
        tokens = range(starts[i], starts[i + 1])
        lengths[i] = before + len(tokens)
        for k, t in enumerate(tokens):
            pos[t] = before + k
    return pos, lengths


def _prefill(input_ids, next_tokens, idx, starts, ids, prefill_len, num_computed):
    input_ids, next_tokens = input_ids.clone(), next_tokens.clone()
    for i, slot in enumerate(idx.tolist()):
        at, end = num_computed[slot].item(), prefill_len[slot].item()
        if at >= end:
            continue
        for t in range(starts[i], starts[i + 1]):
            input_ids[t] = ids[slot, at]
            at += 1
        for k in range(len(next_tokens)):
            next_tokens[k, slot] = ids[slot, at + k] if at + k < end else 0
    return input_ids, next_tokens


def _slots(idx, starts, pos, table, slots):
    out = torch.full_like(slots, -1)
    for i, slot in enumerate(idx.tolist()):
        for t in range(starts[i], starts[i + 1]):
            block, offset = divmod(pos[t].item(), 128)
            if slot >= 0:
                out[t] = table[slot, block].item() * 128 + offset
    return (out,)


def _prompt_ids(starts, idx, num_computed, ids):
    out = []
    for i, slot in enumerate(idx.tolist()):
        first = num_computed[slot].item() + 1
        out += ids[slot, first : first + (starts[i + 1] - starts[i]).item()].tolist()
    return (torch.tensor(out),)


def _grammar(logits, requests, cu, bitmask):
    out = logits.clone()
    for words, request in zip(bitmask.tolist(), requests.tolist()):
        for row in range(cu[request], cu[request + 1]):
            for token in range(logits.shape[1]):
                if not words[token // 32] >> token % 32 & 1:
                    out[row, token] = -INF
    return (out,)


def _penalties(logits, idx, repetition, frequency, presence, prompt_mask, counts):
    out = logits.double()
    for i, slot in enumerate(idx.tolist()):
        for token in range(logits.shape[1]):
            count = counts[slot, token].item()
            bit = prompt_mask[slot, token // 32].item() >> token % 32 & 1
            if bit or count:
                factor = repetition[slot].item()
                out[i, token] *= 1 / factor if out[i, token] > 0 else factor
            out[i, token] -= frequency[slot].item() * count
            out[i, token] -= presence[slot].item() * (count > 0)
    return (out.to(logits.dtype),)


def _bad_words(
    logits, idx, word_tokens, word_offsets, num_words, ids, prompt_len, total_len
):
    out = logits.clone()
    for i, slot in enumerate(idx.tolist()):
        output = ids[slot, prompt_len[slot] : total_len[slot]].tolist()
        for w in range(num_words[slot]):
            start, end = word_offsets[slot, w], word_offsets[slot, w + 1]
            *prefix, last = word_tokens[slot, start:end].tolist()
            if output[len(output) - len(prefix) :] == prefix:
                out[i, last] = -INF
    return (out,)


def _write_rows(output, indices, starts, contents, offsets):
    out = output.clone()
    for w, row in enumerate(indices.tolist()):
        values = contents[offsets[w] : offsets[w + 1]]
        out[row, starts[w] : starts[w] + len(values)] = values
    return (out,)


def _top_k_top_p(logits, k, p):
    out = logits.clone()
    for i, row in enumerate(logits.double().tolist()):
        order = sorted(range(len(row)), key=lambda j: (row[j], -j))
        kth = row[order[len(row) - min(max(k[i].item(), 1), len(row))]]
        kept = [j for j in order if row[j] >= kth]
        mass = [math.exp(row[j] - row[kept[-1]]) for j in kept]
        total, acc, cut = sum(mass), 0.0, 1 - p[i].item()
        dropped = {j for j in range(len(row)) if row[j] < kth}
        for n, j in enumerate(kept[:-1]):  # ascending; the largest stays
            acc += mass[n]
            if acc / total <= cut:
                dropped.add(j)
        for j in dropped:
            out[i, j] = -INF
    return (out,)


DEFINITIONS = {
    "01_greedy_sample": _greedy,
    "02_sampled_and_rejected": _counts,
    "03_temperature": _temperature,
    "04_min_p": _min_p,
    "05_token_logprobs": _logprobs,
    "06_token_ranks": _ranks,
    "08_gather_block_table": _block_table,
    "09_combine_tokens": _combine,
    "10_add_computed_tokens": _add_computed,
    "11_post_update": _post_update,
    "12_logit_bias": _logit_bias,
    "13_gumbel_sample": _gumbel,
    "14_positions_and_lengths": _positions,
    "15_prefill_tokens": _prefill,
    "16_slot_mapping": _slots,
    "17_prompt_token_ids": _prompt_ids,
    "18_grammar_bitmask": _grammar,
    "19_penalties": _penalties,
    "20_bad_words": _bad_words,
    "21_write_rows": _write_rows,
    "22_top_k_top_p": _top_k_top_p,
}


class TestReferences:
    """The PyTorch references follow the definitions."""

    @pytest.mark.parametrize("problem", sorted(DEFINITIONS))
    def test_definition(self, problem):
        """Test the reference equals loops over the definition."""
        for model, inputs in _cases(problem):
            _assert_same(_run(model, inputs), DEFINITIONS[problem](*inputs))

    def test_every_problem_has_a_definition(self):
        """Test no reference is left without a check."""
        assert sorted([*DEFINITIONS, "07_logprob_token_ids"]) == PROBLEMS

    def test_token_ids(self):
        """Test the id lists: the request's own, else the top-k, padded by 0."""
        for model, inputs in _cases("07_logprob_token_ids"):
            ids, valid = _run(model, inputs)
            sampled, topk_ids, idx, num_token_ids, token_ids = inputs
            for i, slot in enumerate(idx.tolist()):
                num = num_token_ids[slot].item()
                tail = token_ids[slot, :num] if num else topk_ids[i]
                row = [sampled[i].item(), *tail.tolist()]
                assert ids[i, : len(row)].tolist() == row
                assert not ids[i, len(row) :].any()
                assert valid[i].tolist() == [c < len(row) for c in range(len(ids[i]))]


BACKENDS = [ai_hc.Backend.TRITON, ai_hc.Backend.HELION_MLIR]


# Kernels only some backends have.
ONLY = {"22_top_k_top_p": [ai_hc.Backend.HELION_MLIR]}
# Logits must be finite or -inf.
NO_EDGE_ROWS = ["22_top_k_top_p"]


def _edge_rows(logits):
    """Rows with special values and ties in place of the first ones."""
    n = logits.shape[1]
    logits = logits.clone()
    logits[0] = 1.5
    logits[1, [n - 1, n // 2, 7]] = 100.0
    logits[2, [5, n - 1]] = INF
    logits[3, [0, n // 3, n - 1]] = -INF
    return logits


@kernel_test
@pytest.mark.timeout(300)
@pytest.mark.parametrize("backend", BACKENDS, ids=str)
@pytest.mark.parametrize("problem", PROBLEMS)
def test_kernels_match_reference(problem, backend):
    """Test a backend's kernel on the ci variants, twice from fresh inputs."""
    pytest.importorskip(
        "triton.backends.cpu" if backend == "triton" else "helion_mlir_backend"
    )
    if backend not in ONLY.get(problem, BACKENDS):
        pytest.skip(f"no {backend} kernel")
    cases = zip(_cases(problem), _cases(problem, backend))
    for (ref, inputs), (model, _) in cases:
        expected = _run(ref, inputs)
        _assert_same(_run(model, inputs), expected)
        _assert_same(_run(model, inputs), expected)
        if (
            inputs[0].is_floating_point()
            and len(inputs[0]) >= 4
            and problem not in NO_EDGE_ROWS
        ):
            edge = [_edge_rows(inputs[0]), *inputs[1:]]
            _assert_same(_run(model, edge), _run(ref, edge))


@kernel_test
@pytest.mark.timeout(300)
@pytest.mark.parametrize("problem", ["01_greedy_sample", "04_min_p"])
def test_helion_nan(problem):
    """Test rows with NaNs give what the reference gives."""
    pytest.importorskip("helion_mlir_backend")
    ref, inputs = next(_cases(problem))
    model, _ = next(_cases(problem, ai_hc.Backend.HELION_MLIR))
    inputs[0][0, [9, 600]] = NAN
    inputs[0][1, -1] = NAN
    inputs[0][2] = NAN
    inputs[0][3, 3], inputs[0][3, 500] = INF, NAN
    _assert_same(_run(model, inputs), _run(ref, inputs))


# torch doesn't shift uint32 on CPUs, so the reference mode can't run the hash.
NO_REFERENCE_MODE = ["13_gumbel_sample"]


class _GeneratedError(Exception):
    """Ends a model's forward once its kernel's code is generated."""


def _portable_kernel(reference_mode):
    """helion.kernel for a backend's own kernel files, without the MLIR backend."""
    helion = pytest.importorskip("helion")
    from helion.runtime.ref_mode import RefMode

    original = helion.kernel

    def kernel(fn=None, **kwargs):
        if fn is None:
            return lambda fn: kernel(fn, **kwargs)
        assert kwargs.pop("backend") == "mlir"
        if reference_mode:
            return original(fn, ref_mode=RefMode.EAGER, **kwargs)
        bound = original(fn, **kwargs)

        def generate(*args):
            raise _GeneratedError(bound.bind(args).to_triton_code(kwargs["config"]))

        return generate

    return kernel


def _fresh_kernels(monkeypatch):
    """Empty kernel caches and prepared calls for the helpers the problems
    call, so that they build their kernels with the patched helion.kernel."""
    from vllm_cpu_checks import fresh_prepared

    from helion_mlir_cpu_utils import vllm_topk_topp

    fresh_prepared(monkeypatch, vllm_topk_topp)


class TestPortable:
    """The kernels are valid Helion, not only what the MLIR backend accepts."""

    @pytest.mark.parametrize(
        "problem", [p for p in PROBLEMS if p not in NO_REFERENCE_MODE]
    )
    def test_reference_mode(self, problem, monkeypatch):
        """Test Helion's reference mode, which runs plain torch, gives the result."""
        pytest.importorskip("helion_mlir_backend")
        _fresh_kernels(monkeypatch)
        monkeypatch.setattr("helion.kernel", _portable_kernel(reference_mode=True))
        for (ref, inputs), (model, _) in zip(
            _cases(problem), _cases(problem, ai_hc.Backend.HELION_MLIR)
        ):
            _assert_same(_run(model, inputs), _run(ref, inputs))

    @pytest.mark.parametrize("problem", PROBLEMS)
    def test_triton_code(self, problem, monkeypatch):
        """Test Helion's own code generation takes the kernel and its config."""
        pytest.importorskip("helion_mlir_backend")
        _fresh_kernels(monkeypatch)
        monkeypatch.setattr("helion.kernel", _portable_kernel(reference_mode=False))
        model, inputs = next(_cases(problem, ai_hc.Backend.HELION_MLIR))
        with pytest.raises(_GeneratedError) as generated:
            _run(model, inputs)
        assert "@triton.jit" in str(generated.value)
