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
from vllm_cpu_checks import in_threads
from vllm_cpu_checks import inference_orders
from vllm_cpu_checks import kernel_test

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
@pytest.mark.parametrize(
    "tokens, d", [(7, 512), (7, 2048), (83, 512), (83, 2048), (5, 300)]
)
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
        torch.testing.assert_close(
            got.double(), _activation64(op, x), atol=atol, rtol=rtol
        )
        out.fill_(float("nan"))


def _gating64(A_log, a, b, dt_bias):
    x = a.double() + dt_bias.double()
    g = -torch.exp(A_log.double()) * torch.where(x > 20, x, torch.log1p(torch.exp(x)))
    return g.unsqueeze(0), torch.sigmoid(b.double()).unsqueeze(0)


@kernel_test
# Up to 4096 values the rows kernel; (600, 8) and (33, 130) take the 16 x 16
# tiles, with partial tiles of tokens and of heads.
@pytest.mark.parametrize(
    "tokens, heads", [(1, 4), (1, 8), (9, 4), (9, 8), (33, 13), (600, 8), (33, 130)]
)
def test_fused_gdn_gating(tokens, heads):
    """Test g (f32) and beta (bf16) at vLLM's test tolerances, with a in the
    linear branch of softplus too, in both buckets."""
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
    [(b, v) for v in (32000, 49152, 128256) for b in (1, 4, 16)]
    + [(3, 1000), (5, 4097)],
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


# fused_gumbel_argmax: vLLM's row loop (csrc/cpu/sampling_kernels.cpp,
# fused_gumbel_argmax_row) in Python floats, with its two skips: SplitMix64
# noise in uint64, -log(-log u) in f64, candidates compared as
# (x - best_x) + g > best_g, the first index on ties. The skips judge a
# token by 1 - u unrounded while its noise uses the rounded u, so they can
# skip a winner: +inf noise (u rounds to 1), and odd bits >= 2**52.
_GAMMA, _MASK = 0x9E3779B97F4A7C15, (1 << 64) - 1


def _splitmix64(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


def _exp(v):
    try:
        return math.exp(v)
    except OverflowError:
        return math.inf


def _gumbel_row(row, seed):
    return _gumbel_state(row, seed)[0]


def _gumbel_state(row, seed):
    """vLLM's loop (sampling_kernels.cpp:39-71): (token, best_x, best_g)."""
    key = _splitmix64(seed & _MASK)
    best_x = best_g = 0.0
    best, have = 0, False
    for i, x in enumerate(row.tolist()):
        if x == -math.inf:
            continue
        if have and (x - best_x) + 37.5 <= best_g:
            continue
        bits = _splitmix64((key + (i + 1) * _GAMMA) & _MASK) >> 11
        one_minus_u = (float((1 << 53) - 1 - bits) + 0.5) * 2.0**-53
        if have and one_minus_u >= _exp((x - best_x) - best_g):
            continue
        u = (bits + 0.5) * 2.0**-53  # rounds as C's double: 1.0 for bits = 2**53 - 1
        g = math.inf if u == 1.0 else -math.log(-math.log(u))
        if not have or (x - best_x) + g > best_g:
            have, best_x, best_g, best = True, x, g, i
    return best, best_x, best_g


@kernel_test
@pytest.mark.parametrize(
    "rows, vocab, kind",
    # The randn cases use vocabularies other cases compile anyway (3000: the
    # edge tests; 4097: "masked"), several chunks and a partial one. They had
    # 5000 and 9000, which the kernel takes the same way (the vocabulary is a
    # compile-time size).
    [
        (3, 3000, "randn"),
        (2, 4097, "randn"),
        (4, 4097, "masked"),
        (6, 2, "tied_huge"),
        (2, 300, "all_inf"),
        (8, 64, "zeros"),
    ],
)
def test_gumbel_argmax_is_vllms(rows, vocab, kind):
    """Test the same token as vLLM's algorithm, bit for bit: partial chunks,
    -inf masks, ties at f32's maximum, rows of only -inf, extreme seeds."""
    torch.manual_seed(0)
    logits = {
        "randn": lambda: torch.randn(rows, vocab),
        "masked": lambda: torch.where(
            torch.rand(rows, vocab) < 0.9, -math.inf, torch.randn(rows, vocab)
        ),
        "tied_huge": lambda: torch.full((rows, vocab), torch.finfo(torch.float32).max),
        "all_inf": lambda: torch.full((rows, vocab), -math.inf),
        "zeros": lambda: torch.zeros(rows, vocab),
    }[kind]()
    seeds = torch.tensor([0, -1, -(2**63), 2**63 - 1, 42, 7, 99, 1000][:rows])
    got = _vllm_ops().fused_gumbel_argmax(logits, seeds)
    assert got.dtype == torch.int64
    want = [_gumbel_row(logits[r], int(seeds[r])) for r in range(rows)]
    assert got.tolist() == want


@kernel_test
def test_gumbel_argmax_strided_and_empty():
    """Test strided inputs give the contiguous result, and an empty batch."""
    torch.manual_seed(0)
    logits = torch.randn(8, 1024)[:, ::2]
    seeds = torch.arange(16)[::2]
    ops = _vllm_ops()
    assert torch.equal(
        ops.fused_gumbel_argmax(logits, seeds),
        ops.fused_gumbel_argmax(logits.contiguous(), seeds.contiguous()),
    )
    empty = ops.fused_gumbel_argmax(torch.empty(0, 7), torch.empty(0, dtype=torch.long))
    assert empty.shape == (0,) and empty.dtype == torch.int64


@kernel_test
@pytest.mark.parametrize("op", ["greedy", "gumbel"])
def test_argmax_empty_after_warm_call(op):
    """Test an empty batch after a call of the same vocabulary: the second
    call finds the entry ready (its fast path), which must give [0] int64
    too. Regression: the fast path ran on 0 rows and then reduced the empty
    result (RuntimeError from out.max() / unsure.min())."""
    torch.manual_seed(0)
    ops = _vllm_ops()
    vocab = 1031  # a vocabulary no other test uses: this test warms it
    for rows in (2, 0, 3):
        logits = torch.randn(rows, vocab)
        if op == "greedy":
            got, want = ops.greedy_argmax(logits), logits.argmax(dim=-1).tolist()
        else:
            seeds = torch.arange(rows, dtype=torch.long)
            got = ops.fused_gumbel_argmax(logits, seeds)
            want = [_gumbel_row(logits[r], int(seeds[r])) for r in range(rows)]
        assert got.shape == (rows,) and got.dtype == torch.int64
        assert got.tolist() == list(want)


# The wrappers: refusals, inference mode, threads, fresh outputs, and a first
# call of an odd form that must not keep later calls off the native path.
def test_wrappers_refuse_mismatches():
    """Test shapes, dtypes and ops that don't match are refused."""
    ops = _vllm_ops()
    x = torch.randn(3, 8)
    with pytest.raises(ValueError):
        ops.activation("silu_and_mul", torch.empty(3, 8), x)  # out must be [3, 4]
    with pytest.raises(ValueError):
        ops.activation("silu_and_mul", torch.empty(3, 4, dtype=torch.bfloat16), x)
    with pytest.raises(ValueError):
        ops.activation("relu_and_mul", torch.empty(3, 4), x)
    with pytest.raises(ValueError):
        ops.activation("silu_and_mul", torch.empty(3, 3), torch.randn(3, 7))
    with pytest.raises(ValueError):
        ops.activation("gelu_new", torch.empty(3, 8, dtype=torch.int32), x.int())
    a = torch.rand(2, 4).bfloat16()
    with pytest.raises(ValueError):
        ops.fused_gdn_gating(torch.rand(3), a, a, torch.rand(4).bfloat16())
    with pytest.raises(ValueError):
        ops.fused_gdn_gating(torch.rand(4), a, a[:, :3], torch.rand(4).bfloat16())
    with pytest.raises(ValueError):
        ops.greedy_argmax(torch.randn(8))
    with pytest.raises(ValueError):
        ops.fused_gumbel_argmax(torch.randn(2, 8), torch.arange(3))
    with pytest.raises(ValueError):
        ops.fused_gumbel_argmax(torch.randn(2, 8), torch.arange(2, dtype=torch.int32))
    # Non-tensors, also where a prepared call could exist for the other arguments.
    with pytest.raises(ValueError):
        ops.activation("silu_and_mul", torch.empty(3, 4), [[1.0] * 8] * 3)
    with pytest.raises(ValueError):
        ops.activation("silu_and_mul", None, x)
    with pytest.raises(ValueError):
        ops.fused_gdn_gating(torch.rand(4), a, [0.0] * 4, torch.rand(4).bfloat16())
    with pytest.raises(ValueError):
        ops.greedy_argmax([[1.0, 2.0]])
    with pytest.raises(ValueError):
        ops.fused_gumbel_argmax([[1.0, 2.0]], torch.arange(1))


def _all_ops(seed):
    """Each op once on fresh inputs of fixed shapes, with its f64 or exact
    check."""
    ops = _vllm_ops()
    torch.manual_seed(seed)
    x = torch.randn(5, 2 * 96)
    got = ops.activation("silu_and_mul", torch.empty(5, 96), x)
    torch.testing.assert_close(
        got.double(), _activation64("silu_and_mul", x), atol=1e-5, rtol=1.3e-6
    )
    a, b = torch.rand(3, 8).bfloat16(), torch.rand(3, 8).bfloat16()
    A_log, dt_bias = torch.rand(8), torch.rand(8).bfloat16()
    g, beta = ops.fused_gdn_gating(A_log, a, b, dt_bias)
    g64, beta64 = _gating64(A_log, a, b, dt_bias)
    torch.testing.assert_close(g.double(), g64, atol=1e-4, rtol=1e-4)
    logits = torch.randn(3, 5000)
    assert torch.equal(ops.greedy_argmax(logits), logits.argmax(-1))
    seeds = torch.arange(3)
    want = [_gumbel_row(logits[r], r) for r in range(3)]
    assert ops.fused_gumbel_argmax(logits, seeds).tolist() == want
    return beta


@kernel_test
@pytest.mark.parametrize("first_inference", [False, True])
def test_wrappers_inference_mode_both_orders(first_inference):
    """Test every op inside and outside torch.inference_mode, in both orders."""
    inference_orders(lambda mode: _all_ops(int(mode)), first_inference)


@kernel_test
def test_wrappers_take_native_calls():
    """Test every op's second call of a shape goes through a native prepared
    call (when the native extension is there)."""
    from helion_mlir_backend._compiler import native

    _all_ops(0)
    _all_ops(1)
    if native.module() is None:
        pytest.skip("no native extension")
    ops = _vllm_ops()
    kinds = {
        key[0]
        for key, entry in ops._PREPARED.items()
        if type(entry.call).__name__ == "PreparedRun"
    }
    assert {"silu_and_mul", "gating", "greedy", "gumbel"} <= kinds


@kernel_test
def test_wrappers_two_threads():
    """Test two threads calling the same ops on their own inputs."""

    def work(seed):
        for i in range(20):
            _all_ops(seed * 100 + i)

    in_threads(work, [(1,), (2,)])


@kernel_test
def test_wrappers_return_fresh_outputs():
    """Test no output of one call is the storage of the next call's."""
    ops = _vllm_ops()
    a, b = torch.rand(2, 4).bfloat16(), torch.rand(2, 4).bfloat16()
    A_log, dt_bias = torch.rand(4), torch.rand(4).bfloat16()
    first = ops.fused_gdn_gating(A_log, a, b, dt_bias)
    second = ops.fused_gdn_gating(A_log, a, b, dt_bias)
    for x, y in zip(first, second):
        assert x.data_ptr() != y.data_ptr()
    logits = torch.randn(2, 5000)
    assert ops.greedy_argmax(logits).data_ptr() != ops.greedy_argmax(logits).data_ptr()
    seeds = torch.arange(2)
    assert (
        ops.fused_gumbel_argmax(logits, seeds).data_ptr()
        != ops.fused_gumbel_argmax(logits, seeds).data_ptr()
    )


@kernel_test
def test_odd_first_call_keeps_native_path():
    """Test a first call in place (out is x) or on strided tensors still
    gives right results, and later plain calls of that shape take the
    native prepared call."""
    from helion_mlir_backend._compiler import native

    ops = _vllm_ops()
    torch.manual_seed(0)
    x = torch.randn(6, 136)
    want = _activation64("gelu_quick", x)
    inplace = x.clone()
    ops.activation("gelu_quick", inplace, inplace)
    torch.testing.assert_close(inplace.double(), want, atol=1e-5, rtol=1.3e-6)
    strided = torch.randn(6, 272)[:, ::2]
    out = torch.empty(6, 136)
    ops.activation("gelu_quick", out, strided)
    torch.testing.assert_close(
        out.double(), _activation64("gelu_quick", strided), atol=1e-5, rtol=1.3e-6
    )
    out = torch.empty(6, 136)
    ops.activation("gelu_quick", out, x)
    torch.testing.assert_close(out.double(), want, atol=1e-5, rtol=1.3e-6)
    if native.module() is not None:
        entry = ops._PREPARED.get(("gelu_quick", x.dtype, 136, True))
        assert type(entry.call).__name__ == "PreparedRun"


@kernel_test
def test_greedy_argmax_out_of_vocab_raises(monkeypatch):
    """Test a token outside the vocabulary (the kernel's sentinel) raises,
    on the prepared and on the checked path (the kernel after a refused
    native call), rather than being returned."""
    from helion_mlir_cpu_utils.vllm_prepared import refused

    ops = _vllm_ops()
    logits = torch.randn(2, 3000)
    assert ops.greedy_argmax(logits).tolist() == torch.argmax(logits, dim=-1).tolist()
    entry = ops._PREPARED.get(("greedy", logits.dtype, logits.shape[1]))

    def sentinel(*args):
        return torch.full((2,), 2**31 - 1, dtype=torch.int64)

    monkeypatch.setattr(entry, "call", sentinel)
    with pytest.raises(RuntimeError, match="outside the vocabulary"):
        ops.greedy_argmax(logits)
    monkeypatch.setattr(entry, "call", refused)
    monkeypatch.setattr(entry, "kernel", sentinel)
    with pytest.raises(RuntimeError, match="outside the vocabulary"):
        ops._greedy_checked(logits)


@kernel_test
def test_gumbel_unsure_rows_take_vllms_loop(monkeypatch):
    """Test rows the kernel leaves undecided (unsure, or flagged for vLLM's
    skip) are redone by vLLM's loop, on the prepared and the checked path."""
    from helion_mlir_cpu_utils.vllm_prepared import refused

    ops = _vllm_ops()
    torch.manual_seed(3)
    logits, seeds = torch.randn(3, 3000), torch.tensor([5, -7, 2**62])
    want = [_gumbel_row(logits[r], int(seeds[r])) for r in range(3)]
    assert ops.fused_gumbel_argmax(logits, seeds).tolist() == want
    entry = ops._PREPARED.get(("gumbel", logits.dtype, 3000))

    for flag, value in ((ops._UNSURE, -1), (ops._SKIPPED, 1)):

        def undecided(*args):  # a wrong result, with every row flagged
            # args: logits, seeds, then the call's rows of the buffers.
            args[2 + ops._UNSURE].zero_()
            args[2 + ops._SKIPPED].zero_()
            args[2 + flag].fill_(value)
            return torch.zeros(3, dtype=torch.int64)

        monkeypatch.setattr(entry, "call", undecided)
        assert ops.fused_gumbel_argmax(logits, seeds).tolist() == want
        monkeypatch.setattr(entry, "call", refused)  # the kernel, on the checked path
        monkeypatch.setattr(entry, "kernel", undecided)
        assert ops._gumbel_checked(logits, seeds).tolist() == want
        monkeypatch.undo()


# Edges of the f32 screen, forced with chosen seeds: SplitMix64 is a bijection,
# so a seed that gives a token chosen noise bits follows by inverting it twice.
def _unxorshift(y, s):
    x = y
    for _ in range(64 // s + 1):
        x = y ^ (x >> s)
    return x


def _splitmix64_inv(z):
    z = _unxorshift(z, 31)
    z = (z * pow(0x94D049BB133111EB, -1, 1 << 64)) & _MASK
    z = _unxorshift(z, 27)
    z = (z * pow(0xBF58476D1CE4E5B9, -1, 1 << 64)) & _MASK
    return _unxorshift(z, 30)


def _seed_for(token, bits):
    key = (_splitmix64_inv(bits << 11) - (token + 1) * _GAMMA) & _MASK
    seed = _splitmix64_inv(key)
    assert _splitmix64((_splitmix64(seed) + (token + 1) * _GAMMA) & _MASK) >> 11 == bits
    return seed - (1 << 64) if seed >= 1 << 63 else seed


_TOP = (1 << 53) - 1
_INF = math.inf
_EDGES = {
    # the smallest noise (-3.62) on a token 40 logits up: it wins
    "u_near_0_wins": [
        ((1234, 0), {1234: 40.0}),
        ((5, 1), {5: 40.0}),
        ((2999, 7), {2999: 40.0}),
    ],
    # u around 1/2, where the screen switches formulas
    "u_branch_boundary": [
        ((77, (1 << 52) - 1), {77: 30.0}),
        ((77, 1 << 52), {77: 30.0}),
        ((2048, (1 << 52) + 1), {2048: 30.0}),
    ],
    # bits 2**53 - 1: u rounds to 1, noise +inf; vLLM's skip (on 1 - u)
    # blocks it from a low logit (-30) unless it comes first, and lets it
    # win from a high one (+5)
    "noise_inf": [
        ((700, _TOP), {700: -30.0}),
        ((0, _TOP), {0: -30.0}),
        ((2999, _TOP), {2999: -30.0}),
        ((1500, _TOP), {1500: 5.0}),
    ],
    # +inf noise and +inf logits: the first of them wins
    "inf_order": [
        ((50, _TOP), {100: _INF}),
        ((1024, _TOP), {1023: _INF}),
        ((5, _TOP), {5: _INF}),
        ((9, _TOP), {8: _INF, 10: _INF}),
    ],
    "logits_inf": [
        (None, {10: _INF, 20: _INF, 30: _INF}),
        (None, {2000: _INF, 1500: _INF}),
        (None, {0: _INF, 1024: _INF, 2048: _INF}),
    ],
    # +inf noise on a -inf logit never wins
    "masked_noise_inf": [
        ((700, _TOP), {700: -_INF}),
        ((1, _TOP), {i: -_INF for i in range(3000) if i != 2500}),
    ],
}


@kernel_test
@pytest.mark.parametrize("kind", [*_EDGES, "near_ties"])
def test_gumbel_screen_edges(kind):
    """Test the f32 screen's edges, forced by chosen seeds: the extreme
    noises, +inf noise, +inf logits and their order, masked +inf noise, and
    scores that tie to ~4e-6 (where the exact winner may be outside the f32
    top two and the exact kernel must take over). Against vLLM's loop and the
    exact kernel, bit for bit."""
    ops = _vllm_ops()
    torch.manual_seed(1)
    if kind == "near_ties":
        seeds = [21, 22, 23]
        noise = [_gumbel_row_noise(s, 3000) for s in seeds]  # once per seed
        logits = torch.stack(
            [torch.tensor([5.0 - n[i] for i in range(3000)]) for n in noise]
        ).float()
    else:
        rows = _EDGES[kind]
        logits = torch.randn(len(rows), 3000)
        seeds = []
        for r, (force, fix) in enumerate(rows):
            seeds.append(_seed_for(*force) if force else r + 1)
            for t, val in fix.items():
                logits[r, t] = val
    seeds = torch.tensor(seeds)
    want = [_gumbel_row(logits[r], int(seeds[r])) for r in range(len(seeds))]
    assert ops.fused_gumbel_argmax(logits, seeds).tolist() == want
    assert _gumbel_exact(logits, seeds).tolist() == want


# vLLM skips token t without its noise if the running best B reaches t's
# skip score x_t - log((k + 0.5) / 2**53), k = 2**53 - 1 - bits, but its noise
# uses the rounded u: for odd bits >= 2**52, 1 - u = k / 2**53 and the noise
# is above the skip score. t's logit puts x_t + noise_t - B in the middle of
# that gap: t wins without the skips, vLLM skips it. (t, k, B's token): k = 2,
# 4, 6, B in another chunk than t or in t's; t first is not skipped.
_SKIP_ROWS = [(2999, 2, 100), (2999, 4, 2100), (2999, 6, 100), (0, 2, 100)]


@kernel_test
def test_gumbel_skip_window():
    """Test winners in vLLM's skip window take vLLM's token, not the
    no-skip argmax, and the token first in its row still wins."""
    ops = _vllm_ops()
    torch.manual_seed(1)
    logits, seeds = torch.randn(len(_SKIP_ROWS), 3000), []
    for r, (t, k, src) in enumerate(_SKIP_ROWS):
        seeds.append(_seed_for(t, _TOP - k))
        logits[r, src], logits[r, t] = 25.0, -_INF
        _, best_x, best_g = _gumbel_state(logits[r], seeds[-1])
        g = -math.log(-math.log((_TOP - k + 0.5) * 2.0**-53))
        logits[r, t] = (best_x + best_g) - (g - math.log((k + 0.5) * 2.0**-53)) / 2
    seeds = torch.tensor(seeds)
    want = [_gumbel_row(logits[r], int(seeds[r])) for r in range(len(seeds))]
    noskip = [
        int(
            torch.argmax(
                logits[r].double()
                + torch.tensor(_gumbel_row_noise(int(seeds[r]), 3000))
            )
        )
        for r in range(len(seeds))
    ]
    assert want == [100, 2100, 100, 0] and noskip == [
        2999,
        2999,
        2999,
        0,
    ]  # the edges are live
    assert ops.fused_gumbel_argmax(logits, seeds).tolist() == want
    assert _gumbel_exact(logits, seeds).tolist() == want


# NaN logits, as vLLM's loop treats them: a NaN that is the row's first
# non-(-inf) token wins (every later comparison with it is false); a NaN later
# never wins. (token, NaN positions, -inf positions, a high logit at 100).
_NAN_ROWS = [
    ((0,), (), False),
    ((1500,), (), False),
    ((2999,), (), True),
    ((10,), tuple(range(10)), False),
    ((5, 1030, 2500), (), True),
]


@kernel_test
def test_gumbel_nan_logits():
    """Test rows with NaN logits (first, in the middle, after the best, first
    after -inf, several) give vLLM's token on the fast and the exact path."""
    ops = _vllm_ops()
    torch.manual_seed(2)
    logits = torch.randn(len(_NAN_ROWS), 3000)
    for r, (nans, masked, high) in enumerate(_NAN_ROWS):
        if high:
            logits[r, 100] = 25.0
        for t in masked:
            logits[r, t] = -_INF
        for t in nans:
            logits[r, t] = math.nan
    seeds = torch.tensor([3, -4, 5, 2**40, -(2**50)])
    want = [_gumbel_row(logits[r], int(seeds[r])) for r in range(len(seeds))]
    assert (
        want[0] == 0 and want[2] == 100 and want[3] == 10 and want[4] == 100
    )  # vLLM's rule, as above
    assert ops.fused_gumbel_argmax(logits, seeds).tolist() == want
    assert _gumbel_exact(logits, seeds).tolist() == want


def _gumbel_row_noise(seed, vocab):
    key = _splitmix64(seed & _MASK)
    out = []
    for i in range(vocab):
        u = ((_splitmix64((key + (i + 1) * _GAMMA) & _MASK) >> 11) + 0.5) * 2.0**-53
        out.append(math.inf if u == 1.0 else -math.log(-math.log(u)))
    return out


@kernel_test
def test_any_token_count_one_compile_per_bucket():
    """Test calls of many token counts share one prepared call per op, dtype,
    width (gating: heads) and bucket (the token count is a runtime size), run
    natively, and give right results."""
    from helion_mlir_backend._compiler import native

    ops = _vllm_ops()
    torch.manual_seed(5)
    width = 2 * 96
    for rows in (1, 2, 3, 7, 16, 17, 31, 42, 43, 64, 83, 300):
        x = torch.randn(rows, width)
        out = torch.empty(rows, 96)
        ops.activation("silu_and_mul", out, x)
        torch.testing.assert_close(
            out.double(), _activation64("silu_and_mul", x), atol=1e-5, rtol=1.3e-6
        )
    keys = [
        key
        for key in ops._PREPARED
        if key[:3] == ("silu_and_mul", torch.float32, width)
    ]
    assert sorted(key[3] for key in keys) == [False, True]
    heads = 8  # the small bucket: up to 512 tokens
    for tokens in (1, 7, 300, 512, 513, 600, 1000):
        a, b = torch.rand(tokens, heads), torch.rand(tokens, heads)
        A_log, dt_bias = torch.rand(heads), torch.rand(heads)
        g, beta = ops.fused_gdn_gating(A_log, a, b, dt_bias)
        g64, beta64 = _gating64(A_log, a, b, dt_bias)
        torch.testing.assert_close(g.double(), g64, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(beta.double(), beta64, atol=1e-5, rtol=1e-5)
    gating = [
        key
        for key in ops._PREPARED
        if key[:4] == ("gating", torch.float32, torch.float32, heads)
    ]
    assert sorted(key[4] for key in gating) == [False, True]
    if native.module() is not None:
        for key in keys + gating:
            assert ops._PREPARED.get(key).call.native_calls > 0


@kernel_test
def test_rows_that_disagree_are_refused():
    """Test arguments whose token counts differ are refused (ValueError), also
    after the prepared calls exist: each is a runtime size of its own in the
    kernels, so the wrappers check them."""
    ops = _vllm_ops()
    x = torch.randn(5, 64)
    ops.activation("silu_and_mul", torch.empty(5, 32), x)
    with pytest.raises(ValueError):
        ops.activation("silu_and_mul", torch.empty(4, 32), x)
    a, b = torch.randn(5, 8), torch.randn(5, 8)
    A_log, dt = torch.randn(8), torch.randn(8)
    ops.fused_gdn_gating(A_log, a, b, dt)
    with pytest.raises(ValueError):
        ops.fused_gdn_gating(A_log, a, torch.randn(4, 8), dt)
    logits = torch.randn(5, 3000)
    ops.fused_gumbel_argmax(logits, torch.arange(5))
    with pytest.raises(ValueError):
        ops.fused_gumbel_argmax(logits, torch.arange(4))


# The f32 screen alone, and the Gumbel argmax with vLLM's exact f64 noise
# on every token, as kernels (at module level: Helion takes no closures),
# defined only where kernel tests run.
if os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") == "1":
    import helion
    import helion.language as hl

    from helion_mlir_cpu_utils.kernels import first_max
    from helion_mlir_cpu_utils.vllm_ops import _GUMBEL_CHUNK
    from helion_mlir_cpu_utils.vllm_ops import _chunk_buffers
    from helion_mlir_cpu_utils.vllm_ops import _chunk_total
    from helion_mlir_cpu_utils.vllm_ops import _gumbel
    from helion_mlir_cpu_utils.vllm_ops import _gumbel_f32
    from helion_mlir_cpu_utils.vllm_ops import _relative
    from helion_mlir_cpu_utils.vllm_ops import _splitmix64 as _splitmix64_t
    from helion_mlir_cpu_utils.vllm_ops import _total

    @helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1024]))
    def _screen(bits: torch.Tensor) -> torch.Tensor:
        out = torch.empty(bits.shape, dtype=torch.float32, device=bits.device)
        for t in hl.tile(bits.shape[0]):
            out[t] = _gumbel_f32(bits[t])
        return out

    @helion.kernel(
        backend="mlir",
        static_shapes=False,
        config=helion.Config(
            block_sizes=[_GUMBEL_CHUNK], pid_type="persistent_blocked"
        ),
    )
    def _gumbel_exact_kernel(
        logits: torch.Tensor,
        seeds: torch.Tensor,
        top_x: torch.Tensor,
        top_score: torch.Tensor,
        top_id: torch.Tensor,
    ) -> torch.Tensor:
        rows, vocab = logits.shape
        vocab = hl.specialize(vocab)
        hl.specialize(top_x.size(1))
        hl.specialize(top_score.size(1))
        hl.specialize(top_id.size(1))
        out = torch.empty([rows], dtype=torch.int64, device=logits.device)
        chunk = hl.register_block_size(vocab)
        for r, v in hl.tile([rows, vocab], block_size=[1, chunk]):
            x = logits[r, v].to(torch.float64)
            key = _splitmix64_t(seeds[r])[:, None]
            g = _gumbel(key, v.index[None, :].to(torch.int64))
            chunk_max = torch.amax(x, dim=-1, keepdim=True)
            score = _total(x, _relative(x, chunk_max), g)
            best, token = first_max(score, v.index[None, :], nan_wins=False)
            top_x[r, v.id] = chunk_max.squeeze(-1)
            top_score[r, v.id] = best
            top_id[r, v.id] = token.to(torch.int32)
        hl.barrier()
        for r in hl.tile(rows, block_size=1):
            chunk_x = top_x[r, :]
            row_max = torch.amax(chunk_x, dim=-1, keepdim=True)
            score = _chunk_total(chunk_x, row_max, top_score[r, :])
            _, best = first_max(score, top_id[r, :], nan_wins=False)
            out[r] = best.to(torch.int64)
        return out


def _gumbel_exact(logits, seeds):
    """The wrapper's result with the exact kernel in place of the f32
    screen: vLLM's f64 noise on every token, and the rows the fast kernel
    leaves undecided from vLLM's loop."""
    ops = _vllm_ops()
    logits, seeds = logits.contiguous(), seeds.contiguous()
    rows, vocab = logits.shape
    f64 = torch.float64
    scratch = _chunk_buffers(rows, vocab, f64, f64, torch.int32, chunk=_GUMBEL_CHUNK)
    out = _gumbel_exact_kernel(logits, seeds, *scratch)
    ops._gumbel_checked(logits, seeds)  # makes the entry
    entry = ops._PREPARED.get(("gumbel", logits.dtype, vocab))
    undecided = entry.call_rows(
        rows,
        logits,
        seeds,
        run=True,
        then=lambda _, buffers: ops._gumbel_undecided(buffers),
    )
    return ops._gumbel_resolve(logits, seeds, out, undecided)


@kernel_test
def test_gumbel_f32_screen_bound():
    """Test the f32 screen's noise is within 1e-5 of vLLM's f64 noise (the
    margin 1e-4 needs < 5e-5) over 16398 chosen bit patterns: both ends, u
    around 1/2, and points between; +inf exactly at bits 2**53 - 1."""
    m = 1 << 53
    fractions = (
        1e-12,
        1e-9,
        1e-6,
        1e-3,
        0.1,
        0.3,
        0.49,
        0.51,
        0.7,
        0.9,
        0.999,
        1 - 1e-6,
        1 - 1e-9,
        1 - 1e-12,
    )
    bits = sorted(
        {
            *range(4096),
            *range(m - 4096, m),
            *range(m // 2 - 4096, m // 2 + 4096),
            *(int(m * f) for f in fractions),
        }
    )
    assert len(bits) == 16398
    got = _screen(torch.tensor(bits)).double().tolist()
    for b, g in zip(bits, got):
        u = (b + 0.5) * 2.0**-53  # rounds as C's double
        want = math.inf if u == 1.0 else -math.log(-math.log(u))
        assert (g == want) if b == m - 1 else abs(g - want) <= 1e-5, (b, g, want)
