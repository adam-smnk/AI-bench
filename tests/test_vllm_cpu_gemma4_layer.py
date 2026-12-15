"""Tests for the kernels around attention and MLP of vLLM's
``Gemma4DecoderLayer``: ``norm_add_norm`` and ``LayerTail``.

The norms, adds and the scalar are checked to be f64's values rounded once to
bf16, the products and the GELU to be near f64's. The kernels compile, so these
tests run only with ``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import functools

import pytest
import torch
import torch.nn.functional as F
from vllm_cpu_checks import assert_native
from vllm_cpu_checks import fresh_prepared
from vllm_cpu_checks import in_threads
from vllm_cpu_checks import kernel_test

EPS = 1e-6
# (N, P): small, with an N that 64 does not divide, and Gemma 4 E4B's.
SMALL, ODD, E4B = (256, 64), (1056, 96), (2560, 256)
LAYERS = 5
CASES = [
    (*shape, rows)
    for shape, counts in (
        (SMALL, (1, 2, 5, 16, 17, 33, 100, 257)),
        (ODD, (1, 16, 40)),
        (E4B, (1, 4, 16, 33, 100, 514)),
    )
    for rows in counts
]
# The smallest and the largest of cellgemma-e4b's, and none.
SCALARS = (0.0476, 1.0, 10.4375)


def _bf16(*shape, scale=1.0):
    return (torch.randn(*shape) * scale).to(torch.bfloat16)


@functools.cache
def _weights(n, p):
    """post-feedforward norm, gate, projection, per-layer norm, next input norm."""
    torch.manual_seed(0)
    return (
        _bf16(n).abs() + 0.5,
        _bf16(p, n, scale=n**-0.5),
        _bf16(n, p, scale=p**-0.5),
        _bf16(n).abs() + 0.25,
        _bf16(n).abs() + 0.125,
    )


@functools.cache
def _tail(n, p, layer, scalar):
    from helion_mlir_cpu_utils.vllm_gemma4_layer import LayerTail

    weight, gate, projection, input_weight, _ = _weights(n, p)
    scalar = torch.tensor([scalar], dtype=torch.bfloat16)
    return LayerTail(weight, gate, projection, input_weight, scalar, layer, EPS)


def _inputs(rows, n, p, seed=1):
    torch.manual_seed(seed)
    return _bf16(rows, n), _bf16(rows, n, scale=3.0), _bf16(rows, LAYERS, p)


def _norm64(x, weight):
    x = x.double()
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS) * weight.double()


def _rounded_once(got, ref):
    """Whether bf16 ``got`` is f64 ``ref`` rounded once: the same value but for a
    few next to a tie, where f32's error decides, and those off by one."""
    want = ref.to(torch.bfloat16)
    bits = [t.view(torch.int16).int() for t in (got, want)]
    off = (bits[0] - bits[1]).abs()
    # (Next to zero a sum cancels: f32's error there is many bf16 steps.)
    off = off[want.abs() > 2**-12 * want.abs().max()]
    return int(off.max()) <= 1 and float((off != 0).double().mean()) < 2e-3


def _error(got, ref):
    return float((got.double() - ref).abs().max() / ref.abs().max())


@kernel_test
@pytest.mark.parametrize(("n", "rows"), [(n, m) for n, _, m in CASES])
def test_norm_add_norm(n, rows):
    """Test two calls (the second runs the prepared call) with new values."""
    from helion_mlir_cpu_utils.vllm_gemma4_layer import norm_add_norm

    weight, _, _, next_weight, _ = _weights(n, 64)
    for seed in range(2):
        torch.manual_seed(seed)
        x, residual = _bf16(rows, n), _bf16(rows, n, scale=3.0)
        kept = x.clone(), residual.clone()
        total, out = norm_add_norm(x, residual, weight, next_weight, EPS)
        want = _norm64(x, weight) + residual.double()
        assert _rounded_once(total, want)
        assert _rounded_once(out, _norm64(want, next_weight))
        assert torch.equal(x, kept[0])
        assert torch.equal(residual, kept[1])


@kernel_test
@pytest.mark.parametrize(("n", "p", "rows"), CASES)
def test_tail(n, p, rows):
    """Test each phase from the buffers before it, with and without the next
    layer's input norm."""
    from helion_mlir_cpu_utils import vllm_gemma4_layer as g4

    weight, gate, projection, input_weight, next_weight = _weights(n, p)
    for seed, scalar in enumerate(SCALARS):
        tail = _tail(n, p, 3, scalar)
        x, residual, inputs = _inputs(rows, n, p, seed)
        kept = [t.clone() for t in (x, residual, inputs)]
        out, next_x = tail(x, residual, inputs, next_weight)
        tiles = g4.tail_tiles(g4.tail_rows(rows), n, p)
        between = {
            name: g4._BUFFERS.get(name, rows, shape, dtype).clone()
            for name, shape, dtype in tail._shapes(tiles)
        }
        hidden, stage = between["hidden"], between["stage"].reshape(rows, n)
        total = _norm64(x, weight) + residual.double()
        assert _rounded_once(hidden, total)
        gated = F.gelu(hidden.double() @ gate.double().T, approximate="tanh")
        gated = gated * inputs[:, 3].double()
        assert _error(between["gated"], gated) < 2**-8
        projected = between["gated"].double() @ projection.double().T
        assert _error(stage, projected) < 2**-8
        scale = float(torch.tensor(scalar, dtype=torch.bfloat16))
        want = (_norm64(stage, input_weight) + total) * scale
        assert _rounded_once(out, want)
        assert _rounded_once(next_x, _norm64(want, next_weight))
        assert torch.equal(tail(x, residual, inputs), out)
        assert all(map(torch.equal, (x, residual, inputs), kept))


@kernel_test
def test_tail_reads_its_own_layer():
    """Test only the inputs of the tail's layer count, whatever the others hold."""
    n, p = SMALL
    x, residual, inputs = _inputs(7, n, p)
    for layer in (0, 2, LAYERS - 1):
        tail = _tail(n, p, layer, 1.0)
        want = tail(x, residual, inputs)
        other = torch.full_like(inputs, float("nan"))
        other[:, layer] = inputs[:, layer]
        assert torch.equal(tail(x, residual, other), want)
        other[:, layer] = inputs[:, (layer + 1) % LAYERS]
        assert not torch.equal(tail(x, residual, other), want)
        # One layer's inputs alone, as layer 0.
        own = inputs[:, layer : layer + 1].contiguous()
        assert torch.equal(_tail(n, p, 0, 1.0)(x, residual, own), want)


@kernel_test
@pytest.mark.parametrize("rows", [1, 16, 40])
def test_layer_around_the_attention(rows):
    """Test the kernels in the order of ``Gemma4DecoderLayer.forward`` from the
    attention's output to the next layer's input, against f64."""
    from helion_mlir_cpu_utils.vllm_gemma4_layer import norm_add_norm
    from helion_mlir_cpu_utils.vllm_mlp import PrepackedGatedMLP

    (n, p), inter = SMALL, 512
    weight, gate, projection, input_weight, next_weight = _weights(n, p)
    torch.manual_seed(7)
    attention_norm, mlp_norm = _bf16(n).abs() + 0.5, _bf16(n).abs() + 0.5
    gate_up = _bf16(2 * inter, n, scale=n**-0.5)
    down = _bf16(n, inter, scale=inter**-0.5)
    mlp = PrepackedGatedMLP(gate_up, down, "gelu_tanh_and_mul")
    attention, before, inputs = _inputs(rows, n, p, 8)

    total, x = norm_add_norm(attention, before, attention_norm, mlp_norm, EPS)
    out, next_x = _tail(n, p, 1, 0.0476)(mlp(x), total, inputs, next_weight)

    residual = before.double()
    h = _norm64(attention, attention_norm) + residual
    residual = h
    g, u = (_norm64(h, mlp_norm) @ gate_up.double().T).chunk(2, -1)
    h = (F.gelu(g, approximate="tanh") * u) @ down.double().T
    h = _norm64(h, weight) + residual
    g = F.gelu(h @ gate.double().T, approximate="tanh") * inputs[:, 1].double()
    h = h + _norm64(g @ projection.double().T, input_weight)
    h = h * float(torch.tensor(0.0476, dtype=torch.bfloat16))
    assert _error(out, h) < 2**-6
    assert _error(next_x, _norm64(h, next_weight)) < 2**-6


@kernel_test
def test_calls_are_native():
    """Test the kernels run as prepared native calls, for a last layer too."""
    from helion_mlir_cpu_utils import vllm_gemma4_layer as g4

    n, p = SMALL
    x, residual, inputs = _inputs(3, n, p)
    g4.norm_add_norm(x, residual, *_weights(n, p)[:1], _weights(n, p)[4], EPS)
    tail = _tail(n, p, 0, 1.0)
    for rows in (1, 3):
        args = x[:rows], residual[:rows], inputs[:rows]
        for next_weight in ((), (_weights(n, p)[4],)):
            tail(*args, *next_weight)
            entry, _ = tail._entry(g4.tail_rows(rows), LAYERS, bool(next_weight))
            assert entry.native
    assert all(entry.native for entry in g4._PREPARED.entries.values())


@kernel_test
def test_calls_from_threads():
    """Test tails of two layers from threads: they share the buffers."""
    n, p = SMALL
    x, residual, inputs = _inputs(40, n, p)
    tails = [_tail(n, p, layer, 1.0) for layer in (0, 1)]
    want = [tail(x, residual, inputs) for tail in tails]

    def work(i):
        for _ in range(20):
            assert torch.equal(tails[i % 2](x, residual, inputs), want[i % 2])

    in_threads(work, [(i,) for i in range(8)])


@kernel_test
def test_strided_and_empty_arguments():
    """Test strided tensors are copied and no rows give empty results."""
    from helion_mlir_cpu_utils.vllm_gemma4_layer import norm_add_norm

    n, p = SMALL
    tail = _tail(n, p, 2, 1.0)
    x, residual, inputs = _inputs(6, n, p)
    wide = torch.stack((x, x), -1).flatten(1)[:, ::2]
    assert torch.equal(tail(wide, residual, inputs), tail(x, residual, inputs))
    assert tail(x[:0], residual[:0], inputs[:0]).shape == (0, n)
    weight = _weights(n, p)[0]
    for got in norm_add_norm(x[:0], residual[:0], weight, weight, EPS):
        assert got.shape == (0, n)


@kernel_test
def test_refusals():
    """Test shapes and dtypes that the kernels do not take."""
    from helion_mlir_cpu_utils.vllm_gemma4_layer import LayerTail
    from helion_mlir_cpu_utils.vllm_gemma4_layer import norm_add_norm

    n, p = SMALL
    weight, gate, projection, input_weight, _ = _weights(n, p)
    x, residual, inputs = _inputs(3, n, p)
    tail = _tail(n, p, 2, 1.0)
    for args in (
        (x.float(), residual, inputs),
        (x, residual[:2], inputs),
        (x, residual, inputs[:, :2]),  # no layer 2
        (x, residual, inputs[:, :, :32]),
        (x, residual, inputs[:, 2]),  # a slice of one layer
        (x, residual, None),  # never skipped
        (x, residual, inputs, weight[:32]),
    ):
        with pytest.raises(ValueError, match="LayerTail"):
            tail(*args)
    with pytest.raises(ValueError, match="norm_add_norm"):
        norm_add_norm(x, residual, weight, weight.float(), EPS)
    scalar = torch.ones(1, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="LayerTail"):
        LayerTail(weight, gate[:-1], projection, input_weight, scalar, 0, EPS)


@pytest.mark.parametrize("threads", ["1", "32", "48", "64"])
@pytest.mark.parametrize(("n", "p"), [SMALL, ODD, E4B])
def test_tail_tiles(monkeypatch, n, p, threads):
    """Test pieces and chunks divide their dims, with two chunks of K at least."""
    monkeypatch.setenv("OMP_NUM_THREADS", threads)
    from helion_mlir_cpu_utils.vllm_gemma4_layer import tail_rows
    from helion_mlir_cpu_utils.vllm_gemma4_layer import tail_tiles

    for rows in (1, 2, 16, 33, 100, 514, 2056):
        tiles = tail_tiles(tail_rows(rows), n, p)
        piece = n // 2 // tiles.splits
        assert piece * tiles.splits == n // 2
        assert piece % tiles.k_chunk == 0
        assert piece // tiles.k_chunk >= 2
        assert p // 2 % tiles.out_k_chunk == 0
        assert p // 2 // tiles.out_k_chunk >= 2
        assert tiles.k_chunk % 16 == tiles.out_k_chunk % 16 == 0


# Sixteen row counts compile, on Helion's Python path too.
@pytest.mark.timeout(600)
@kernel_test
@pytest.mark.parametrize("mode", ["native calls off", "compiled under the profiler"])
def test_python_paths_and_profiled_compiles(monkeypatch, mode):
    """Test every few-row form of both kernels compiles and gives the native
    calls' bits when native calls are off (a refused call takes this path) and
    when it compiles while the PyTorch profiler runs."""
    from helion_mlir_backend._compiler import native

    from helion_mlir_cpu_utils import vllm_gemma4_layer as g4
    from helion_mlir_cpu_utils.vllm_gemma4_layer import LayerTail
    from helion_mlir_cpu_utils.vllm_gemma4_layer import norm_add_norm

    n, p = SMALL
    weight, gate, projection, input_weight, next_weight = _weights(n, p)
    scalar = torch.tensor([0.5], dtype=torch.bfloat16)
    x, residual, inputs = _inputs(17, n, p, seed=8)

    def run(tail):
        return {
            rows: (
                norm_add_norm(x[:rows], residual[:rows], weight, next_weight, EPS),
                tail(x[:rows], residual[:rows], inputs[:rows], next_weight),
                tail(x[:rows], residual[:rows], inputs[:rows]),
            )
            for rows in range(2, 18)
        }

    expected = run(LayerTail(weight, gate, projection, input_weight, scalar, 2, EPS))
    fresh_prepared(monkeypatch, g4)
    tail = LayerTail(weight, gate, projection, input_weight, scalar, 2, EPS)
    if mode == "native calls off":
        native.set_native_call(False)
        try:
            got = run(tail)
        finally:
            native.set_native_call(True)
    else:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]):
            got = run(tail)
    for rows, outs in expected.items():
        flat = [t for out in outs for t in (out if isinstance(out, tuple) else (out,))]
        new = [
            t for out in got[rows] for t in (out if isinstance(out, tuple) else (out,))
        ]
        assert all(torch.equal(a, b) for a, b in zip(flat, new, strict=True)), rows


@kernel_test
@pytest.mark.parametrize("rows", [1, 3, 16, 100])
def test_model_calls_run_natively(rows):
    """Test calls with a model's tensors run natively after the first: norm +
    add + norm, and the tail with and without the next layer's norm (whose
    stand-ins must have the priming run's shapes)."""
    from helion_mlir_cpu_utils import vllm_gemma4_layer as g4
    from helion_mlir_cpu_utils.vllm_gemma4_layer import norm_add_norm

    n, p = E4B
    weight, _, _, _, next_weight = _weights(n, p)
    tail = _tail(n, p, 3, 1.0)

    def calls(seed):
        x, residual, inputs = _inputs(rows, n, p, seed)
        norm_add_norm(x, residual, weight, next_weight, EPS)
        tail(x, residual, inputs, next_weight)
        tail(x, residual, inputs)

    calls(20)  # (compiles and primes)
    assert_native(g4._PREPARED, lambda: calls(21), 3)


@kernel_test
def test_teardown_frees_the_buffers():
    """Test an engine's teardown frees the tails' buffers, and a later call
    gives the same bits."""
    from helion_mlir_cpu_utils import vllm_gemma4_layer as g4
    from helion_mlir_cpu_utils.vllm_paged_attention import clear_fast_paths

    n, p = SMALL
    tail = _tail(n, p, 1, 1.0)
    x, residual, inputs = _inputs(5, n, p, seed=40)
    before = tail(x, residual, inputs)
    assert g4._BUFFERS._flat
    clear_fast_paths()
    assert not g4._BUFFERS._flat
    assert torch.equal(tail(x, residual, inputs), before)
