"""Tests for ``PrepackedGatedMLP``, the gated MLP (gate_up, activation and
down projection) of vLLM's ``LlamaMLP`` as one kernel.

Checked against f64, and against the separate kernels (``PrepackedLinear``,
``silu_and_mul``, ``PrepackedLinear``), which round gate and up to bf16 before
the activation. The kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import functools
import importlib

import pytest
import torch
from vllm_cpu_checks import assert_native
from vllm_cpu_checks import assert_parallel
from vllm_cpu_checks import fresh_prepared
from vllm_cpu_checks import in_threads
from vllm_cpu_checks import kernel_test

# (I, K, N): small, Llama-3.2-1B's, an I that 64 does not divide with an odd
# number of K chunks, and the smallest.
SHAPES = [(512, 256, 256), (8192, 2048, 2048), (2848, 96, 1056), (64, 64, 32)]
# Single tiles, a rest of one row, staged rows, partial tiles of many rows.
ROWS = [1, 2, 7, 15, 16, 17, 31, 32, 33, 64, 100, 256, 257, 514]
CASES = [
    (*shape, rows)
    for shape in SHAPES
    for rows in (ROWS if shape[0] < 8192 else [1, 5, 16, 100, 514, 1100])
]


@functools.cache
def _case(inter, k, n):
    from helion_mlir_cpu_utils.vllm_mlp import PrepackedGatedMLP

    torch.manual_seed(0)
    gate_up = (torch.randn(2 * inter, k) * k**-0.5).to(torch.bfloat16)
    down = (torch.randn(n, inter) * inter**-0.5).to(torch.bfloat16)
    return gate_up, down, PrepackedGatedMLP(gate_up, down)


@functools.cache
def _separate(inter, k, n):
    from helion_mlir_cpu_utils import PrepackedLinear

    gate_up, down, _ = _case(inter, k, n)
    return PrepackedLinear(gate_up), PrepackedLinear(down)


def _f64(gate_up, down, x):
    gate, up = (x.double() @ gate_up.double().T).chunk(2, -1)
    return (torch.nn.functional.silu(gate) * up) @ down.double().T


def _error(got, ref):
    return float((got.double() - ref).abs().max() / ref.abs().max())


@kernel_test
@pytest.mark.parametrize(("inter", "k", "n", "rows"), CASES)
def test_against_f64_and_the_separate_kernels(inter, k, n, rows):
    """Test two calls (the second runs the prepared call) with new values: near
    f64, and no less accurate than the separate kernels."""
    from helion_mlir_cpu_utils.vllm_ops import activation

    gate_up, down, mlp = _case(inter, k, n)
    gate_up_linear, down_linear = _separate(inter, k, n)
    for seed in range(2):
        torch.manual_seed(seed)
        x = torch.randn(rows, k, dtype=torch.bfloat16)
        ref = _f64(gate_up, down, x)
        got = mlp(x)
        assert got.shape == (rows, n)
        assert got.dtype == torch.bfloat16
        h = torch.empty(rows, inter, dtype=torch.bfloat16)
        activation("silu_and_mul", h, gate_up_linear(x))
        separate = _error(down_linear(h), ref)
        assert _error(got, ref) <= max(1.25 * separate, 2**-8)


@pytest.mark.parametrize("threads", ["1", "32", "48", "64"])
@pytest.mark.parametrize(
    ("inter", "k", "n"),
    [
        (14336, 4096, 4096),
        (8192, 2048, 2048),
        (8192, 3072, 3072),
        (12288, 4096, 4096),
        (2848, 96, 1056),
        (64, 64, 32),
    ],
)
def test_tiles_divide_the_sizes(monkeypatch, inter, k, n, threads):
    """Test the tiles of every bucket: panels and chunks that divide their
    dims (a partial tile of panels loses AMX), at least two K chunks where a
    tile has one panel, and gate/up tiles that finish about as soon as the
    narrowest."""
    monkeypatch.setenv("OMP_NUM_THREADS", threads)
    from helion_mlir_cpu_utils.vllm_mlp import mlp_tiles
    from helion_mlir_cpu_utils.vllm_mlp import tiled_rows

    for rows in (1, 5, 16, 31, 32, 200, 256, 257, 514, 1024, 2056, 4000):
        tall = tiled_rows(rows)
        tiles = mlp_tiles(tall, k, inter, n)
        assert tall >= rows
        assert inter % (32 * tiles.panels) == 0
        assert n % ((64 if n % 64 == 0 else 32) * tiles.out_panels) == 0
        assert k // 2 % tiles.k_chunk == 0
        assert inter // 2 % tiles.i_chunk == 0
        assert tiles.k_chunk % 16 == 0
        assert tiles.i_chunk % 16 == 0
        assert k // 2 // tiles.k_chunk >= 2
        assert inter // 2 // tiles.i_chunk >= 2
        assert rows < 256 or tiles.tile_m % 32 == tiles.out_tile_m % 32 == 0
        team = int(threads)
        busiest = -(-(inter // 32 // tiles.panels) // team) * tiles.panels
        assert 8 * busiest <= 9 * -(-(inter // 32) // team)


@kernel_test
def test_rows_agree_with_whole_batches():
    """Test each row's result does not depend on the rows computed with it,
    within rounding, and that earlier calls leave nothing behind in the
    shared activation buffer."""
    gate_up, down, mlp = _case(512, 256, 256)
    torch.manual_seed(3)
    x = torch.randn(300, 256, dtype=torch.bfloat16)
    ref = _f64(gate_up, down, x)
    for rows in (300, 5, 40, 1, 16):
        assert _error(mlp(x[:rows]), ref[:rows]) < 2**-7


@kernel_test
def test_strided_and_empty_x():
    """Test a strided x is copied and no rows give an empty result."""
    gate_up, down, mlp = _case(512, 256, 256)
    torch.manual_seed(4)
    wide = torch.randn(9, 512, dtype=torch.bfloat16)
    x = wide[:, ::2]
    assert torch.equal(mlp(x), mlp(x.contiguous()))
    assert mlp(x[:0]).shape == (0, 256)


@kernel_test
def test_calls_from_threads():
    """Test calls of two MLPs from threads: they share the activation buffer."""
    gate_up, down, mlp = _case(512, 256, 256)
    other = type(mlp)(-gate_up, down)
    torch.manual_seed(5)
    x = torch.randn(48, 256, dtype=torch.bfloat16)
    want = [mlp(x), other(x)]

    def work(i):
        for _ in range(20):
            assert torch.equal([mlp, other][i % 2](x), want[i % 2])

    in_threads(work, [(i,) for i in range(8)])


@kernel_test
def test_refusals():
    """Test shapes and dtypes that the kernel does not take."""
    from helion_mlir_cpu_utils.vllm_mlp import PrepackedGatedMLP

    gate_up, down, mlp = _case(512, 256, 256)
    for x in (
        torch.zeros(3, 128, dtype=torch.bfloat16),
        torch.zeros(3, 256),
        torch.zeros(1, 3, 256, dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError, match="x must be"):
            mlp(x)
    with pytest.raises(ValueError, match="gate_up"):
        PrepackedGatedMLP(gate_up[:-2], down)


@kernel_test
def test_large_inputs_are_held():
    """Test the memory of a large x is kept from reuse after the call, as
    :class:`PrepackedLinear` keeps its inputs', and a small one's is not."""
    from helion_mlir_cpu_utils.linear import _HELD_INPUTS

    _, _, mlp = _case(512, 256, 256)
    for rows, held in ((-(-_HELD_INPUTS.min_bytes // 512), True), (8, False)):
        x = torch.zeros(rows, 256, dtype=torch.bfloat16)
        mlp(x)
        assert (x.untyped_storage()._cdata in _HELD_INPUTS._held) is held


@kernel_test
def test_teardown_frees_the_buffers():
    """Test an engine's teardown frees the buffers the MLPs share, and a later
    call gives the same bits."""
    from helion_mlir_cpu_utils import vllm_mlp
    from helion_mlir_cpu_utils.vllm_paged_attention import clear_fast_paths

    h = _case(*SHAPES[0])[2]
    x = torch.randn(100, SHAPES[0][1]).to(torch.bfloat16)  # partial tiles
    before = h(x)
    buffers = (vllm_mlp._HS, vllm_mlp._STAGE)
    assert all(b._flat is not None for b in buffers)
    clear_fast_paths()
    assert all(b._flat is None and not b._views for b in buffers)
    assert torch.equal(h(x), before)


@kernel_test
@pytest.mark.parametrize("rows", [1, 16, 100, 514])
@pytest.mark.parametrize("shape", SHAPES[:3])
def test_phases_run_in_parallel_on_amx(shape, rows):
    """Test both phases run in parallel with all three products on AMX: otherwise
    the values agree within rounding, only many times slower."""
    from test_helion_mlir_cpu_models import _amx_contractions

    from helion_mlir_cpu_utils import vllm_mlp
    from helion_mlir_cpu_utils.vllm_ops import ACTIVATIONS
    from helion_mlir_cpu_utils.vllm_prepared import PRIME_ROWS

    inter, k, n = shape
    weights = _case(*shape)[2].weights
    tiles = vllm_mlp.mlp_tiles(vllm_mlp.tiled_rows(rows), k, inter, n)
    args = (
        torch.zeros(PRIME_ROWS, k // 2, 2, dtype=torch.bfloat16),
        torch.zeros(PRIME_ROWS, inter // 32, 16, 2, dtype=torch.bfloat16),
        weights.gate,
        weights.up,
        weights.down,
        ACTIVATIONS["silu_and_mul"],
    )
    kernel = vllm_mlp._kernel(tiles)
    assert_parallel(kernel, args, 2)
    on_amx, left = _amx_contractions(kernel, args)
    assert left == 0
    assert on_amx >= 3


# Sixteen row counts compile, on Helion's Python path too.
@pytest.mark.timeout(600)
@kernel_test
@pytest.mark.parametrize("mode", ["native calls off", "compiled under the profiler"])
def test_python_paths_and_profiled_compiles(monkeypatch, mode):
    """Test every few-row form compiles and gives the native call's bits when the
    native calls are off (a refused call takes this path) and when it compiles
    while the PyTorch profiler runs."""
    from helion_mlir_backend._compiler import native

    from helion_mlir_cpu_utils import vllm_mlp
    from helion_mlir_cpu_utils.vllm_mlp import PrepackedGatedMLP

    gate_up, down, mlp = _case(512, 256, 256)
    torch.manual_seed(6)
    x = torch.randn(17, 256, dtype=torch.bfloat16)
    expected = {rows: mlp(x[:rows]) for rows in range(2, 18)}
    fresh_prepared(monkeypatch, vllm_mlp)
    fresh = PrepackedGatedMLP(gate_up, down)
    if mode == "native calls off":
        native.set_native_call(False)
        try:
            got = {rows: fresh(x[:rows]) for rows in expected}
        finally:
            native.set_native_call(True)
    else:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]):
            got = {rows: fresh(x[:rows]) for rows in expected}
    for rows, out in expected.items():
        assert torch.equal(got[rows], out), rows


@kernel_test
@pytest.mark.parametrize("rows", [1, 3, 16, 40, 100, 514])
def test_model_calls_run_natively(rows):
    """Test calls with Llama-3.2-1B's sizes run natively after the first, at
    staged and unstaged row counts (a large x is staged by a kernel of its own)."""
    from helion_mlir_cpu_utils import vllm_mlp

    mlp = _case(8192, 2048, 2048)[2]
    torch.manual_seed(rows)
    x = torch.randn(rows, 2048, dtype=torch.bfloat16)
    staged = vllm_mlp.run_rows(rows) != rows
    copies = staged and 2 * x.numel() > vllm_mlp._THREAD_STAGE_BYTES
    mlp(x)  # (compiles and primes)
    assert_native(vllm_mlp._PREPARED, lambda: mlp(x + 1), 1 + copies)


@kernel_test
@pytest.mark.parametrize("rows", [1, 16, 100, 514])
def test_gelu_at_sizes_of_fewer_output_panels_than_threads(rows):
    """Test tanh GELU and down's row tiles at cellgemma-e4b's sizes."""
    from helion_mlir_cpu_utils.vllm_mlp import PrepackedGatedMLP

    inter, k, n = 10240, 2560, 2560
    gate_up, down, _ = _case(inter, k, n)
    mlp = PrepackedGatedMLP(gate_up, down, "gelu_tanh_and_mul")
    torch.manual_seed(1)
    x = torch.randn(rows, k, dtype=torch.bfloat16)
    gate, up = (x.double() @ gate_up.double().T).chunk(2, -1)
    gelu = torch.nn.functional.gelu(gate, approximate="tanh")
    assert _error(mlp(x), (gelu * up) @ down.double().T) <= 2**-8


# (K, I, N) of Llama-3.1-8B and Qwen3-8B, and their tiles on 64 threads.
_FIXED_TILES = {
    (4096, 14336, 4096): {
        1: (1, 16, 256, 1, 16, 1024),
        4: (1, 4, 256, 1, 4, 1024),
        100: (1, 128, 128, 1, 128, 128),
        512: (7, 192, 256, 2, 256, 512),
        2048: (7, 192, 256, 2, 256, 512),
        2056: (7, 192, 256, 2, 352, 512),
    },
    (4096, 12288, 4096): {
        1: (1, 16, 256, 1, 16, 1024),
        100: (1, 128, 128, 1, 128, 128),
        512: (6, 192, 256, 2, 256, 512),
        2056: (6, 192, 256, 2, 352, 512),
    },
}


@pytest.mark.parametrize(("sizes", "tiles"), _FIXED_TILES.items())
def test_tiles_of_models_with_a_panel_per_thread(monkeypatch, sizes, tiles):
    """Test the rules for fewer panels than threads leave these models' alone,
    on cores with 2 MiB of L2 each, whatever this machine has."""
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    monkeypatch.setattr(matmul_mod, "_L2_BYTES", 2 << 20)
    from helion_mlir_cpu_utils.vllm_mlp import mlp_tiles
    from helion_mlir_cpu_utils.vllm_mlp import tiled_rows

    for rows, want in tiles.items():
        assert mlp_tiles(tiled_rows(rows), *sizes) == want


def test_tiles_follow_the_l2_size(monkeypatch):
    """Test the down tiles depend on the L2 size, so the test above has to fix
    it: with 4 MiB, Qwen3-8B's down phase takes other tiles."""
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    monkeypatch.setattr(matmul_mod, "_L2_BYTES", 4 << 20)
    from helion_mlir_cpu_utils.vllm_mlp import mlp_tiles
    from helion_mlir_cpu_utils.vllm_mlp import tiled_rows

    sizes = (4096, 12288, 4096)
    assert mlp_tiles(tiled_rows(512), *sizes) != _FIXED_TILES[sizes][512]


def test_down_splits_rows_of_few_panels(monkeypatch):
    """Test 40 panels (N = 2560) keep 64 threads about evenly busy."""
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    from helion_mlir_cpu_utils.vllm_mlp import mlp_tiles
    from helion_mlir_cpu_utils.vllm_mlp import run_rows
    from helion_mlir_cpu_utils.vllm_mlp import tiled_rows

    for rows in (100, 200, 256, 512, 514, 1500, 2048, 2056):
        height = mlp_tiles(tiled_rows(rows), 2560, 10240, 2560).out_tile_m
        tiles = 40 * -(-run_rows(rows) // height)
        assert -(-tiles // 64) * height * 64 <= 1.35 * 40 * run_rows(rows)


_ROWS_AT_THE_END = r"""
import ctypes, mmap
import torch
from helion_mlir_cpu_utils import PrepackedLinear

libc = ctypes.CDLL(None)
libc.mprotect.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
page, guard, kept = mmap.PAGESIZE, 64 << 20, []


def at_the_end(t):
    # t's copy, ending right before inaccessible pages: a read past it faults.
    size = t.numel() * t.element_size()
    total = -(-size // page) * page + guard
    buf = mmap.mmap(-1, total)
    base = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    assert libc.mprotect(base + total - guard, guard, 0) == 0  # PROT_NONE
    x = torch.frombuffer(buf, dtype=torch.uint8, count=size, offset=total - guard - size)
    x = x.view(t.dtype).view(t.shape)
    x.copy_(t)
    kept.append(buf)
    return x


inter, n, rows = 8192, 2048, 100
g = torch.Generator().manual_seed(0)
down = (torch.randn(n, inter, generator=g) * inter**-0.5).bfloat16()
bias = torch.randn(n, generator=g).bfloat16()
linear = PrepackedLinear(down)
for b in (None, bias):
    for _ in range(2):  # the checked path, then the prepared one
        h = torch.randn(rows, inter, generator=g).bfloat16()
        out = linear(at_the_end(h), b)
        assert torch.equal(out, linear(h.clone(), b))
        ref = h.double() @ down.double().T + (0 if b is None else b.double())
        assert (out.double() - ref).abs().max() / ref.abs().max() < 2**-7
print("rows at the end ok")
"""


@kernel_test
@pytest.mark.timeout(900)
def test_down_linear_reads_no_row_past_its_input():
    """The separate down linear of the MLP's (8192, 2048, 2048) case at 100
    rows on 16 threads, with its input right before inaccessible pages: the
    edge row tile once read rows past the input and crashed the process, so
    the check runs in a child process."""
    import os
    import subprocess
    import sys

    env = dict(
        os.environ,
        OMP_NUM_THREADS="16",
        PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
    )
    done = subprocess.run(
        [sys.executable, "-c", _ROWS_AT_THE_END],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert done.returncode == 0 and "rows at the end ok" in done.stdout, (
        done.returncode,
        done.stderr[-2000:],
    )
