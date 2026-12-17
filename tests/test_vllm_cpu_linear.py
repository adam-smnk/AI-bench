"""Tests for the bf16 linear op of the vllm_cpu suite: ``PrepackedLinear``, the
form of vLLM's ``create_onednn_mm`` handle and ``onednn_mm`` op.

Every bf16 case of vLLM's ``tests/kernels/test_onednn.py`` is checked against
f64 with that test's tolerance (``assert_close``'s bf16 defaults), and so are
the paths around it: rows short of a register tile, an odd K, a ragged N, a
bias changed between calls, the row buckets (one compile serves a bucket's row
counts), calls without native calls. The kernels compile, so these tests run
only with ``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import functools
import importlib
import os
import subprocess
import sys
import textwrap
import threading

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from vllm_cpu_checks import assert_close_max
from vllm_cpu_checks import in_threads
from vllm_cpu_checks import kernel_test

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
@pytest.mark.parametrize(("n", "k"), [(4096, 256), (1001, 15)])
def test_bf16_weight_kept_only_packed(n, k):
    """Test a bf16 weight is kept as packs only (no copy), every pack equal to
    packing the original at its width (later widths repacked from a pack),
    and the unpacked weight equal to the original; ragged N and odd K too."""
    from helion_mlir_cpu_utils import PrepackedLinear

    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    weight = _bf16(n, k, seed=12)
    handle = PrepackedLinear(weight)
    assert handle._source is None and len(handle._packed) == 1
    for rows in (1, 300, 1024):
        _check(handle, _bf16(rows, k, seed=rows), weight, None)
    used = {t.panel for t in handle._tiles.values()}
    assert set(handle._packed) == used
    for panel, packed in handle._packed.items():
        assert torch.equal(packed, linear_mod._pack_weight(weight, 1, panel))
    assert torch.equal(handle.unpacked_weight(), weight)
    assert not hasattr(handle, "weight")


@kernel_test
def test_large_inputs_are_kept_from_reuse(monkeypatch):
    """Test a large input's memory outlives the caller's tensor until later
    inputs exceed the limit, the oldest going first, or an engine's teardown; a
    repeated input counts once, and small or oversized inputs are not kept."""
    from helion_mlir_cpu_utils import PrepackedLinear
    from helion_mlir_cpu_utils.vllm_paged_attention import clear_fast_paths

    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    size = 300 * 256 * 2  # bytes of the inputs kept below
    kept = linear_mod._HeldInputs(min_bytes=size, max_bytes=2 * size)
    monkeypatch.setattr(linear_mod, "_HELD_INPUTS", kept)
    weight = _bf16(512, 256, seed=16)
    handle = PrepackedLinear(weight)

    def run(rows, seed, repeat=1):
        x = _bf16(rows, 256, seed=seed).requires_grad_()
        for _ in range(repeat):
            _check(handle, x.detach(), weight, None)
        return StorageWeakRef(x.untyped_storage())

    first, second = run(300, 17, repeat=3), run(300, 18)
    small, oversized = run(299, 19), run(700, 20)
    assert not first.expired()
    assert not second.expired()
    assert small.expired()
    assert oversized.expired()
    assert kept._bytes == 2 * size
    third = run(300, 21)
    assert first.expired()
    assert not second.expired()
    assert not third.expired()
    clear_fast_paths()
    assert second.expired()
    assert third.expired()
    assert kept._bytes == 0


@kernel_test
def test_unused_construction_pack_is_dropped(monkeypatch):
    """Test the construction's pack (64 columns here) goes when the first
    call's bucket takes another width (128; N too small for one width), and
    comes back repacked from that one for a later call of its width."""
    from helion_mlir_cpu_utils import PrepackedLinear

    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    monkeypatch.setattr(linear_mod, "even_panel", lambda *_: None)
    monkeypatch.setattr(linear_mod, "vnni_panel", lambda m, *_: 64 if m < 32 else 128)
    weight = _bf16(512, 128, seed=13)
    handle = PrepackedLinear(weight)
    assert list(handle._packed) == [64]
    _check(handle, _bf16(300, 128, seed=14), weight, None)
    assert list(handle._packed) == [128]
    _check(handle, _bf16(3, 128, seed=15), weight, None)
    assert sorted(handle._packed) == [64, 128]
    for panel, packed in handle._packed.items():
        assert torch.equal(packed, linear_mod._pack_weight(weight, 1, panel))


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
    (direct,) = handle._direct.values()
    assert direct[0] is contiguous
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


# (m, n, k, panel on 64 threads): few rows whose default panel would leave
# threads idle (2048 columns of 64 give 32 tiles) or split a panel's rows
# (128 rows on 128-column panels) take the widest panel of one tile of all
# rows per thread; with too few columns for that, the narrowest panel, whose
# tiles keep all rows where its panels give a quarter of the threads a tile.
WHOLE_ROW_PANELS = [
    (1, 2048, 16384, 32),
    (16, 2304, 2048, 32),
    (128, 2048, 2048, 32),
    (128, 4096, 2304, 64),
    (16, 896, 4864, 32),
    (1, 128, 2048, 32),
    (128, 896, 4864, 32),
]
# Few rows already one whole-row tile per thread, a single tile, rows split
# over too few columns, or enough rows to share panels: as before.
KEPT_PANELS = [
    (1, 16384, 4096, 64),
    (128, 151936, 896, 64),
    (1, 64, 2048, 64),
    (128, 128, 2048, 64),
    (2048, 3072, 2048, 256),
]


@pytest.mark.parametrize(("m", "n", "k", "panel"), WHOLE_ROW_PANELS + KEPT_PANELS)
def test_few_row_panel_choice(monkeypatch, m, n, k, panel):
    """Test vnni_panel's choice for few rows on 64 threads (no kernels run)."""
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    monkeypatch.setattr(matmul_mod, "omp_threads", lambda: 64)
    assert matmul_mod.vnni_panel(m, n, k) == panel


@kernel_test
@pytest.mark.parametrize("m", [1, 16, 128])
def test_narrow_panel_against_f64(m):
    """Test a weight packed in 32-column panels (whole-row panels' narrowest)
    with a bias, for one row (staged), a tile of its rows and whole tiles."""
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    weight, bias = _bf16(320, 256, seed=40), _bf16(320, seed=41)
    b4 = matmul_mod.pack_b_vnni_t(weight, 32)
    x = _bf16(m, 256, seed=42)
    call = matmul_mod.prepacked_b_call(x, b4, 320, bias)
    for _ in range(2):
        got = call(x)
        ref = x.double() @ weight.double().T + bias.double()
        torch.testing.assert_close(got.double(), ref, atol=ATOL, rtol=RTOL)
        x = _bf16(m, 256, seed=43)


# (threads, n, panel): the widest panel up to 128 columns that the threads
# share evenly without padding n: one panel per thread (96 columns), several
# (448 columns per thread), the nearest to even where no panel is (7168 columns,
# 128256), and none for fewer than 32 columns per thread.
EVEN_PANELS = [
    (64, 4096, 64),
    (64, 6144, 96),
    (64, 10240, 32),
    (64, 16384, 128),
    (64, 28672, 64),
    (64, 5120, 32),
    (64, 7168, 64),
    (64, 2048, 32),
    (64, 128256, 128),
    (64, 1024, None),
    (32, 3072, 96),
    (32, 4096, 128),
    (32, 1024, 32),
    (1, 96, 96),
    (4, 200, 64),
]


@pytest.mark.parametrize(("threads", "n", "panel"), EVEN_PANELS)
def test_even_panel(threads, n, panel):
    """Test even_panel's choice (no kernels run)."""
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    assert matmul_mod.even_panel(n, threads) == panel


@kernel_test
@pytest.mark.parametrize("k", [256, 320])
def test_one_pack_for_all_rows(monkeypatch, k):
    """Test PrepackedLinear on the one 96-column pack that 4 threads share
    evenly for 384 columns, from one row to rows of several tiles, against
    the same weight on 32-column panels, bit for bit, and against f64, with a
    bias. K 320 has a padded tail chunk."""
    from helion_mlir_cpu_utils import PrepackedLinear

    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    monkeypatch.setattr(matmul_mod, "omp_threads", lambda: 4)
    w, b = _bf16(384, k, seed=60), _bf16(384, seed=61)
    h = PrepackedLinear(w)
    monkeypatch.setattr(linear_mod, "even_panel", lambda *_: 32)
    narrow = PrepackedLinear(w)
    for m in (1, 5, 16, 40, 100, 300, 514):
        monkeypatch.setattr(linear_mod, "even_panel", lambda *_: 96)
        x = _bf16(m, k, seed=62 + m)
        got = h(x, b)
        assert list(h._packed) == [96]
        monkeypatch.setattr(linear_mod, "even_panel", lambda *_: 32)
        assert torch.equal(got, narrow(x, b))
        ref = x.double() @ w.double().T + b.double()
        torch.testing.assert_close(got.double(), ref, atol=ATOL, rtol=RTOL)


# (m, panels, panel, tile rows on 64 threads). Changed: a tile that leaves rest
# rows (416 of 2048 rows over 12 panels) or a mostly idle last round (76 tiles
# of 1024 rows) takes the dividing tile that finishes first.
BALANCED_TILE_ROWS = [(2048, 12, 256, 128), (2048, 38, 256, 256), (2048, 144, 128, 512)]
# Kept: rows of whole register tiles with no dividing tile of 128 rows or more
# within the accumulator limit (1184 = 32 x 37), tiles already one even round
# or close to even rounds, rows not of whole register tiles, a few-row tile,
# few rows on panels too few to keep them whole (14 of 64 columns). Changed:
# few rows on 28 panels stay whole.
KEPT_TILE_ROWS = [
    (1184, 64, 256, 1024),
    (2144, 1, 128, 64),
    (2048, 8, 256, 256),
    (2048, 594, 256, 1024),
    (1000, 12, 256, 224),
    (16, 64, 64, 32),
    (128, 64, 32, 128),
    (128, 14, 64, 32),
    (128, 28, 32, 128),
]


@pytest.mark.parametrize(
    ("m", "panels", "panel", "rows"), BALANCED_TILE_ROWS + KEPT_TILE_ROWS
)
def test_prepacked_tile_rows(monkeypatch, m, panels, panel, rows):
    """Test the rows of a prepacked VNNI tile on 64 threads (no kernels run)."""
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    monkeypatch.setattr(matmul_mod, "omp_threads", lambda: 64)
    assert matmul_mod._prepacked_tile_m(m, panels, panel) == rows


@kernel_test
def test_balanced_tile_rows_against_f64(monkeypatch):
    """Test a GEMM whose default tile left rest rows, run as one kernel of
    dividing tiles (12 panels of 256 columns, 2048 rows, on 64 threads' tile
    rule), with a bias, against f64."""
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    monkeypatch.setattr(matmul_mod, "omp_threads", lambda: 64)
    weight, bias = _bf16(3072, 256, seed=44), _bf16(3072, seed=45)
    b4 = matmul_mod.pack_b_vnni_t(weight, 256)
    x = _bf16(2048, 256, seed=46)
    got = matmul_mod.matmul_prepacked_b(x, b4, 3072, bias)
    ref = x.double() @ weight.double().T + bias.double()
    torch.testing.assert_close(got.double(), ref, atol=ATOL, rtol=RTOL)


@kernel_test
def test_rows_without_a_dividing_tile_against_f64(monkeypatch):
    """Test 1184 rows (32 x 37: no dividing tile of 128 to 1024 rows) on
    256-column panels on 64 threads' tile rule, with a bias, against f64:
    the tile choice keeps its tile and the rest rows run after the bulk."""
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    monkeypatch.setattr(matmul_mod, "omp_threads", lambda: 64)
    weight, bias = _bf16(16384, 256, seed=47), _bf16(16384, seed=48)
    b4 = matmul_mod.pack_b_vnni_t(weight, 256)
    x = _bf16(1184, 256, seed=49)
    got = matmul_mod.matmul_prepacked_b(x, b4, 16384, bias)
    ref = x.double() @ weight.double().T + bias.double()
    torch.testing.assert_close(got.double(), ref, atol=ATOL, rtol=RTOL)


# Row buckets: one compile serves every row count of a bucket (runtime rows).
def _w(n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, k, generator=g) / k**0.5).to(torch.bfloat16)


def _ref(x, w, bias=None):
    out = x.double() @ w.double().T
    return out if bias is None else out + bias.double()


def _static(handle, x, bias=None):
    """The static GEMM (matmul_prepacked_b, per row count) on the packed
    weight of x's bucket: a runtime-rows call equals it bit for bit (the same
    K chunks per row, the same rounding)."""
    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    from helion_mlir_cpu_utils.matmul import matmul_prepacked_b

    tiles = handle._tiles[linear_mod.tile_rows(int(x.shape[0]))]
    return matmul_prepacked_b(x.contiguous(), tiles.packed, handle.n, bias)


ROWS = (1, 2, 3, 7, 16, 17, 31, 32, 33, 64, 83, 257)


@kernel_test
@pytest.mark.parametrize("n,k", [(256, 128), (96, 64), (1001, 15), (40, 62)])
def test_any_rows(n, k):
    """Whole and ragged N, even and odd K, rows across and inside buckets."""
    from helion_mlir_cpu_utils import PrepackedLinear

    w = _w(n, k, seed=n + k)
    h = PrepackedLinear(w)
    for rows in ROWS:
        x = _w(rows, k, seed=rows)
        out = h(x)
        assert out.shape == (rows, n) and out.dtype == torch.bfloat16
        assert_close_max(out, _ref(x, w), 1e-2)
        assert torch.equal(out, _static(h, x))


@kernel_test
def test_one_compile_serves_a_bucket():
    from helion_mlir_backend._compiler.mlir import driver

    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    from helion_mlir_cpu_utils import PrepackedLinear

    h = PrepackedLinear(_w(256, 128))
    h(_w(40, 128))  # the bucket of 33 to 64 rows: compiles
    count = [0]
    original = driver.compile_kernel

    def counted(*a, **kw):
        count[0] += 1
        return original(*a, **kw)

    driver.compile_kernel = counted
    top = linear_mod.row_bucket(40)
    try:
        for rows in range(33, top + 1):
            x = _w(rows, 128, seed=rows)
            assert_close_max(h(x), _ref(x, h.unpacked_weight()), 1e-2)
    finally:
        driver.compile_kernel = original
    assert count[0] == 0
    entry = h._calls.get((h._tiles[top].key, "none"))
    assert entry.native and entry.call.native_calls >= top - 32


def test_tile_rows():
    """Tile rows: the bucket's top up to 256 rows, then the rows rounded up to
    an eighth of the bucket's octave."""
    from helion_mlir_cpu_utils.linear import tile_rows

    rows = (1, 31, 33, 256, 257, 300, 512, 513, 514, 527, 640, 641, 1024, 1025)
    assert [tile_rows(r) for r in rows] == [
        16,
        31,
        64,
        256,
        320,
        320,
        512,
        640,
        640,
        640,
        640,
        768,
        1024,
        1280,
    ]


@kernel_test
@pytest.mark.parametrize("m", [514, 527, 640, 1000])
def test_rows_above_a_power_of_two(monkeypatch, m):
    """Test rows above a power of 2 on 64 threads' rules (48 panels of 128
    columns, as 8B's qkv): the bucket's panel and packed weight, tiles of
    fewer rows than the top's (one compile for 514 to 640 rows), against
    f64 and bit for bit against the static GEMM."""
    from helion_mlir_cpu_utils import PrepackedLinear

    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    monkeypatch.setattr(matmul_mod, "omp_threads", lambda: 64)
    monkeypatch.setattr(linear_mod, "even_panel", lambda *_: 128)
    w, b = _w(6144, 64, seed=70), _w(1, 6144, seed=71)[0]
    h = PrepackedLinear(w)
    x = _w(m, 64, seed=m)
    got = h(x, b)
    tiles = h._tiles[linear_mod.tile_rows(m)]
    top = matmul_mod._prepacked_tile_m(1024, 48, 128)
    assert (tiles.panel, top) == (128, 256)
    assert tiles.tile_m == (256 if m == 1000 else 160)
    assert list(h._packed) == [128]
    assert_close_max(got, _ref(x, w, b), 1e-2)
    assert torch.equal(got, _static(h, x, b))


@kernel_test
@pytest.mark.parametrize("m", [1, 40, 300])
def test_too_few_columns_for_the_threads(monkeypatch, m):
    """Test a weight with fewer than 32 columns per thread (1024 on 64 threads)
    keeps the static rule's width per bucket, against f64."""
    from helion_mlir_cpu_utils import PrepackedLinear

    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    monkeypatch.setattr(matmul_mod, "omp_threads", lambda: 64)
    w, b, x = _w(1024, 64, seed=82), _w(1, 1024, seed=83)[0], _w(m, 64, seed=m)
    assert matmul_mod.even_panel(1024) is None
    h = PrepackedLinear(w)
    assert_close_max(h(x, b), _ref(x, w, b), 1e-2)
    panel = matmul_mod.vnni_panel(linear_mod.row_bucket(m), 1024, 64)
    assert list(h._packed) == [panel]


def test_shared_panel_rows(monkeypatch):
    """Tiles of two panels: two heights per K, an even number of tiles, the
    common row counts on them, None without an even number; with K in chunks
    at most a register tile of rows past the rows in register tiles."""
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    monkeypatch.setattr(matmul_mod, "_L2_BYTES", 2 << 20)
    shared_panel_rows = matmul_mod.shared_panel_rows
    for k, heights, pairs in ((4096, (64, 96), 2048), (14336, (256, 352), 512)):
        for m in (1024, 1504, 2048):
            assert shared_panel_rows(m, k, 64) == (heights[0], pairs)
        for m in (2049, 2063, 2056):
            assert shared_panel_rows(m, k, 64) == (heights[1], pairs)
        assert shared_panel_rows(1056, k, 64) is None
        for m in range(1024, 4097, 31):
            if (tiles := shared_panel_rows(m, k, 64)) is not None:
                count = -(-m // tiles[0])
                assert tiles[0] in heights and count % 2 == 0
                if k == 14336:
                    assert count * tiles[0] <= -(-m // 32) * 32 + 32
    # With K in chunks no height splits 1057 rows evenly; with K whole 96 does.
    assert shared_panel_rows(1088, 14336, 64) is None
    assert shared_panel_rows(1088, 4096, 64) == (96, 2048)


def test_shared_rows_from(monkeypatch):
    """Where threads share two panels' rows, for the served products on 64
    threads with 2 MiB of L2: where two panels stay in L2 with a tile of rows,
    where one doesn't stay either, and where one stays and two don't only with
    tiles taller than two panels' columns; not without about one panel per
    thread. K whole while two panels stay within 3/4 of L2."""
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    monkeypatch.setattr(matmul_mod, "_L2_BYTES", 2 << 20)
    never = sys.maxsize
    # (N, K, panel columns): rows from which they share, K whole
    for (n, k, panel), shared_from, whole in (
        ((4096, 4096, 64), 1024, True),  # Llama's and Qwen3's o
        ((4096, 14336, 64), 1024, False),  # Llama's down
        ((4096, 12288, 64), 1024, False),  # Qwen3's down
        ((6144, 2560, 96), 1536, True),  # a qkv of K 2560
        ((2560, 4096, 32), 512, True),  # an o of K 4096 to 2560
        ((2560, 10240, 32), 512, True),  # a down of K 10240: 32 columns, tiles of 96
        ((6144, 4096, 96), never, True),  # Llama's and Qwen3's qkv
        ((28672, 4096, 64), never, True),  # Llama's gate/up: 448 panels
        ((4160, 2048, 64), never, True),  # an odd number of panels
    ):
        assert matmul_mod.shared_rows_from(n, k, panel, 64) == shared_from
        assert matmul_mod._k_whole(k, panel) == whole


def test_paired_panel_rows(monkeypatch):
    """Tiles of two of a thread's own panels: on 64 threads with 2 MiB of L2
    only where each thread has two panels or more of all rows, in an even
    count, with K whole, in tiles of 256 rows or more; rows split into the
    fewest tiles that give every thread as many, within the accumulator."""
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    monkeypatch.setattr(matmul_mod, "_L2_BYTES", 2 << 20)
    paired = matmul_mod.paired_panel_rows
    # Llama's gate/up: 448 panels of 64 columns, 224 pairs on 64 threads.
    for m, rows in (
        (512, 256),
        (640, 320),
        (1280, 640),
        (2048, 1024),
        (4096, 2048),
        (8192, 2048),  # halves of 4096 rows pass the accumulator: quarters
    ):
        assert paired(m, 28672, 4096, 64, 64) == rows
    assert paired(448, 28672, 4096, 64, 64) is None  # tiles of 224 rows
    assert paired(2048, 28672, 14336, 64, 64) is None  # K in chunks
    assert paired(2048, 4096, 4096, 64, 64) is None  # one panel per thread
    assert paired(2048, 6144, 4096, 96, 64) is None  # 64 panels
    assert paired(2048, 28736, 4096, 64, 64) is None  # an odd panel count
    # 192 pairs on 64 threads: one tile of all rows per pair, three each.
    assert paired(1024, 24576, 4096, 64, 64) == 1024
    # Tiles never under 256 rows: 225 pairs need 64 tiles of rows.
    assert paired(2048, 28800, 4096, 64, 64) is None


def _busiest_rows(m, tile_m, per_tile, panels, rows_first, threads=64):
    """Panel rows of the busiest thread: the grid's tiles in its order (rows or
    panels outer) in equal contiguous runs over the threads (OpenMP's static
    schedule), a partial last row tile computing its rows rounded to a
    register tile."""
    count = -(-m // tile_m)
    rest = m - (count - 1) * tile_m
    rows = [tile_m] * (count - 1) + [-(-rest // 32) * 32]
    groups = range(-(-panels // per_tile))
    if rows_first:
        tiles = [r * per_tile for r in rows for _ in groups]
    else:
        tiles = [r * per_tile for _ in groups for r in rows]
    each, more = divmod(len(tiles), threads)
    sizes = [each + (t < more) for t in range(threads)]
    starts = [sum(sizes[:t]) for t in range(threads)]
    return max(sum(tiles[a : a + n]) for a, n in zip(starts, sizes))


def test_balanced_rows_at_uneven_prompts(monkeypatch):
    """Llama's qkv, gate/up and down linears and its attention block's qkv on 64
    threads at 512-576 and 1024-1100 rows: the busiest thread computes at most a
    register tile of rows per panel past the rows in register tiles, and a row
    more adds at most two register tiles to it (the rows' register tile and
    that). (Tiles of two panels with K whole may leave one thread a tile more:
    that reads only its rows of x, and is faster than all rows per thread.)"""
    from helion_mlir_cpu_utils import vllm_attn_block as ab

    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    monkeypatch.setattr(matmul_mod, "_L2_BYTES", 2 << 20)
    monkeypatch.setattr(matmul_mod, "omp_threads", lambda: 64)
    monkeypatch.setattr(linear_mod, "omp_threads", lambda: 64)
    monkeypatch.setattr(ab, "omp_threads", lambda: 64)

    def linear(m, n, k):
        panel = matmul_mod.even_panel(n, 64)
        if m < matmul_mod.shared_rows_from(n, k, panel, 64):
            key = linear_mod.tile_rows(m)
        else:
            key = linear_mod._SharedRows(-(-m // 32) * 32)
        panel, tile_m, shared = linear_mod._row_tiles(n, k, key)
        panels = -(-n // panel)
        if shared:
            return panels, _busiest_rows(m, tile_m, 2, panels, False)
        return panels, _busiest_rows(m, tile_m, 1, panels, True)

    def block(m, n, k):
        panel = ab.panel_columns(n)
        tiles = ab.row_tiles(m, matmul_mod.shared_rows_from(n, k, panel, 64))
        return n // panel, _busiest_rows(
            m, tiles.tile_m, tiles.split, n // panel, False
        )

    for kind, n, k in (
        (linear, 6144, 4096),  # qkv
        (linear, 28672, 4096),  # gate/up
        (linear, 4096, 14336),  # down
        (block, 6144, 4096),
    ):
        for rows in (range(512, 577), range(1024, 1101)):
            last = None
            for m in rows:
                panels, busiest = kind(m, n, k)
                per_panel = busiest * 64 / panels
                assert per_panel <= -(-m // 32) * 32 + 32, (kind.__name__, n, k, m)
                if last is not None:
                    assert per_panel - last <= 64, (kind.__name__, n, k, m)
                last = per_panel


@kernel_test
@pytest.mark.parametrize("k", [128, 1090])
@pytest.mark.parametrize("shared_bytes", [0, 2 << 20])
def test_two_panel_tiles(monkeypatch, k, shared_bytes):
    """Test tiles of two panels and part of the rows (many rows on one panel
    per thread), K whole and in chunks, whole and uneven rows, with and
    without a bias: against f64 and bit for bit against the static GEMM."""
    from helion_mlir_cpu_utils import PrepackedLinear

    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    monkeypatch.setattr(linear_mod, "omp_threads", lambda: 8)
    monkeypatch.setattr(linear_mod, "even_panel", lambda *_: 64)
    monkeypatch.setattr(matmul_mod, "_SHARED_ROWS_PER_COLUMN", 4)
    monkeypatch.setattr(matmul_mod, "_L2_BYTES", shared_bytes)
    w, b = _w(512, k, seed=80), _w(1, 512, seed=81)[0]
    h = PrepackedLinear(w)
    for m in (256, 514, 1001):
        x = _w(m, k, seed=m)
        for bias in (None, b):
            got = h(x, bias)
            assert got.shape == (m, 512)
            assert_close_max(got, _ref(x, w, bias), 1e-2)
            ref = matmul_mod.matmul_prepacked_b(x, h._packed[64], 512, bias)
            assert torch.equal(got, ref)
    shared = [key for key in h._tiles if isinstance(key, linear_mod._SharedRows)]
    assert len(shared) >= 2


@kernel_test
def test_paired_panel_tiles(monkeypatch):
    """Test tiles of two of a thread's own panels and part of the rows (two
    panels or more per thread), whole and uneven rows, with and without a
    bias: against f64 and bit for bit against the static GEMM."""
    from helion_mlir_cpu_utils import PrepackedLinear

    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    monkeypatch.setattr(matmul_mod, "omp_threads", lambda: 4)
    monkeypatch.setattr(linear_mod, "even_panel", lambda *_: 64)
    monkeypatch.setattr(matmul_mod, "_L2_BYTES", 2 << 20)
    w, b = _w(768, 512, seed=82), _w(1, 768, seed=83)[0]
    h = PrepackedLinear(w)
    for m in (514, 1001):
        x = _w(m, 512, seed=m)
        for bias in (None, b):
            got = h(x, bias)
            assert got.shape == (m, 768)
            assert_close_max(got, _ref(x, w, bias), 1e-2)
            ref = matmul_mod.matmul_prepacked_b(x, h._packed[64], 768, bias)
            assert torch.equal(got, ref)
    assert h._tiles and all(t.key[2] == 256 for t in h._tiles.values())


@kernel_test
@pytest.mark.parametrize("m", [33, 100, 128, 200, 256])
def test_few_rows_in_short_k_chunks(m):
    """Test tiles of up to 256 rows, which run K in short chunks (K of three
    and of a rest), against f64 and bit for bit against the static GEMM."""
    from helion_mlir_cpu_utils import PrepackedLinear

    for k in (768, 1000):
        w, x = _w(256, k, seed=90), _w(m, k, seed=m)
        h = PrepackedLinear(w)
        got = h(x)
        assert_close_max(got, _ref(x, w), 1e-2)
        assert torch.equal(got, _static(h, x))


def test_row_buckets():
    """Buckets: one row in 16 (one AMX tile register of rows), 2 to 31 rows
    one each (one tile of exactly their rows), then powers of 2."""
    from helion_mlir_cpu_utils.linear import row_bucket

    assert [row_bucket(r) for r in (1, 2, 16, 17, 31, 32, 33, 64, 65, 2048, 2049)] == [
        16,
        2,
        16,
        17,
        31,
        32,
        64,
        64,
        128,
        2048,
        4096,
    ]


@kernel_test
def test_bias_in_place_copied_and_none():
    from helion_mlir_cpu_utils import PrepackedLinear

    w = _w(256, 128, seed=3)
    h = PrepackedLinear(w)
    b1, b2 = _w(1, 256, seed=4)[0], _w(1, 256, seed=5)[0]
    for rows in (3, 40):
        x = _w(rows, 128, seed=rows)
        for bias in (b1, b2, None):  # in place, the buffer, none
            out = h(x, bias)
            assert_close_max(out, _ref(x, w, bias), 1e-2)
            assert torch.equal(out, _static(h, x, bias))
        b1.mul_(2)  # current values are used
        assert torch.equal(h(x, b1), _static(h, x, b1))
    ragged = PrepackedLinear(_w(100, 64, seed=6))
    b = _w(1, 100, seed=7)[0]
    x = _w(9, 64, seed=8)
    assert_close_max(ragged(x, b), _ref(x, ragged.unpacked_weight(), b), 1e-2)


@kernel_test
def test_refusals_and_fallbacks():
    from helion_mlir_cpu_utils import PrepackedLinear

    w = _w(64, 32)
    h = PrepackedLinear(w)
    with pytest.raises(ValueError):
        h(_w(3, 31))
    with pytest.raises(ValueError):
        h(_w(3, 32), torch.zeros(63, dtype=torch.bfloat16))
    x = _w(6, 64)[:, ::2]  # strided: copied
    assert torch.equal(h(x), h(x.contiguous()))
    assert_close_max(h(x), _ref(x, w), 1e-2)
    xf = torch.randn(4, 32)
    torch.testing.assert_close(h(xf), xf @ w.float().T, atol=1e-2, rtol=1e-2)
    assert h(_w(0, 32)).shape == (0, 64)


# With native calls off (HELION_MLIR_NATIVE_CALL=0, read at import: its own
# process), every call runs the same kernels through Helion: equal to the
# static GEMM bit for bit, with and without a bias, for even and odd K, and a
# bucket's later calls too.
_NO_NATIVE = textwrap.dedent("""
    import torch
    from helion_mlir_cpu_utils import PrepackedLinear
    from helion_mlir_cpu_utils.linear import row_bucket
    from helion_mlir_cpu_utils.matmul import matmul_prepacked_b

    for n, k in ((64, 32), (100, 63)):
        g = torch.Generator().manual_seed(n + k)
        w = (torch.randn(n, k, generator=g) / k**0.5).to(torch.bfloat16)
        b = torch.randn(n, generator=g).to(torch.bfloat16)
        h = PrepackedLinear(w)
        for rows in (3, 5, 20):
            x = torch.randn(rows, k, generator=g).to(torch.bfloat16)
            for bias in (None, b, b.clone()):
                out = h(x, bias)
                packed = h._tiles[row_bucket(rows)].packed
                assert torch.equal(out, matmul_prepacked_b(x, packed, n, bias)), (n, k, rows)
        assert len(h._calls) and not any(e.native for _, e in h._calls.items())
    print("ok")
""")


@kernel_test
def test_native_calls_off_take_the_fallback():
    """Regression: without native calls every bf16 call raised ValueError
    (matmul.prepacked_rows_call) instead of taking the fallback."""
    env = dict(
        os.environ,
        HELION_MLIR_NATIVE_CALL="0",
        PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
    )
    run = subprocess.run(
        [sys.executable, "-c", _NO_NATIVE],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0 and run.stdout.strip().endswith("ok"), run.stderr[-3000:]


@kernel_test
def test_odd_k_staging_inference_mode_and_threads():
    """Odd K: the staging buffer is shared by a prepared call's calls."""
    from helion_mlir_cpu_utils import PrepackedLinear

    w = _w(128, 63, seed=9)
    h = PrepackedLinear(w)
    with torch.inference_mode():
        x = _w(5, 63)
        assert_close_max(h(x), _ref(x, w), 1e-2)
    x = _w(7, 63)
    assert_close_max(h(x), _ref(x, w), 1e-2)

    def work(seed):
        for rows in (1, 9, 20, 3):
            x = _w(rows, 63, seed=seed + rows)
            assert_close_max(h(x), _ref(x, w), 1e-2)

    in_threads(work, [(s,) for s in range(4)])


@kernel_test
def test_result_is_fresh():
    from helion_mlir_cpu_utils import PrepackedLinear

    h = PrepackedLinear(_w(64, 32))
    x = _w(4, 32)
    a, b = h(x), h(x)
    assert a.data_ptr() != b.data_ptr()


@kernel_test
def test_odd_k_with_a_copied_bias():
    """Odd K (staged) with a bias that is copied into the padded buffer (a
    ragged N, or a second bias): regression, the call took the bucket's lock
    twice and hung (vLLM's test shape 1023 x 491 with bias)."""
    from helion_mlir_cpu_utils import PrepackedLinear

    for n, k in ((1023, 491), (64, 63)):
        w = _w(n, k, seed=n)
        h = PrepackedLinear(w)
        b1, b2 = _w(1, n, seed=1)[0], _w(1, n, seed=2)[0]
        for rows in (1, 5, 40):
            x = _w(rows, k, seed=rows)
            assert_close_max(h(x, b1), _ref(x, w, b1), 1e-2)
            assert_close_max(h(x, b2), _ref(x, w, b2), 1e-2)


class _HeldKernel:
    """A kernel whose first run waits for ``release`` (a compile stood in)."""

    def __init__(self, kernel, entered, release):
        self.kernel, self.entered, self.release = kernel, entered, release

    def __call__(self, *args):
        self.entered.set()
        self.release.wait(60)
        return self.kernel(*args)

    def bind(self, args):
        return self.kernel.bind(args)


@kernel_test
@pytest.mark.parametrize("hold", ["tiles", "compile"])
@pytest.mark.parametrize(
    ("n", "k", "second_bias"), [(1023, 491, False), (256, 128, True), (256, 128, False)]
)
def test_steady_call_does_not_wait_for_a_first_call(
    monkeypatch, n, k, second_bias, hold
):
    """A steady call on a prepared bucket (in-place bias, or a copied one: a
    ragged N or a second bias) completes while another thread's first call
    of a new bucket is held inside its tile choice and packing (under the
    handle's lock) or its compile (stood in for by an event): it must not
    take a lock the first call holds."""
    from helion_mlir_cpu_utils import PrepackedLinear

    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    w = _w(n, k, seed=30)
    h = PrepackedLinear(w)
    x, x_new = _w(5, k, seed=31), _w(40, k, seed=32)
    first_bias, bias = _w(1, n, seed=33)[0], _w(1, n, seed=34)[0]
    if second_bias:
        assert_close_max(h(x, first_bias), _ref(x, w, first_bias), 1e-2)  # in place
    assert_close_max(h(x, bias), _ref(x, w, bias), 1e-2)  # this bias's path
    assert linear_mod.row_bucket(40) != linear_mod.row_bucket(5)

    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    if hold == "tiles":
        real = linear_mod.even_panel

        def held(*args, **kwargs):
            entered.set()
            release.wait(60)
            return real(*args, **kwargs)

        monkeypatch.setattr(linear_mod, "even_panel", held)
    else:
        real = linear_mod.prepacked_rows_kernel

        def held(*args, **kwargs):
            kernel, consts = real(*args, **kwargs)
            return _HeldKernel(kernel, entered, release), consts

        monkeypatch.setattr(linear_mod, "prepacked_rows_kernel", held)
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
    assert_close_max(h(x_new, bias), _ref(x_new, w, bias), 1e-2)


@kernel_test
def test_in_place_bias_after_a_storage_swap():
    """The in-place bias with new storage (``bias.data = t``): the new values
    are used (the prepared call still points at the old storage)."""
    from helion_mlir_cpu_utils import PrepackedLinear

    w = _w(256, 128, seed=35)
    h = PrepackedLinear(w)
    x, bias = _w(3, 128, seed=36), _w(1, 256, seed=37)[0]
    assert_close_max(h(x, bias), _ref(x, w, bias), 1e-2)
    with torch.no_grad():
        bias.data = _w(1, 256, seed=38)[0]
    assert torch.equal(h(x, bias), _static(h, x, bias))


@kernel_test
@pytest.mark.parametrize("wdtype", [torch.float32, torch.float16])
def test_non_bf16_weight_with_bf16_x(wdtype):
    """A weight of another dtype with bf16 x is converted to bf16; regression:
    the bucket packed the weight as is and every call raised."""
    from helion_mlir_cpu_utils import PrepackedLinear

    w = (torch.randn(64, 32) / 32**0.5).to(wdtype)
    x = torch.randn(5, 32).to(torch.bfloat16)
    assert torch.equal(PrepackedLinear(w)(x), PrepackedLinear(w.to(torch.bfloat16))(x))


# Model shapes (N, K) of vLLM's dense CPU models (k2's model-shape family) and
# the row counts of decode and prefill.
_RULE_NK = [
    (1152, 896),
    (9728, 896),
    (896, 4864),
    (151936, 896),
    (3072, 2048),
    (2048, 8192),
    (16384, 2048),
    (2304, 9216),
    (4096, 4096),
    (24576, 4096),
]
_RULE_M = [1, 16, 17, 64, 128, 300, 1024, 1184, 2048, 4096]


@pytest.mark.parametrize("threads", [8, 32, 64, 128])
def test_tile_rules_at_any_thread_count(monkeypatch, threads):
    """The prepacked GEMM's panel and tile rules over model shapes at 8 to
    128 threads (no kernels): whole register tiles, the accumulator within
    its limit, rows of whole register tiles split by a dividing tile where
    one of at least 128 rows exists, every bucket's tiles of the same rules,
    and a bucket of few rows on panels that give every thread a tile where
    the columns allow it."""
    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    from helion_mlir_cpu_utils.linear import row_bucket

    monkeypatch.setattr(matmul_mod, "omp_threads", lambda: threads)
    for n, k in _RULE_NK:
        for m in _RULE_M:
            panel = matmul_mod.vnni_panel(m, n, k)
            assert panel % 32 == 0 and panel <= 512
            panels = -(-n // panel)
            tile = matmul_mod._prepacked_tile_m(m, panels, panel)
            assert tile % 32 == 0
            assert tile == 32 or tile * panel * 4 <= matmul_mod._ACC_BYTES
            limit = matmul_mod._ACC_ELEMENTS // panel
            if m % 32 == 0 and any(
                m % r == 0 for r in range(min(tile, 128), min(m, limit) + 1, 32)
            ):
                assert m % tile == 0, (n, k, m, panel, tile)
            top = row_bucket(m)
            if top < 256 and -(-n // 32) >= threads:
                # Few rows: one row of tiles on panels of at least one per thread.
                wide = matmul_mod.vnni_panel(top, n, k)
                tiles = -(-n // wide) * -(
                    -top
                    // max(matmul_mod._prepacked_tile_m(top, -(-n // wide), wide), 1)
                )
                assert tiles >= threads or wide == 32, (n, k, m, wide)


# Gemma's final logit softcap (30 in its configs) on the LM head's result.
CAP = 30.0


@functools.cache
def _vocab_weight(n, k):
    """An LM head weight whose logits reach past the cap's knee (|x @ w.T| up to
    about 40 for x of std 2)."""
    g = torch.Generator().manual_seed(n)
    return (torch.randn(n, k, generator=g) * 0.2).to(torch.bfloat16)


def _check_capped(got, x, weight, bias=None, cap=CAP):
    """``got`` against ``cap * tanh((x @ weight.T + bias) / cap)`` in f64:
    within one rounding to bf16 (half an ulp is at most 2^-8 of the value)
    plus the f32 accumulation's error."""
    ref = torch.tanh(_ref(x, weight, bias) / cap) * cap
    assert got.dtype == x.dtype and got.shape == ref.shape
    excess = (got.double() - ref).abs() - (2**-8 * ref.abs() + 1e-4)
    assert excess.max().item() <= 0, excess.max().item()


@kernel_test
@pytest.mark.parametrize(
    ("n", "k", "m"),
    [
        (262144, 256, 1),
        (262144, 256, 17),
        (262144, 256, 514),
        (282240, 256, 5),
        (282240, 256, 100),
        (1001, 15, 7),
        (1001, 15, 300),
    ],
)
def test_softcap_against_f64(n, k, m):
    """Test the capped LM head against f64 on Gemma's vocabularies (262144,
    282240) and a ragged N with an odd K, at decode and prompt row counts:
    tiles of one panel and of two (514 rows), each rounded once."""
    weight = _vocab_weight(n, k)
    from helion_mlir_cpu_utils import PrepackedLinear

    handle = PrepackedLinear(weight, softcap=CAP)
    x = _bf16(m, k, seed=m) * 2
    _check_capped(handle(x), x, weight)


@kernel_test
@pytest.mark.parametrize(("n", "k", "m"), [(4096, 256, 17), (1001, 15, 5)])
def test_softcap_with_a_bias(n, k, m):
    """Test the cap comes after the bias: read in place (whole panels) and
    copied (a ragged N)."""
    from helion_mlir_cpu_utils import PrepackedLinear

    weight, bias = _vocab_weight(n, k), _bf16(n, seed=50) * 4
    handle = PrepackedLinear(weight, softcap=CAP)
    x = _bf16(m, k, seed=51) * 2
    for _ in range(2):
        _check_capped(handle(x, bias), x, weight, bias)


@kernel_test
def test_with_softcap_shares_the_packs():
    """Test a capped handle made from an existing one uses its packs (nothing
    packed again), caps its results, and leaves the uncapped handle's
    results as they were, called in either order."""
    from helion_mlir_cpu_utils import PrepackedLinear

    weight = _vocab_weight(4096, 256)
    base = PrepackedLinear(weight)
    x = _bf16(17, 256, seed=52) * 2
    before = base(x)
    capped = base.with_softcap(CAP)
    assert capped.softcap == CAP and base.softcap is None
    assert all(capped._packed[p] is t for p, t in base._packed.items())
    _check_capped(capped(x), x, weight)
    assert torch.equal(base(x), before)
    _check(base, x, weight, None)
    assert torch.equal(PrepackedLinear(weight, softcap=None)(x), before)


@kernel_test
def test_with_softcap_packs_a_panel_width_of_its_own(monkeypatch):
    """Test a capped handle whose calls need a panel width the base handle
    hasn't packed: it packs that width into its own packs (the base's stay
    as they were) and its results are right against f64. The panel widths
    are chosen as for 64 threads, where 5 and 300 rows take different ones,
    whatever the thread count the test runs on."""
    from helion_mlir_cpu_utils import PrepackedLinear
    from helion_mlir_cpu_utils.linear import row_bucket

    matmul_mod = importlib.import_module("helion_mlir_cpu_utils.matmul")
    monkeypatch.setattr(matmul_mod, "omp_threads", lambda: 64)
    weight = _vocab_weight(1001, 15)
    base = PrepackedLinear(weight)
    few, many = _bf16(5, 15, seed=53) * 2, _bf16(300, 15, seed=54) * 2
    base(few)
    widths = set(base._packed)
    capped = base.with_softcap(CAP)
    wide = capped._panel_of(row_bucket(300))
    assert wide not in widths, (wide, widths)
    _check_capped(capped(many), many, weight)
    assert wide in capped._packed and set(base._packed) == widths
    _check_capped(capped(few), few, weight)


@kernel_test
def test_softcap_on_other_dtypes():
    """Test an f32 x (the GEMM in f32, then the standalone softcap kernel)."""
    from helion_mlir_cpu_utils import PrepackedLinear

    weight = _vocab_weight(1001, 64)
    x = _bf16(3, 64, seed=53).float() * 2
    got = PrepackedLinear(weight, softcap=CAP)(x)
    ref = torch.tanh(_ref(x, weight) / CAP) * CAP
    assert got.dtype == torch.float32
    torch.testing.assert_close(got.double(), ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("cap", [0.0, -30.0, float("inf"), float("nan")])
def test_softcap_contract(cap):
    """Test a cap that is not finite and above 0 is refused (no kernels run)."""
    pytest.importorskip("helion_mlir_backend")
    linear_mod = importlib.import_module("helion_mlir_cpu_utils.linear")
    with pytest.raises(ValueError, match="softcap"):
        linear_mod._checked_softcap(cap)


@kernel_test
@pytest.mark.parametrize("padded", [False, True])
def test_the_form_and_padded_columns(padded):
    """The form of a call of few rows gives the call's bits, and so does its
    fallback; where the panels pad N (a multiple of 32 that the panel doesn't
    divide), the native call's result has the padded columns: no form, for
    good."""
    from helion_mlir_cpu_utils import PrepackedLinear
    from helion_mlir_cpu_utils.vllm_prepared import Never

    L = importlib.import_module("helion_mlir_cpu_utils.linear")  # (not the op)
    k, rows = 128, 3

    def pads(n):
        return n % L._panel_of(n, k, L.row_bucket(rows)) != 0

    n = next(n for n in range(32, 16384, 32) if pads(n) == padded)
    torch.manual_seed(n)
    handle = PrepackedLinear(torch.randn(n, k, dtype=torch.bfloat16))
    x = torch.randn(rows, k, dtype=torch.bfloat16)
    want = handle(x)
    assert want.shape == (rows, n)
    form = handle.form(rows)
    if padded:
        assert form == Never("padded columns")
        return
    assert form is not None and form.args == ("x",)
    assert torch.equal(form.call(x), want)
    assert torch.equal(form.fallback(x), want)


@kernel_test
def test_forms_never_for_held_inputs_or_an_odd_k():
    """Rows past the form's limit hold their inputs, and an odd K stages
    them: no form, for good."""
    from helion_mlir_cpu_utils import PrepackedLinear
    from helion_mlir_cpu_utils.vllm_prepared import Never

    handle = PrepackedLinear(torch.randn(256, 128, dtype=torch.bfloat16))
    most = handle.form_rows()
    assert isinstance(handle.form(most + 1), Never)
    assert not isinstance(handle.form(most), Never)
    odd = PrepackedLinear(torch.randn(256, 15, dtype=torch.bfloat16))
    assert odd.form(1) == Never("a staged odd K")
