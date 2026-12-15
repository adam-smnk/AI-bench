"""Tests for ``LayerInputs``, Gemma 4's per-layer inputs of all layers as one kernel,
against f64 rounded once. They compile a kernel, so they run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``."""

import os

import pytest
import torch

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1 to run",
)

# (layers, width): small, CellGemma's.
SIZES = [(5, 64), (42, 256)]
SCALES = (16.0, 0.0198, 0.707, 1e-6)
ROWS, VOCAB = 300, 290  # the table's, and how many of them are tokens'


def _made(layers, width, hidden=96):
    from helion_mlir_cpu_utils.vllm_gemma4_inputs import LayerInputs

    g = torch.Generator().manual_seed(0)

    def normal(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).bfloat16()

    table = normal(ROWS, layers * width, scale=0.05)
    projection = normal(layers * width, hidden)
    weight = normal(width) + 1

    def project(x):
        return (x.float() @ projection.float().T).bfloat16()

    made = LayerInputs(project, table, weight, layers, VOCAB, *SCALES)
    return made, project, table, weight


def _f64(project, table, weight, layers, ids, embedded):
    a, b, c, eps = SCALES
    v = project(embedded).double().unflatten(-1, (layers, -1)) * b
    v = v * (v.square().mean(-1, keepdim=True) + eps).rsqrt() * weight.double()
    rows = torch.where((ids >= 0) & (ids < VOCAB), ids, 0)
    return (v + table[rows].double().view_as(v) * a) * c


@kernel_test
@pytest.mark.parametrize("layers,width", SIZES)
def test_f64_for_any_rows_and_ids(layers, width):
    """One compile for every row count; ids out of the vocabulary take row 0."""
    from helion_mlir_cpu_utils import vllm_gemma4_inputs as gi

    made, project, table, weight = _made(layers, width)
    g = torch.Generator().manual_seed(1)
    before = len(gi._PREPARED)
    for rows in (1, 2, 16, 33, 0):
        ids = torch.randint(0, VOCAB, (rows,), generator=g)
        if rows > 3:
            ids[:4] = torch.tensor([-1, VOCAB, ROWS + 7, VOCAB - 1])
        embedded = torch.randn(rows, 96, generator=g).bfloat16()
        out = made(ids, embedded)
        assert out.shape == (rows, layers, width)
        assert out.dtype == torch.bfloat16
        if rows:
            ref = _f64(project, table, weight, layers, ids, embedded)
            # (f32 math may round the other way at a tie.)
            off = (out != ref.bfloat16()).double().mean()
            assert off < 2e-3
            assert float((out.double() - ref).abs().max() / ref.abs().max()) < 4e-3
    assert len(gi._PREPARED) == before + 1
    assert all(entry.native for _, entry in gi._PREPARED.items())


@kernel_test
def test_int32_ids_give_the_same():
    made, *_ = _made(*SIZES[0])
    ids = torch.tensor([3, -1, 250])
    embedded = torch.ones(3, 96, dtype=torch.bfloat16)
    assert torch.equal(made(ids, embedded), made(ids.int(), embedded))


@kernel_test
def test_served_ids_run_natively():
    """The model's int32 ids, a view of a larger buffer, at one row and at a
    partial tile: every call after a row count's first runs natively."""
    from vllm_cpu_checks import assert_native

    from helion_mlir_cpu_utils import vllm_gemma4_inputs as gi

    made, *_ = _made(*SIZES[1])
    buffer = torch.randint(0, VOCAB, (64,), dtype=torch.int32)
    steps = [(buffer[5:6], torch.randn(1, 96).bfloat16())]
    steps.append((buffer[8:25], torch.randn(17, 96).bfloat16()))

    def work():
        for ids, embedded in steps:
            made(ids, embedded)

    work()  # the first calls
    assert_native(gi._PREPARED, work, len(steps))


@kernel_test
def test_the_rows_run_in_parallel():
    """The backend runs a loop on one thread if the threads' parts of the result
    aren't plain from its indices; the values don't show that."""
    from helion_mlir_backend import generate_mlir

    from helion_mlir_cpu_utils import vllm_gemma4_inputs as gi

    made, *_ = _made(*SIZES[0])
    entry = made._entry(torch.int64)
    shape = (2, *SIZES[0])
    projected, out = (torch.zeros(shape, dtype=torch.bfloat16) for _ in "po")
    ids = torch.zeros(2, dtype=torch.int64)
    args = (ids, projected, made._table, made._weight, out, *entry.bound)
    assert str(generate_mlir(gi._inputs_kernel(()), list(args))).count("scf.forall (")


def test_refuses():
    pytest.importorskip("helion_mlir_backend")
    from helion_mlir_cpu_utils.vllm_gemma4_inputs import LayerInputs

    table = torch.zeros(8, 5 * 64, dtype=torch.bfloat16)
    weight = torch.ones(64, dtype=torch.bfloat16)
    for bad in (
        (table.float(), weight, 5, 8),
        (table, weight[:32], 5, 8),
        (table, weight, 4, 8),
        (table, weight, 5, 9),
        (table, weight, 5, 0),
    ):
        with pytest.raises(ValueError, match="LayerInputs"):
            LayerInputs(None, *bad, *SCALES)
    made = LayerInputs(None, table, weight, 5, 8, *SCALES)
    embedded = torch.zeros(2, 96, dtype=torch.bfloat16)
    for ids in (torch.zeros(3, dtype=torch.int64), torch.zeros(2)):
        with pytest.raises(ValueError, match="LayerInputs"):
            made(ids, embedded)
