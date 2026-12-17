"""Tests for the forms (``vllm_prepared.Form``) of the kernels around a decoder
layer's attention: the MLP, the input norm, norm + add + norm and the tail. A
form's call with its arguments bound gives the wrapper's bits, and so does its
fallback. The kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``."""

import pytest
from test_vllm_cpu_gemma4_layer import EPS
from test_vllm_cpu_gemma4_layer import SMALL
from test_vllm_cpu_gemma4_layer import _inputs
from test_vllm_cpu_gemma4_layer import _tail
from test_vllm_cpu_gemma4_layer import _weights
from test_vllm_cpu_mlp import _case
import torch
from vllm_cpu_checks import kernel_test


def _bind(form, **slots):
    return [slots[a] if isinstance(a, str) else a for a in form.args]


def _results(form, args, returned):
    if not form.results:
        return [returned]
    return [args[form.args.index(name)] for name in form.results]


def _check(form, wrapper_results, **slots):
    """The form's call, then its fallback, against the wrapper's results."""
    from helion_mlir_cpu_utils.vllm_prepared import REFUSED

    for run in (form.call, form.fallback):
        bound = _bind(form, **slots)
        returned = run(*bound)
        assert returned is not REFUSED
        got = _results(form, bound, returned)
        assert all(torch.equal(a, b) for a, b in zip(got, wrapper_results, strict=True))


@kernel_test
@pytest.mark.parametrize("rows", [1, 3, 16, 32, 64])
def test_mlp_form(rows):
    _, _, mlp = _case(512, 256, 256)
    torch.manual_seed(rows)
    x = torch.randn(rows, 256, dtype=torch.bfloat16)
    expected = mlp(x)
    form = mlp.form(rows)
    assert form is not None
    _check(form, [expected], x=x)


@kernel_test
@pytest.mark.parametrize("rows", [1, 5, 64])
def test_fused_add_rms_norm_form(rows):
    """The add + norm's form (the dense layers on the shared stack): its call
    and its fallback give the wrapper's bits, and leave x and the residual."""
    from helion_mlir_cpu_utils.vllm_norm import fused_add_rms_norm
    from helion_mlir_cpu_utils.vllm_norm import fused_add_rms_norm_form

    n, _ = SMALL
    torch.manual_seed(rows)
    x = torch.randn(rows, n, dtype=torch.bfloat16)
    residual = torch.randn(rows, n, dtype=torch.bfloat16)
    weight = torch.randn(n, dtype=torch.bfloat16)
    copies = x.clone(), residual.clone()
    made = list(fused_add_rms_norm(x, residual, weight, EPS))
    form = fused_add_rms_norm_form(torch.bfloat16, n, weight, EPS)
    assert form is not None
    empty = lambda: torch.empty(rows, n, dtype=torch.bfloat16)  # noqa: E731
    _check(form, made, x=x, residual=residual, out=empty(), total=empty())
    assert torch.equal(x, copies[0]) and torch.equal(residual, copies[1])


@kernel_test
def test_mlp_form_is_none_for_staged_rows():
    _, _, mlp = _case(512, 256, 256)
    mlp(torch.zeros(40, 256, dtype=torch.bfloat16))
    assert mlp.form(40) is None


@kernel_test
@pytest.mark.parametrize("rows", [1, 3, 16, 40])
@pytest.mark.parametrize("more", [False, True])
def test_layer_forms(rows, more):
    from helion_mlir_cpu_utils.vllm_gemma4_layer import norm_add_norm
    from helion_mlir_cpu_utils.vllm_gemma4_layer import norm_add_norm_form
    from helion_mlir_cpu_utils.vllm_norm import rms_norm
    from helion_mlir_cpu_utils.vllm_norm import rms_norm_form

    n, p = SMALL
    weight, _, _, _, next_weight = _weights(n, p)
    tail = _tail(n, p, 2, 1.0)
    x, residual, inputs = _inputs(rows, n, p, seed=30 + rows)
    empty = lambda: torch.empty(rows, n, dtype=torch.bfloat16)  # noqa: E731

    normed = rms_norm(x, weight, EPS)
    form = rms_norm_form(torch.bfloat16, n, weight, EPS)
    _check(form, [normed], x=x)

    total, out = norm_add_norm(x, residual, weight, next_weight, EPS)
    form = norm_add_norm_form(n, EPS, weight, next_weight)
    _check(form, [total, out], x=x, residual=residual, total=empty(), out=empty())

    nw = next_weight if more else None
    made = tail(x, residual, inputs, nw)
    form = tail.form(rows, inputs.shape[1], nw)
    slots = {"x": x, "residual": residual, "inputs": inputs, "out": empty()}
    if more:
        slots["next_x"] = empty()
    _check(form, list(made) if more else [made], **slots)


@kernel_test
def test_layer_tail_form_checks_its_arguments():
    """The tail's form refuses per-layer inputs without its layer, and its
    fallback takes the checked path: a strided x gives the bits, per-layer
    inputs of too few layers raise."""
    n, p = SMALL
    tail = _tail(n, p, 2, 1.0)
    x, residual, inputs = _inputs(16, n, p, seed=7)
    made = tail(x, residual, inputs)
    with pytest.raises(ValueError, match="LayerTail"):
        tail.form(16, 2)
    form = tail.form(16, inputs.shape[1])
    strided = torch.cat([x, x], 1)[:, :n]
    slots = {"x": strided, "residual": residual, "inputs": inputs}
    out = slots["out"] = torch.empty(16, n, dtype=torch.bfloat16)
    form.fallback(*_bind(form, **slots))
    assert torch.equal(out, made)
    slots["inputs"] = inputs[:, :2]
    with pytest.raises(ValueError, match="LayerTail"):
        form.fallback(*_bind(form, **slots))


@kernel_test
@pytest.mark.parametrize("kind", ["mlp", "rms_norm", "norm_add_norm", "tail"])
def test_fallbacks_take_refused_arguments(kind):
    """A strided x: the form's call refuses it, its fallback gives the wrapper's
    bits. An x of another width: the fallback raises, as the wrapper does."""
    from helion_mlir_cpu_utils.vllm_gemma4_layer import norm_add_norm
    from helion_mlir_cpu_utils.vllm_gemma4_layer import norm_add_norm_form
    from helion_mlir_cpu_utils.vllm_norm import rms_norm
    from helion_mlir_cpu_utils.vllm_norm import rms_norm_form
    from helion_mlir_cpu_utils.vllm_prepared import REFUSED

    rows = 16
    empty = lambda n: torch.empty(rows, n, dtype=torch.bfloat16)  # noqa: E731
    if kind == "mlp":
        _, _, mlp = _case(512, 256, 256)
        torch.manual_seed(5)
        n, x, slots = 256, torch.randn(rows, 256, dtype=torch.bfloat16), {}
        made = [mlp(x)]
        form = mlp.form(rows)
    else:
        n, p = SMALL
        weight, _, _, _, next_weight = _weights(n, p)
        x, residual, inputs = _inputs(rows, n, p, seed=9)
        if kind == "rms_norm":
            made, slots = [rms_norm(x, weight, EPS)], {}
            form = rms_norm_form(torch.bfloat16, n, weight, EPS)
        elif kind == "norm_add_norm":
            made = list(norm_add_norm(x, residual, weight, next_weight, EPS))
            slots = {"residual": residual, "total": empty(n), "out": empty(n)}
            form = norm_add_norm_form(n, EPS, weight, next_weight)
        else:
            tail = _tail(n, p, 2, 1.0)
            made = list(tail(x, residual, inputs, next_weight))
            form = tail.form(rows, inputs.shape[1], next_weight)
            slots = {"residual": residual, "inputs": inputs}
            slots |= {"out": empty(n), "next_x": empty(n)}
    strided = torch.cat([x, x], 1)[:, : x.shape[1]]
    bound = _bind(form, x=strided, **slots)
    assert form.call(*bound) is REFUSED
    bound = _bind(form, x=strided, **slots)
    got = _results(form, bound, form.fallback(*bound))
    assert all(torch.equal(a, b) for a, b in zip(got, made, strict=True))
    with pytest.raises((ValueError, RuntimeError)):
        form.fallback(*_bind(form, x=x[:, :-32].contiguous(), **slots))


@kernel_test
def test_forms_made_after_a_teardown():
    """The MLP's and the tail's forms keep their keys until the buffers are freed;
    forms made after that have other keys and bind none of the freed buffers."""
    from helion_mlir_cpu_utils.vllm_paged_attention import clear_fast_paths

    _, _, mlp = _case(512, 256, 256)
    mlp(torch.zeros(16, 256, dtype=torch.bfloat16))
    n, p = SMALL
    tail = _tail(n, p, 2, 1.0)
    x, residual, inputs = _inputs(16, n, p, seed=11)
    tail(x, residual, inputs)
    make = (lambda: mlp.form(16), lambda: tail.form(16, inputs.shape[1]))
    before = [f() for f in make]
    assert [f.key for f in before] == [f().key for f in make]
    clear_fast_paths()
    after = [f() for f in make]
    for old, new in zip(before, after, strict=True):
        assert old.key != new.key
        held = {a.data_ptr() for a in old.args if isinstance(a, torch.Tensor)}
        made = {a.data_ptr() for a in new.args if isinstance(a, torch.Tensor)}
        assert held - made, "the later form binds every tensor of the earlier one"


@kernel_test
def test_forms_are_none_before_a_first_call():
    from helion_mlir_cpu_utils.vllm_gemma4_layer import LayerTail

    n, p = SMALL
    weight, gate, projection, input_weight, _ = _weights(n, p)
    scalar = torch.tensor([0.25], dtype=torch.bfloat16)
    fresh = LayerTail(weight, gate, projection, input_weight, scalar, 0, EPS / 2)
    assert fresh.form(5, 7) is None


def _block_args(ab, block, x, found, plan, bs):
    """A block's native call's arguments, as its wrapper passes them."""
    m = x.shape[0]
    args = [
        x,
        ab._STAGE.get(m, block.n),
        block._weight,
        block._dest,
        found["positions"],
        found["cos_sin"],
        found["slots"],
        found["cache"],
        ab._QUERIES.get(m * block.q_heads, block.head_dim),
        found["block_table"],
        *(found[f"step {k}"] for k in range(len(ab._step_arrays(plan, bs)))),
        found["query_start_loc"],
        found["seq_lens"],
        ab._OUTPUTS.get(m, block.k_out),
        block._o_weight,
    ]
    if block._norm is not None:
        args += [ab._SUMS.get(m, block.n // 32), *block._norm]
    return args


@kernel_test
def test_step_slots_give_the_blocks_call_its_tensors():
    """Test CellGemma's blocks (one that stores keys and values, one that reads
    them) get their own results from their native calls with the step's
    tensors from step_slots, and that out-of-range positions and slots raise."""
    from test_vllm_cpu_attn_block import SLIDING as BLOCK
    from test_vllm_cpu_attn_block import _cache
    from test_vllm_cpu_attn_block import _fused
    from test_vllm_cpu_attn_block import _shared_weights
    from test_vllm_cpu_attn_block import _Step
    from test_vllm_cpu_attn_block import _weights as _block_weights

    from helion_mlir_cpu_utils import vllm_attn_block as ab
    from helion_mlir_cpu_utils.vllm_attn_block import step_slots
    from helion_mlir_cpu_utils.vllm_prepared import ArgumentError

    hq, hk, d, _, _, bs = BLOCK
    block = _block_weights(BLOCK, True, True)[3]
    reader = _shared_weights(BLOCK)[2]
    cos_sin = _block_weights(BLOCK, True, True)[2]
    step = _Step(BLOCK, [(1, 3), (1, 700), (1, 129)])
    plan = step.plan(BLOCK, 512)
    _, *views = _cache(BLOCK)
    stored = _fused(BLOCK, step, *views, block, plan=plan)
    read = _fused(BLOCK, step, *views, reader, plan=plan, slots=None)
    _, *views = _cache(BLOCK)
    cache, k_row, v_row = ab.cache_rows(*views)
    for each, slots, expected in ((block, step.slots, stored), (reader, None, read)):
        found = step_slots(
            plan,
            step.positions,
            slots,
            step.table,
            step.starts,
            step.lengths,
            bs,
            cache,
            cos_sin,
            (hq, hk, d),
        )
        key = (each.row_tiles(step.x.shape[0]), cache.shape, cos_sin.shape, bs)
        entry = each._entries[(*key, k_row, v_row, plan.q_tile, d**-0.5)]
        assert entry.native
        got = entry.call(*_block_args(ab, each, step.x, found, plan, bs))
        assert torch.equal(got, expected)

    bad = step.positions.clone()
    bad[1] = cos_sin.shape[0]
    with pytest.raises(ArgumentError):
        step_slots(
            step.plan(BLOCK, 512),
            bad,
            step.slots,
            step.table,
            step.starts,
            step.lengths,
            bs,
            cache,
            cos_sin,
            (hq, hk, d),
        )
    bad = step.slots.clone()
    bad[0] = cache.shape[0] // hk * bs
    with pytest.raises(ArgumentError):
        step_slots(
            step.plan(BLOCK, 512),
            step.positions,
            bad,
            step.table,
            step.starts,
            step.lengths,
            bs,
            cache,
            cos_sin,
            (hq, hk, d),
        )
