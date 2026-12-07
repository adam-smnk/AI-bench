"""Tests for the Helion kernels of vLLM's CPU ops that update a state in place
(``helion_mlir_cpu_utils.vllm_state_ops``): causal conv1d decode (both ops) and
prefill, and the Gated DeltaNet decode step.

The cases are those of vLLM's own tests (``test_cpu_gdn_ops.py``,
``test_causal_conv1d.py``) plus ragged sizes that leave partial tiles, other
state layouts, pad slots and initial states. Outputs are checked against f64
with the vLLM tests' tolerances; states that vLLM's tests compare exactly are
compared exactly. The kernels compile, so these tests run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import os
import threading

import pytest
import torch
import torch.nn.functional as F

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1 to run",
)


def _ops():
    from helion_mlir_cpu_utils import vllm_state_ops

    return vllm_state_ops


def _close(got, expected, atol, rtol):
    torch.testing.assert_close(got.double(), expected, atol=atol, rtol=rtol)


# --- causal conv1d, one decode step --------------------------------------------------------


def _conv_update64(x, state, weight, bias, idx, silu, pad=None):
    """Output and the whole state after the step, in f64 (state: as stored)."""
    state = state.clone()
    width = weight.size(1)
    rows = [r for r in range(x.size(0)) if pad is None or int(idx[r]) != pad]
    out = x.double().clone()
    for r in rows:
        window = torch.cat([state[int(idx[r])].double(), x[r].double()[:, None]], dim=1)
        y = (window * weight.double()).sum(-1)
        if bias is not None:
            y = y + bias.double()
        out[r] = F.silu(y) if silu else y
        state[int(idx[r])] = window[:, 1:].to(state.dtype)
    assert window.size(1) == width
    return out, state


def _sd_state(slots, dim, width):
    """vLLM's KV-cache layout: [slots, width - 1, dim] seen as [slots, dim, width - 1]."""
    return torch.randn(slots, width - 1, dim, dtype=torch.bfloat16).transpose(1, 2)


# vLLM's test_conv_update_cpp_matches_torch (batch 1, 3, 5; dims 32, 96, 8192)
# and dims off the tiles.
@kernel_test
@pytest.mark.parametrize("batch", [1, 3, 5])
@pytest.mark.parametrize(
    "dim, has_bias, silu",
    [(32, False, False), (32, True, True), (96, False, True), (96, True, False),
     (8192, False, True), (8192, True, True), (8200, True, True), (40, True, False)],
)
def test_conv_update(batch, dim, has_bias, silu):
    """Test output and state, three steps on the slots in reverse order, as
    vLLM's test does, in a padded storage whose other rows stay as they are."""
    torch.manual_seed(0)
    weight = torch.randn(dim, 4, dtype=torch.bfloat16)
    bias = torch.randn(dim, dtype=torch.bfloat16) if has_bias else None
    idx = torch.arange(batch, 0, -1, dtype=torch.int32)
    storage = torch.randn(batch + 2, 5, dim, dtype=torch.bfloat16)
    state = storage[:, :3].transpose(1, 2)
    for _ in range(3):
        x = torch.randn(batch, dim, dtype=torch.bfloat16)
        before = storage.clone()
        out64, state64 = _conv_update64(x, state, weight, bias, idx, silu)
        out = _ops().causal_conv1d_update(x, state, weight, bias, silu, idx)
        assert out.dtype == torch.bfloat16 and out.shape == x.shape
        _close(out, out64, 1e-2, 1e-2)
        assert torch.equal(state, state64)
        assert torch.equal(storage[:, 3:], before[:, 3:])


# vLLM's test_causal_conv1d_update (batch 2, dims 2048, 2064, 4096, widths 4
# and 7, slots from 1), a pad slot, and a state in the other layout.
@kernel_test
@pytest.mark.parametrize("dim", [2048, 2064, 4096, 40])
@pytest.mark.parametrize("width", [4, 7, 2])
@pytest.mark.parametrize("has_bias, silu", [(False, False), (True, True)])
def test_conv_update_vec(dim, width, has_bias, silu):
    """Test output (vLLM's tolerance: rtol 1e-2, atol 5e-2) and the state
    exactly; x of three dims comes back with three."""
    torch.manual_seed(0)
    x = torch.randn(2, dim, 1, dtype=torch.bfloat16)
    state = torch.randn(3, dim, width - 1, dtype=torch.bfloat16)
    weight = torch.randn(dim, width, dtype=torch.bfloat16)
    bias = torch.randn(dim, dtype=torch.bfloat16) if has_bias else None
    idx = torch.arange(1, 3, dtype=torch.int32)
    out64, state64 = _conv_update64(x[..., 0], state, weight, bias, idx, silu, pad=0)
    out = _ops().causal_conv1d_update_vec(
        x, state, weight, bias, "silu" if silu else None, idx, pad_slot_id=0
    )
    assert out.shape == x.shape
    _close(out[..., 0], out64, 5e-2, 1e-2)
    assert torch.equal(state, state64)


@kernel_test
@pytest.mark.parametrize("sd_layout", [False, True])
def test_conv_update_packed_weight(sd_layout):
    """A weight packed once (``causal_conv1d_weight_pack``) gives what the
    unpacked one does, in both state layouts."""
    torch.manual_seed(0)
    x = torch.randn(4, 200, dtype=torch.bfloat16)
    weight = torch.randn(200, 4, dtype=torch.bfloat16)
    bias = torch.randn(200, dtype=torch.bfloat16)
    idx = torch.tensor([3, 0, 5, 1], dtype=torch.int32)
    state = _sd_state(6, 200, 4) if sd_layout else torch.randn(6, 200, 3, dtype=torch.bfloat16)
    twin = state.clone()
    packed = _ops().causal_conv1d_weight_pack(weight)
    assert packed.shape == (4, 200) and packed.is_contiguous()
    out = _ops().causal_conv1d_update(x, state, packed, bias, True, idx, is_weight_packed=True)
    ref = _ops().causal_conv1d_update(x, twin, weight, bias, True, idx)
    assert torch.equal(out, ref)
    assert torch.equal(state, twin)


@kernel_test
def test_conv_update_vec_pad_slot():
    """A row at the pad slot outputs x and leaves every state alone."""
    torch.manual_seed(0)
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    state = torch.randn(4, 64, 3, dtype=torch.bfloat16)
    weight = torch.randn(64, 4, dtype=torch.bfloat16)
    idx = torch.tensor([2, 0, 3], dtype=torch.int32)
    out64, state64 = _conv_update64(x, state, weight, None, idx, True, pad=0)
    out = _ops().causal_conv1d_update_vec(x, state, weight, None, "silu", idx, pad_slot_id=0)
    assert torch.equal(out[1], x[1])
    _close(out, out64, 5e-2, 1e-2)
    assert torch.equal(state, state64)


def _multi64(x, state, weight, bias, idx, accepted, silu):
    """vLLM's _ref_causal_conv1d_update_cpu_multi in f64: the history starts at
    column accepted - 1; the state keeps its columns from accepted on, then x."""
    state = state.clone()
    batch, tokens, dim = x.shape
    length = state.size(2)
    out = torch.empty(x.shape, dtype=torch.float64)
    for i in range(batch):
        slot, offset = int(idx[i]), int(accepted[i]) - 1
        seq = x[i].double().t()
        window = torch.cat([state[slot, :, offset:offset + 3].double(), seq], dim=1)
        y = F.conv1d(window[None], weight.double()[:, None],
                     None if bias is None else bias.double(), groups=dim)[0]
        out[i] = (F.silu(y) if silu else y).t()
        keep = state[slot, :, offset + 1:offset + 1 + length - tokens]
        state[slot] = torch.cat([keep, x[i].t().to(state.dtype)], dim=1)
    return out, state


# vLLM's test_causal_conv1d_update_cpu_multi_token_matches_python shapes.
@kernel_test
@pytest.mark.parametrize(
    "batch, tokens, accepted, has_bias, silu",
    [(1, 1, [1], True, True), (4, 4, [1, 2, 3, 4], False, True), (4, 16, [16, 10, 5, 1], True, False)],
)
def test_conv_update_multi_token(batch, tokens, accepted, has_bias, silu):
    """Speculative decode: 3D x with num_accepted_tokens, slot-major state of
    tokens + 2 columns; output within 1e-2 of f64, state exact."""
    torch.manual_seed(0)
    dim = 96
    x = torch.rand(batch, tokens, dim, dtype=torch.bfloat16)
    weight = torch.rand(dim, 4, dtype=torch.bfloat16)
    bias = torch.rand(dim, dtype=torch.bfloat16) if has_bias else None
    idx = torch.arange(batch - 1, -1, -1, dtype=torch.int32)
    acc = torch.tensor(accepted, dtype=torch.int32)
    state = _sd_state(batch, dim, tokens + 3)
    out64, state64 = _multi64(x, state, weight, bias, idx, acc, silu)
    out = _ops().causal_conv1d_update(x, state, weight, bias, silu, idx, num_accepted_tokens=acc)
    _close(out, out64, 1e-2, 1e-2)
    assert torch.equal(state, state64)


@kernel_test
def test_conv_update_multi_token_refuses_bad_counts():
    """Counts outside [1, seqlen] are refused, as by vLLM."""
    x = torch.zeros(1, 16, 96, dtype=torch.bfloat16)
    state = _sd_state(1, 96, 19)
    for n in (0, 17):
        with pytest.raises(RuntimeError, match="num_accepted_tokens must be in.*seqlen"):
            _ops().causal_conv1d_update(
                x, state, torch.zeros(96, 4, dtype=torch.bfloat16), None, True,
                torch.tensor([0], dtype=torch.int32), num_accepted_tokens=torch.tensor([n], dtype=torch.int32),
            )


@kernel_test
def test_conv_update_wide_state():
    """A slot-major state wider than width - 1: the first width - 1 columns as
    with a narrow one, the rest untouched."""
    torch.manual_seed(0)
    x = torch.rand(3, 128, dtype=torch.bfloat16)
    weight = torch.rand(128, 4, dtype=torch.bfloat16)
    idx = torch.tensor([2, 0, 1], dtype=torch.int32)
    narrow = _sd_state(3, 128, 4)
    wide = _sd_state(3, 128, 9)
    wide[:, :, :3].copy_(narrow)
    wide[:, :, 3:].fill_(7)
    out_n = _ops().causal_conv1d_update(x, narrow, weight, None, True, idx)
    out_w = _ops().causal_conv1d_update(x, wide, weight, None, True, idx)
    assert torch.equal(out_w, out_n)
    assert torch.equal(wide[:, :, :3], narrow)
    assert (wide[:, :, 3:] == 7).all()


@kernel_test
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_conv_update_vec_tokens_and_padding(dtype):
    """vLLM's test_causal_conv1d_update_with_batch_gather: 3 tokens a row,
    slot-major states, width 3, padded rows at the null slot 0."""
    torch.manual_seed(0)
    dim, width = 2064, 3
    x = torch.randn(8, 3, dim, dtype=dtype).transpose(1, 2)
    state = torch.randn(30, width - 1, dim, dtype=dtype).transpose(1, 2)
    weight = torch.randn(dim, width, dtype=dtype)
    idx = torch.tensor([5, 17, 2, 0, 0, 0, 0, 0], dtype=torch.int32)
    before = state.clone()
    out = _ops().causal_conv1d_update_vec(x, state, weight, None, "silu", idx, pad_slot_id=0)
    expected = x.double().clone()
    for r in range(3):
        slot = int(idx[r])
        seq = torch.cat([before[slot].double(), x[r].double()], dim=1)
        expected[r] = F.silu(F.conv1d(seq[None], weight.double()[:, None], groups=dim)[0, :, -3:])
        before[slot] = seq[:, -(width - 1):].to(dtype)
    atol, rtol = (5e-2, 1e-2) if dtype == torch.bfloat16 else (1e-3, 3e-4)
    _close(out, expected, atol, rtol)
    assert torch.equal(state, before)


# --- causal conv1d, prefill -----------------------------------------------------------------


def _conv_fwd64(x, weight, bias, state, starts, slots, init, silu=True):
    out = torch.empty(x.shape, dtype=torch.float64)
    new = state.clone()
    width = weight.size(1)
    for s in range(slots.numel()):
        a, b = int(starts[s]), int(starts[s + 1])
        before = state[int(slots[s])].double() if init[s] else torch.zeros(x.size(1), width - 1, dtype=torch.float64)
        seq = torch.cat([before, x[a:b].double().t()], dim=1)
        y = F.conv1d(seq[None], weight.double()[:, None], bias.double() if bias is not None else None,
                     groups=x.size(1))[0, :, -(b - a):] if b > a else torch.empty(x.size(1), 0, dtype=torch.float64)
        out[a:b] = (F.silu(y) if silu else y).t()
        new[int(slots[s])] = seq[:, -(width - 1):].to(state.dtype)
    return out, new


def _starts(lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)


# vLLM's CONV_EQUIV_SEQ_LENS (dim 128, width 4, no initial state), with both
# state layouts; then initial states, empty and short sequences, other slots.
@kernel_test
@pytest.mark.parametrize(
    "lengths", [[1], [7], [64], [65], [1, 2, 3], [63, 64, 65], [128, 129]]
)
@pytest.mark.parametrize("sd_layout", [False, True])
def test_conv_fwd(lengths, sd_layout):
    """Test output (vLLM's 1e-2) and the final states exactly."""
    torch.manual_seed(0)
    tokens, n = sum(lengths), len(lengths)
    x = torch.rand(tokens, 128, dtype=torch.bfloat16)
    weight = torch.rand(128, 4, dtype=torch.bfloat16)
    bias = torch.rand(128, dtype=torch.bfloat16)
    state = _sd_state(n, 128, 4) if sd_layout else torch.randn(n, 128, 3, dtype=torch.bfloat16)
    starts, slots, init = _starts(lengths), torch.arange(n, dtype=torch.int32), torch.zeros(n, dtype=torch.bool)
    out64, state64 = _conv_fwd64(x, weight, bias, state, starts, slots, init)
    out = _ops().causal_conv1d_fwd(x.t(), weight, bias, state, starts, slots, init, True)
    assert out.shape == (128, tokens) and out.stride() == (1, 128)
    _close(out.t(), out64, 1e-2, 1e-2)
    assert torch.equal(state, state64)


@kernel_test
@pytest.mark.parametrize("lengths", [[2, 0, 5, 1, 40], [3, 3], [33]])
@pytest.mark.parametrize("dim", [128, 48])
def test_conv_fwd_initial_states(lengths, dim):
    """Sequences after their initial state (every other one), shorter than
    the window, empty, at slots in another order; no bias, no SiLU."""
    torch.manual_seed(0)
    tokens, n = sum(lengths), len(lengths)
    x = torch.randn(tokens, dim, dtype=torch.bfloat16)
    weight = torch.randn(dim, 4, dtype=torch.bfloat16)
    state = torch.randn(n + 2, dim, 3, dtype=torch.bfloat16)
    starts = _starts(lengths)
    slots = torch.randperm(n + 2)[:n].to(torch.int32)
    init = torch.arange(n) % 2 == 0
    out64, state64 = _conv_fwd64(x, weight, None, state, starts, slots, init, silu=False)
    out = _ops().causal_conv1d_fwd(x.t(), weight, None, state, starts, slots, init, False)
    _close(out.t(), out64, 1e-2, 1e-2)
    assert torch.equal(state, state64)


# --- Gated DeltaNet decode --------------------------------------------------------------------


def _gdn64(q, k, v, a, b, A_log, dt_bias, state, idx):
    """Out [batch, 1, heads, V] and the new states [batch, heads, K, V] in f64."""
    d = lambda t: t.double()
    x = d(a) + d(dt_bias)
    g = -torch.exp(d(A_log)) * torch.where(x > 20, x, torch.log1p(torch.exp(x)))
    beta = torch.sigmoid(d(b))
    group = v.size(2) // q.size(2)
    norm = lambda t: t / torch.sqrt((t * t).sum(-1, keepdim=True) + 1e-5)
    qn = norm(d(q[0])).repeat_interleave(group, 1) * q.size(-1) ** -0.5
    kn = norm(d(k[0])).repeat_interleave(group, 1)
    s = d(state[idx.long()]) * g.exp()[..., None, None]
    delta = (d(v[0]) - (s * kn[..., None]).sum(2)) * beta[..., None]
    s = s + kn[..., None] * delta[:, :, None, :]
    return (s * qn[..., None]).sum(2)[:, None], s


# vLLM's decode cases (batch 1, 3, 5; heads (2, 4), (4, 4); dims (32, 32),
# (64, 32); f32 state, and bf16 and f16 at one shape) plus V off a power of 2
# and wider heads.
@kernel_test
@pytest.mark.parametrize(
    "batch, heads, dims, state_dtype",
    [(b, h, d, torch.float32) for b in (1, 3, 5) for h in ((2, 4), (4, 4)) for d in ((32, 32), (64, 32))]
    + [(3, (2, 4), (32, 32), torch.bfloat16), (3, (2, 4), (32, 32), torch.float16),
       (2, (2, 6), (64, 48), torch.float32), (4, (16, 32), (128, 128), torch.bfloat16)],
)
def test_gdn_decode(batch, heads, dims, state_dtype):
    """Test out and the indexed states within vLLM's 1e-2 of f64, other
    slots untouched."""
    torch.manual_seed(12345)
    (hq, hv), (kd, vd) = heads, dims
    q, k = (torch.rand(1, batch, hq, kd, dtype=torch.bfloat16) for _ in range(2))
    v = torch.rand(1, batch, hv, vd, dtype=torch.bfloat16)
    a, b = (torch.rand(batch, hv, dtype=torch.bfloat16) for _ in range(2))
    A_log, dt_bias = torch.rand(hv), torch.rand(hv, dtype=torch.bfloat16)
    state = torch.rand(batch + 2, hv, kd, vd).to(state_dtype)
    idx = torch.randperm(batch + 2)[:batch].to(torch.int32)
    cu = torch.arange(batch + 1, dtype=torch.int32)
    before = state.clone()
    out64, state64 = _gdn64(q, k, v, a, b, A_log, dt_bias, state, idx)
    out = _ops().fused_sigmoid_gating_delta_rule_update(
        A_log, dt_bias, q, k, v, a, b, state, idx, cu, True
    )
    assert out.shape == (batch, 1, hv, vd) and out.dtype == torch.bfloat16
    _close(out, out64, 1e-2, 1e-2)
    _close(state[idx.long()], state64, 1e-2, 1e-2)
    others = [i for i in range(batch + 2) if i not in idx.tolist()]
    assert torch.equal(state[others], before[others])


# --- the wrappers ----------------------------------------------------------------------------


def _conv_case():
    torch.manual_seed(0)
    x = torch.randn(3, 96, dtype=torch.bfloat16)
    weight = torch.randn(96, 4, dtype=torch.bfloat16)
    return x, weight, torch.arange(3, dtype=torch.int32)


@kernel_test
def test_wrappers_refuse_mismatches():
    """Shapes and dtypes the kernels don't take are refused, not computed."""
    ops = _ops()
    x, weight, idx = _conv_case()
    state = torch.randn(4, 96, 3, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="weight"):
        ops.causal_conv1d_update(x, state, weight[:64], None, True, idx)
    with pytest.raises(ValueError, match="dtype"):
        ops.causal_conv1d_update(x, state.float(), weight, None, True, idx)
    with pytest.raises(ValueError, match="int32"):
        ops.causal_conv1d_update(x, state, weight, None, True, idx.long())
    with pytest.raises(ValueError, match="width - 1"):
        ops.causal_conv1d_update(x, state[..., :2], weight, None, True, idx)
    with pytest.raises(RuntimeError, match="num_accepted_tokens is required"):
        ops.causal_conv1d_update(x[:, None], state, weight, None, True, idx)
    with pytest.raises(ValueError, match="transposed"):
        ops.causal_conv1d_fwd(x.t().contiguous(), weight, None, state, _starts([3]),
                              idx[:1], torch.zeros(1, dtype=torch.bool), True)
    q = torch.rand(2, 3, 2, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="one token"):
        ops.fused_sigmoid_gating_delta_rule_update(
            torch.rand(4), torch.rand(4, dtype=torch.bfloat16), q, q,
            torch.rand(2, 3, 4, 32, dtype=torch.bfloat16), torch.rand(3, 4, dtype=torch.bfloat16),
            torch.rand(3, 4, dtype=torch.bfloat16), torch.rand(3, 4, 32, 32), idx,
            torch.arange(4, dtype=torch.int32), True)


@kernel_test
def test_refusals_are_runtime_errors_as_vllms():
    """vLLM's checks raise RuntimeError; ours raise an error that is both."""
    ops = _ops()
    x, weight, idx = _conv_case()
    state = torch.randn(4, 96, 3, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="dtype"):
        ops.causal_conv1d_update(x, state.float(), weight, None, True, idx)
    # x of another rank is refused before it is transposed.
    with pytest.raises(RuntimeError, match="transposed"):
        ops.causal_conv1d_fwd(x[None], weight, None, state, _starts([3]),
                              idx[:1], torch.zeros(1, dtype=torch.bool), True)


@kernel_test
def test_missing_indices_mean_row_order():
    """As vLLM's ops: no state indices means row (sequence) b uses slot b,
    no ``has_initial_state`` means none."""
    ops = _ops()
    x, weight, idx = _conv_case()
    state = torch.randn(4, 96, 3, dtype=torch.bfloat16)
    s1, s2 = state.clone(), state.clone()
    out1 = ops.causal_conv1d_update(x, s1, weight, None, True, None)
    out2 = ops.causal_conv1d_update(x, s2, weight, None, True, idx)
    assert torch.equal(out1, out2) and torch.equal(s1, s2)
    xt = torch.randn(5, 96, dtype=torch.bfloat16)
    starts = _starts([2, 3])
    s1, s2 = state.clone(), state.clone()
    out1 = ops.causal_conv1d_fwd(xt.t(), weight, None, s1, starts, None, None, True)
    out2 = ops.causal_conv1d_fwd(xt.t(), weight, None, s2, starts, idx[:2],
                                 torch.zeros(2, dtype=torch.bool), True)
    assert torch.equal(out1, out2) and torch.equal(s1, s2)


@kernel_test
def test_empty_inputs_as_vllms():
    """No rows (GDN) or no tokens (prefill) give empty outputs as vLLM's ops;
    an empty prefill zeroes the states of sequences without an initial state
    and keeps the others."""
    ops = _ops()
    q = torch.rand(1, 0, 2, 32, dtype=torch.bfloat16)
    state = torch.rand(3, 4, 32, 32)
    before = state.clone()
    out = ops.fused_sigmoid_gating_delta_rule_update(
        torch.rand(4), torch.rand(4), q, q, torch.rand(1, 0, 4, 32, dtype=torch.bfloat16),
        torch.rand(0, 4, dtype=torch.bfloat16), torch.rand(0, 4, dtype=torch.bfloat16), state,
        torch.zeros(0, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), True)
    assert out.shape == (0, 1, 4, 32) and torch.equal(state, before)
    _, weight, _ = _conv_case()
    conv = torch.randn(4, 96, 3, dtype=torch.bfloat16)
    kept = conv.clone()
    x = torch.randn(0, 96, dtype=torch.bfloat16)
    out = ops.causal_conv1d_fwd(x.t(), weight, None, conv, torch.zeros(3, dtype=torch.int32),
                                torch.tensor([3, 1], dtype=torch.int32),
                                torch.tensor([True, False]), True)
    assert out.shape == (96, 0)
    assert torch.equal(conv[3], kept[3]) and not conv[1].any()
    assert torch.equal(conv[[0, 2]], kept[[0, 2]])


@kernel_test
def test_conv_update_vec_converts_as_vllms():
    """vLLM's argument order (``query_start_loc`` before ``pad_slot_id``,
    unused); a state or weight of another dtype is converted and the state's
    update copied back; int64 indices are taken."""
    ops = _ops()
    torch.manual_seed(3)
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    weight = torch.randn(64, 4, dtype=torch.bfloat16)
    idx = torch.tensor([1, 2], dtype=torch.int32)
    state = torch.randn(3, 64, 3, dtype=torch.bfloat16)
    s_ref = state.clone()
    out_ref = ops.causal_conv1d_update_vec(x, s_ref, weight, None, "silu", idx, None, 0)
    s32 = state.float()
    out = ops.causal_conv1d_update_vec(x, s32, weight.float(), None, "silu", idx.long(), None, 0)
    assert out.dtype == x.dtype and s32.dtype == torch.float32
    assert torch.equal(out, out_ref)
    assert torch.equal(s32, s_ref.float())


@kernel_test
def test_wrappers_after_a_refused_call_and_across_modes():
    """A refused call changes nothing for later ones; calls work inside and
    outside inference mode, in both orders, on the prepared path, and never
    return the same output tensor twice."""
    ops = _ops()
    x, weight, idx = _conv_case()
    state = torch.randn(4, 96, 3, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        ops.causal_conv1d_update(x, state, weight.float(), None, True, idx)
    outs = []
    for mode in (True, False, True, False):
        with torch.inference_mode(mode):
            s = state.clone()
            out64, state64 = _conv_update64(x, s, weight, None, idx, True)
            out = ops.causal_conv1d_update(x, s, weight, None, True, idx)
            _close(out, out64, 1e-2, 1e-2)
            assert torch.equal(s, state64)
            outs.append(out)
    assert len({o.data_ptr() for o in outs}) == len(outs)
    assert outs[1].is_inference() is False


@kernel_test
def test_two_threads_on_one_kernel():
    """Calls from two threads on the same prepared kernel, each on its own
    state, give each thread its own results."""
    ops = _ops()
    torch.manual_seed(0)
    weight = torch.randn(2048, 4, dtype=torch.bfloat16)
    idx = torch.arange(2, dtype=torch.int32)
    ops.causal_conv1d_update(torch.randn(2, 2048, dtype=torch.bfloat16),
                             torch.randn(2, 2048, 3, dtype=torch.bfloat16), weight, None, True, idx)
    errors = []

    def work(seed):
        g = torch.Generator().manual_seed(seed)
        for _ in range(50):
            x = torch.randn(2, 2048, generator=g).bfloat16()
            s = torch.randn(2, 2048, 3, generator=g).bfloat16()
            out64, state64 = _conv_update64(x, s, weight, None, idx, True)
            out = ops.causal_conv1d_update(x, s, weight, None, True, idx)
            if not (torch.equal(s, state64) and (out.double() - out64).abs().max() < 5e-2):
                errors.append(seed)

    threads = [threading.Thread(target=work, args=(seed,)) for seed in (1, 2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
