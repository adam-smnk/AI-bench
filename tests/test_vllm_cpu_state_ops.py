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
    [
        (32, False, False),
        (32, True, True),
        (96, False, True),
        (96, True, False),
        (8192, False, True),
        (8192, True, True),
        (8200, True, True),
        (40, True, False),
    ],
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
    state = (
        _sd_state(6, 200, 4)
        if sd_layout
        else torch.randn(6, 200, 3, dtype=torch.bfloat16)
    )
    twin = state.clone()
    packed = _ops().causal_conv1d_weight_pack(weight)
    assert packed.shape == (4, 200) and packed.is_contiguous()
    out = _ops().causal_conv1d_update(
        x, state, packed, bias, True, idx, is_weight_packed=True
    )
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
    out = _ops().causal_conv1d_update_vec(
        x, state, weight, None, "silu", idx, pad_slot_id=0
    )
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
        window = torch.cat([state[slot, :, offset : offset + 3].double(), seq], dim=1)
        y = F.conv1d(
            window[None],
            weight.double()[:, None],
            None if bias is None else bias.double(),
            groups=dim,
        )[0]
        out[i] = (F.silu(y) if silu else y).t()
        keep = state[slot, :, offset + 1 : offset + 1 + length - tokens]
        state[slot] = torch.cat([keep, x[i].t().to(state.dtype)], dim=1)
    return out, state


# vLLM's test_causal_conv1d_update_cpu_multi_token_matches_python shapes.
@kernel_test
@pytest.mark.parametrize(
    "batch, tokens, accepted, has_bias, silu",
    [
        (1, 1, [1], True, True),
        (4, 4, [1, 2, 3, 4], False, True),
        (4, 16, [16, 10, 5, 1], True, False),
    ],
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
    out = _ops().causal_conv1d_update(
        x, state, weight, bias, silu, idx, num_accepted_tokens=acc
    )
    _close(out, out64, 1e-2, 1e-2)
    assert torch.equal(state, state64)


@kernel_test
def test_conv_update_multi_token_refuses_bad_counts():
    """Counts outside [1, seqlen] are refused, as by vLLM."""
    x = torch.zeros(1, 16, 96, dtype=torch.bfloat16)
    state = _sd_state(1, 96, 19)
    for n in (0, 17):
        with pytest.raises(
            RuntimeError, match="num_accepted_tokens must be in.*seqlen"
        ):
            _ops().causal_conv1d_update(
                x,
                state,
                torch.zeros(96, 4, dtype=torch.bfloat16),
                None,
                True,
                torch.tensor([0], dtype=torch.int32),
                num_accepted_tokens=torch.tensor([n], dtype=torch.int32),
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
    out = _ops().causal_conv1d_update_vec(
        x, state, weight, None, "silu", idx, pad_slot_id=0
    )
    expected = x.double().clone()
    for r in range(3):
        slot = int(idx[r])
        seq = torch.cat([before[slot].double(), x[r].double()], dim=1)
        expected[r] = F.silu(
            F.conv1d(seq[None], weight.double()[:, None], groups=dim)[0, :, -3:]
        )
        before[slot] = seq[:, -(width - 1) :].to(dtype)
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
        before = (
            state[int(slots[s])].double()
            if init[s]
            else torch.zeros(x.size(1), width - 1, dtype=torch.float64)
        )
        seq = torch.cat([before, x[a:b].double().t()], dim=1)
        y = (
            F.conv1d(
                seq[None],
                weight.double()[:, None],
                bias.double() if bias is not None else None,
                groups=x.size(1),
            )[0, :, -(b - a) :]
            if b > a
            else torch.empty(x.size(1), 0, dtype=torch.float64)
        )
        out[a:b] = (F.silu(y) if silu else y).t()
        new[int(slots[s])] = seq[:, -(width - 1) :].to(state.dtype)
    return out, new


def _starts(lengths):
    return torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32
    )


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
    state = (
        _sd_state(n, 128, 4)
        if sd_layout
        else torch.randn(n, 128, 3, dtype=torch.bfloat16)
    )
    starts, slots, init = (
        _starts(lengths),
        torch.arange(n, dtype=torch.int32),
        torch.zeros(n, dtype=torch.bool),
    )
    out64, state64 = _conv_fwd64(x, weight, bias, state, starts, slots, init)
    out = _ops().causal_conv1d_fwd(
        x.t(), weight, bias, state, starts, slots, init, True
    )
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
    out64, state64 = _conv_fwd64(
        x, weight, None, state, starts, slots, init, silu=False
    )
    out = _ops().causal_conv1d_fwd(
        x.t(), weight, None, state, starts, slots, init, False
    )
    _close(out.t(), out64, 1e-2, 1e-2)
    assert torch.equal(state, state64)


# --- Gated DeltaNet decode --------------------------------------------------------------------


def _gdn64(q, k, v, a, b, A_log, dt_bias, state, idx):
    """Out [batch, 1, heads, V] and the new states [batch, heads, K, V] in f64."""

    def d(t):
        return t.double()

    x = d(a) + d(dt_bias)
    g = -torch.exp(d(A_log)) * torch.where(x > 20, x, torch.log1p(torch.exp(x)))
    beta = torch.sigmoid(d(b))
    group = v.size(2) // q.size(2)

    def norm(t):
        return t / torch.sqrt((t * t).sum(-1, keepdim=True) + 1e-5)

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
    [
        (b, h, d, torch.float32)
        for b in (1, 3, 5)
        for h in ((2, 4), (4, 4))
        for d in ((32, 32), (64, 32))
    ]
    + [
        (3, (2, 4), (32, 32), torch.bfloat16),
        (3, (2, 4), (32, 32), torch.float16),
        (2, (2, 6), (64, 48), torch.float32),
        (4, (16, 32), (128, 128), torch.bfloat16),
    ],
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
        ops.causal_conv1d_fwd(
            x.t().contiguous(),
            weight,
            None,
            state,
            _starts([3]),
            idx[:1],
            torch.zeros(1, dtype=torch.bool),
            True,
        )
    q = torch.rand(2, 3, 2, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="one token"):
        ops.fused_sigmoid_gating_delta_rule_update(
            torch.rand(4),
            torch.rand(4, dtype=torch.bfloat16),
            q,
            q,
            torch.rand(2, 3, 4, 32, dtype=torch.bfloat16),
            torch.rand(3, 4, dtype=torch.bfloat16),
            torch.rand(3, 4, dtype=torch.bfloat16),
            torch.rand(3, 4, 32, 32),
            idx,
            torch.arange(4, dtype=torch.int32),
            True,
        )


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
        ops.causal_conv1d_fwd(
            x[None],
            weight,
            None,
            state,
            _starts([3]),
            idx[:1],
            torch.zeros(1, dtype=torch.bool),
            True,
        )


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
    out2 = ops.causal_conv1d_fwd(
        xt.t(),
        weight,
        None,
        s2,
        starts,
        idx[:2],
        torch.zeros(2, dtype=torch.bool),
        True,
    )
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
        torch.rand(4),
        torch.rand(4),
        q,
        q,
        torch.rand(1, 0, 4, 32, dtype=torch.bfloat16),
        torch.rand(0, 4, dtype=torch.bfloat16),
        torch.rand(0, 4, dtype=torch.bfloat16),
        state,
        torch.zeros(0, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        True,
    )
    assert out.shape == (0, 1, 4, 32) and torch.equal(state, before)
    _, weight, _ = _conv_case()
    conv = torch.randn(4, 96, 3, dtype=torch.bfloat16)
    kept = conv.clone()
    x = torch.randn(0, 96, dtype=torch.bfloat16)
    out = ops.causal_conv1d_fwd(
        x.t(),
        weight,
        None,
        conv,
        torch.zeros(3, dtype=torch.int32),
        torch.tensor([3, 1], dtype=torch.int32),
        torch.tensor([True, False]),
        True,
    )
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
    out = ops.causal_conv1d_update_vec(
        x, s32, weight.float(), None, "silu", idx.long(), None, 0
    )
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
    ops.causal_conv1d_update(
        torch.randn(2, 2048, dtype=torch.bfloat16),
        torch.randn(2, 2048, 3, dtype=torch.bfloat16),
        weight,
        None,
        True,
        idx,
    )
    errors = []

    def work(seed):
        g = torch.Generator().manual_seed(seed)
        for _ in range(50):
            x = torch.randn(2, 2048, generator=g).bfloat16()
            s = torch.randn(2, 2048, 3, generator=g).bfloat16()
            out64, state64 = _conv_update64(x, s, weight, None, idx, True)
            out = ops.causal_conv1d_update(x, s, weight, None, True, idx)
            if not (
                torch.equal(s, state64) and (out.double() - out64).abs().max() < 5e-2
            ):
                errors.append(seed)

    threads = [threading.Thread(target=work, args=(seed,)) for seed in (1, 2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# --- index ranges --------------------------------------------------------------------------


def _guarded(shape, dtype, generator):
    """A tensor of ``shape`` and the parent it is the middle of, two guard rows
    on each side (dim 0): an index up to two past either end of the tensor
    lands in a guard, so a write there shows without leaving the parent."""
    parent = torch.randn(shape[0] + 4, *shape[1:], generator=generator).to(dtype)
    return parent[2:-2], parent


def _index_case(op, g):
    """``run(indices, starts)`` of the op on a state of 4 slots, the indices
    and (prefill only) the sequence starts it takes in range."""
    ops = _ops()
    x = torch.randn(3, 96, generator=g).bfloat16()
    weight = torch.randn(96, 4, generator=g).bfloat16()
    if op in ("update", "update_vec", "fwd"):
        state, parent = _guarded((4, 96, 3), torch.bfloat16, g)
    if op == "update":
        return (
            parent,
            (
                lambda idx, _: ops.causal_conv1d_update(
                    x, state, weight, None, True, idx
                )
            ),
            torch.tensor([3, -1, 0], dtype=torch.int32),
            None,
        )
    if op == "update_vec":
        return (
            parent,
            (
                lambda idx, _: ops.causal_conv1d_update_vec(
                    x, state, weight, None, "silu", idx
                )
            ),
            torch.tensor([3, 0, 1], dtype=torch.int32),
            None,
        )
    if op == "fwd":
        xt = torch.randn(5, 96, generator=g).bfloat16()
        init = torch.tensor([True, False])
        return (
            parent,
            (
                lambda idx, starts: ops.causal_conv1d_fwd(
                    xt.t(), weight, None, state, starts, idx, init, True
                )
            ),
            torch.tensor([3, 0], dtype=torch.int32),
            _starts([2, 3]),
        )
    q, k = (torch.rand(1, 3, 2, 32, generator=g).bfloat16() for _ in range(2))
    v = torch.rand(1, 3, 4, 32, generator=g).bfloat16()
    a, b = (torch.rand(3, 4, generator=g).bfloat16() for _ in range(2))
    A_log, dt_bias = torch.rand(4, generator=g), torch.rand(4, generator=g).bfloat16()
    state, parent = _guarded((4, 4, 32, 32), torch.float32, g)
    cu = torch.arange(4, dtype=torch.int32)
    return (
        parent,
        (
            lambda idx, _: ops.fused_sigmoid_gating_delta_rule_update(
                A_log, dt_bias, q, k, v, a, b, state, idx, cu, True
            )
        ),
        torch.tensor([3, 0, 2], dtype=torch.int32),
        None,
    )


@kernel_test
@pytest.mark.parametrize("op", ["update", "update_vec", "fwd", "gdn"])
@pytest.mark.parametrize(
    "bad", ["past-end", "negative", "starts-decreasing", "starts-past-end"]
)
def test_indices_out_of_range_raise(op, bad):
    """State indices outside ``[0, slots)`` (but for the pad slot, -1 for
    ``causal_conv1d_update``, 0 for the Mamba op) and prefill starts that
    decrease or pass the tokens raise IndexError (also a ValueError and a
    RuntimeError) and write nothing: on the first call (the checked path)
    and on a call after a good one (the prepared path)."""
    if bad.startswith("starts") and op != "fwd":
        pytest.skip("only the prefill takes sequence starts")
    g = torch.Generator().manual_seed(7)
    parent, run, idx, starts = _index_case(op, g)
    bad_idx, bad_starts = idx.clone(), starts
    if bad == "past-end":
        bad_idx[0] = 4
    elif bad == "negative":
        bad_idx[0] = -2 if op == "update" else -1
    elif bad == "starts-decreasing":
        bad_starts = torch.tensor([0, 4, 3], dtype=torch.int32)
    else:
        bad_starts = torch.tensor([0, 2, 6], dtype=torch.int32)
    for _ in range(2):  # the checked path, then the prepared one
        before = parent.clone()
        with pytest.raises(IndexError) as raised:
            run(bad_idx, bad_starts)
        assert isinstance(raised.value, ValueError) and isinstance(
            raised.value, RuntimeError
        )
        assert torch.equal(parent, before)
        run(idx, starts)  # in range at the edges: the last slot, the pad slot


@pytest.mark.parametrize("threads", [8, 32, 64, 128])
def test_channel_tiles_follow_omp_threads(monkeypatch, threads):
    """Past the one-tile size, the conv kernels' channel tiles split dim into
    about max(2 x threads, 64) tiles (OMP_NUM_THREADS): powers of 2, whole
    512-bit vectors (32 lanes as the least), at most 512 (decode) or 256
    (prefill) channels."""
    ops = _ops()
    monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
    want = max(2 * threads, 64)
    for dim in (2048, 2064, 4096, 8192, 8200):
        for (c,), top in (
            (ops._conv_update_tiles(3, dim), 512),
            (ops._conv_fwd_tiles(256, dim)[:1], 256),
        ):
            assert c & (c - 1) == 0 and 32 <= c <= top
            assert c == top or -(-dim // c) <= want  # no more tiles than wanted
            assert c == 32 or -(-dim // (c // 2)) > want  # the smallest such tile


# A state of its own (its memory starts at its first slot) right after a page no access is
# allowed to: an access at slot -1 faults. In a process of its own, so a fault fails the test
# instead of the run.
_PAD_ROWS_SCRIPT = r"""
import ctypes, mmap
import torch
from helion_mlir_cpu_utils import vllm_state_ops as ops

page = mmap.PAGESIZE
slots, dim, cols = 4, 96, 3
size = slots * dim * cols * 2
buf = mmap.mmap(-1, page + size)
libc = ctypes.CDLL(None)
libc.mprotect.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
base = ctypes.addressof(ctypes.c_char.from_buffer(buf))
assert libc.mprotect(base, page, 0) == 0  # PROT_NONE
state = torch.frombuffer(buf, dtype=torch.bfloat16, count=slots * dim * cols, offset=page)
state = state.view(slots, dim, cols)
assert state.data_ptr() == base + page and state.storage_offset() == 0
g = torch.Generator().manual_seed(5)
state.copy_(torch.randn(slots, dim, cols, generator=g).bfloat16())
weight = torch.randn(dim, 4, generator=g).bfloat16()
idx = torch.tensor([3, -1, 0], dtype=torch.int32)
for _ in range(2):  # the checked path, then the prepared one
    x = torch.randn(3, dim, generator=g).bfloat16()
    before = state.clone()
    out = ops.causal_conv1d_update(x, state, weight, None, True, idx)
    assert torch.equal(out[1], x[1]) and torch.equal(state[[1, 2]], before[[1, 2]])
    window = torch.cat([before[3].double(), x[0].double()[:, None]], dim=1)
    y = (window * weight.double()).sum(-1)
    assert (out[0].double() - y * torch.sigmoid(y)).abs().max() < 5e-2
    assert torch.equal(state[3], window[:, 1:].bfloat16())
print("pad rows ok")
"""


@kernel_test
def test_pad_rows_touch_no_state_memory():
    """Rows at the pad slot (-1, vLLM's) neither read nor write the state:
    with the state right after an inaccessible page, an access at slot -1
    would fault. (Before the kernel skipped pad rows, this backend already
    read the nearest slot inside and skipped the store, as Helion's
    reference mode does, so this passed; Helion's Triton code of that
    kernel read outside the state. The test keeps the kernel from relying
    on the clamp.)"""
    import subprocess
    import sys

    done = subprocess.run(
        [sys.executable, "-c", _PAD_ROWS_SCRIPT],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert done.returncode == 0 and "pad rows ok" in done.stdout, (
        done.returncode,
        done.stderr[-2000:],
    )


@pytest.mark.parametrize(
    "n", [3, 40]
)  # Python's min/max, then numpy's (past _FEW_INDICES)
def test_index_checks_both_forms(n):
    """The checks agree for few and many indices: in range, the pad slot
    (-1, 0, slots, or apart from the range), one past either end; starts
    nondecreasing within the tokens."""
    ops = _ops()
    assert (n <= ops._FEW_INDICES) == (n == 3)
    slots = 50
    good = torch.arange(n, dtype=torch.int32) % slots
    ops._check_slots("op", "i", good, slots)
    ops._check_slots("op", "i", good, slots, 0)  # a pad slot in the range
    for pad in (-1, slots, 99):
        with_pad = good.clone()
        with_pad[1] = pad
        ops._check_slots("op", "i", with_pad, slots, pad)
        with pytest.raises(IndexError):
            ops._check_slots("op", "i", with_pad, slots)
    for bad in (-1, slots):
        idx = good.clone()
        idx[-1] = bad
        with pytest.raises(IndexError):
            ops._check_slots("op", "i", idx, slots)
    starts = torch.arange(n + 1, dtype=torch.int32) * 2
    ops._check_starts("op", "s", starts, 2 * n)
    for bad in ("down", "low", "high"):
        s = starts.clone()
        if bad == "down":
            s[2] = s[1] - 1
        elif bad == "low":
            s[0] = -1
        else:
            s[-1] = 2 * n + 1
        with pytest.raises(IndexError):
            ops._check_starts("op", "s", s, 2 * n)
        with pytest.raises(IndexError):
            ops._check_rows("op", good, slots, s, 2 * n, ("i", "s"))
    ops._check_rows("op", good, slots, starts, 2 * n, ("i", "s"))
    with pytest.raises(IndexError):
        ops._check_rows("op", good, n // 2, starts, 2 * n, ("i", "s"))
