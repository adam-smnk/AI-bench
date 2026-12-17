"""The logits processor's final logit softcap taken into our LM head
(hmd_vllm/plugin.py, ``_softcap``), on vLLM's own LogitsProcessor with a stand-in
for our handle (no kernel). Needs vLLM: ``python -m pytest test_lm_head_softcap.py``."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from hmd_vllm import ops
from hmd_vllm import plugin

CAP, V, K = 30.0, 96, 16


class Handle:
    """PrepackedLinear's softcap contract in torch (f64, so that capping in
    the handle and in vLLM's three ops agree to rounding)."""

    def __init__(self, weight, softcap=None):
        self.weight, self.softcap = weight, softcap

    def with_softcap(self, softcap):
        return Handle(self.weight, softcap)

    def __call__(self, x, bias=None):
        out = x @ self.weight.T
        if bias is not None:
            out = out + bias
        return (
            out
            if self.softcap is None
            else torch.tanh(out / self.softcap) * self.softcap
        )


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    """vLLM's config for the processor; our forward put in and taken out again;
    the handle lists of this test only."""
    from vllm.config import VllmConfig
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    monkeypatch.setattr(LogitsProcessor, "forward", LogitsProcessor.forward)
    monkeypatch.setattr(ops, "LINEARS", [])
    monkeypatch.setattr(ops, "LINEAR_KIND", [])
    plugin._softcap()
    with set_current_vllm_config(VllmConfig()):
        yield


def _method():
    """vLLM's unquantized method calling the layer's ``cpu_linear``, as on CPU."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class Method(UnquantizedLinearMethod):
        def apply(self, layer, x, bias=None):
            return layer.cpu_linear(x, layer.weight, bias)

    return object.__new__(Method)


def _head(kind="lm_head", ours=True):
    """An LM head whose ``cpu_linear`` is our handle (as the plugin sets it)."""
    weight = torch.randn(V, K, dtype=torch.float64) * 4
    head = torch.nn.Module()
    head.tp_size = 1
    head.shard_indices = SimpleNamespace(
        num_org_vocab_padding=0, org_vocab_start_index=0
    )
    head.quant_method = _method()
    head.ref = weight
    head.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    if ours:
        ops.LINEARS.append(Handle(weight))
        ops.LINEAR_KIND.append(kind)
        head._hmd_linear = h = len(ops.LINEARS) - 1
        head.cpu_linear = lambda x, w, b: ops.LINEARS[h](x, b)
    else:
        head.cpu_linear = lambda x, w, b: x @ weight.T + (0 if b is None else b)
    return head


def _processor(soft_cap=CAP, **attrs):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    proc = LogitsProcessor(V, soft_cap=soft_cap)
    for name, value in attrs.items():
        setattr(proc, name, value)
    return proc


def _capped(head, x, bias=None, cap=CAP):
    logits = x @ head.ref.T + (0 if bias is None else bias)
    return torch.tanh(logits / cap) * cap


def test_the_softcap_goes_into_our_lm_head():
    """Our handle caps once, vLLM's three ops are gone, on every later call."""
    head, proc = _head(), _processor()
    base = ops.LINEARS[head._hmd_linear]
    for seed in range(2):
        x = torch.randn(
            3, K, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)
        )
        torch.testing.assert_close(proc(head, x), _capped(head, x))
    assert proc.soft_cap is None
    assert ops.LINEARS[head._hmd_linear].softcap == CAP and base.softcap is None


@pytest.mark.parametrize(
    "case", ["logits_as_input", "head_dtype", "vllm_head", "not_lm_head"]
)
def test_vllms_softcap_stays_where_ours_doesnt_apply(case):
    """Logits not from our handle keep vLLM's softcap (applied once)."""
    head = _head(
        kind="linear" if case == "not_lm_head" else "lm_head", ours=case != "vllm_head"
    )
    proc = _processor()
    x = torch.randn(3, K, dtype=torch.float64)
    if case == "logits_as_input":
        proc.logits_as_input = True
        x = x @ head.ref.T
        want = torch.tanh(x / CAP) * CAP
    else:
        if case == "head_dtype":
            # bf16 hidden states, f32 logits: vLLM's F.linear in f32, not ours
            proc.head_dtype = torch.float32
            x = x.to(torch.bfloat16)
            head.weight = torch.nn.Parameter(head.ref.float(), requires_grad=False)
            want = torch.tanh(x.float() @ head.weight.T / CAP) * CAP
        else:
            want = _capped(head, x)
    torch.testing.assert_close(proc(head, x), want)
    assert proc.soft_cap == CAP
    if hasattr(head, "_hmd_linear"):
        assert ops.LINEARS[head._hmd_linear].softcap is None


def test_no_softcap_leaves_the_handle():
    head, proc = _head(), _processor(soft_cap=None)
    x = torch.randn(2, K, dtype=torch.float64)
    torch.testing.assert_close(proc(head, x), x @ head.ref.T)
    assert ops.LINEARS[head._hmd_linear].softcap is None


def test_a_second_processor_with_the_same_cap_is_capped_once():
    head, first, second = _head(), _processor(), _processor()
    x = torch.randn(2, K, dtype=torch.float64)
    first(head, x)
    for _ in range(2):
        torch.testing.assert_close(second(head, x), _capped(head, x))
        torch.testing.assert_close(first(head, x), _capped(head, x))
    assert second.soft_cap is None and first.soft_cap is None


@pytest.mark.parametrize("second_cap", [20.0, None])
def test_a_second_processor_with_another_cap_is_refused(second_cap):
    head = _head()
    x = torch.randn(2, K, dtype=torch.float64)
    _processor()(head, x)
    with pytest.raises(RuntimeError, match="softcap"):
        _processor(soft_cap=second_cap)(head, x)


def test_the_processor_isnt_registered_in_the_head():
    head, proc = _head(), _processor()
    proc(head, torch.randn(2, K, dtype=torch.float64))
    assert ops.LINEARS[head._hmd_linear].softcap == CAP
    assert proc not in list(head.modules()) and "_hmd_softcap" not in head._modules


def test_a_processor_that_changes_the_logits_keeps_its_cap():
    """A processor that isn't vLLM's own (as LoRA's, which adds its delta after
    the head) keeps vLLM's cap: our head stays uncapped."""
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    delta = torch.randn(V, dtype=torch.float64)

    class WithDelta(LogitsProcessor):
        def _get_logits(
            self, hidden_states, lm_head, embedding_bias, skip_gather=False
        ):
            return super()._get_logits(hidden_states, lm_head, embedding_bias) + delta

    head, proc = _head(), WithDelta(V, soft_cap=CAP)
    x = torch.randn(2, K, dtype=torch.float64)
    want = torch.tanh((x @ head.ref.T + delta) / CAP) * CAP
    torch.testing.assert_close(proc(head, x), want)
    assert proc.soft_cap == CAP
    assert ops.LINEARS[head._hmd_linear].softcap is None


def test_a_cap_that_cant_be_cleared_leaves_the_head_uncapped():
    """Clearing the processor's cap comes first: where it fails (a read-only
    ``soft_cap``), the head isn't capped either."""
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    class ReadOnly(LogitsProcessor):
        soft_cap = property(lambda self: CAP)

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.scale, self.vocab_size, self.org_vocab_size = 1.0, V, V
            self.logits_as_input, self.head_dtype = False, None
            self.use_all_gather = False

    head = _head()
    with pytest.raises(AttributeError):
        ReadOnly()(head, torch.randn(2, K, dtype=torch.float64))
    assert ops.LINEARS[head._hmd_linear].softcap is None
    assert "_hmd_softcap" not in head.__dict__


def test_the_other_read_paths_cap_once():
    """After the cap went into the head: the logits with an embedding bias,
    the top token and the top k (with and without log-probabilities) each
    see the cap once."""
    head, proc = _head(), _processor()
    g = torch.Generator().manual_seed(7)
    x = torch.randn(3, K, dtype=torch.float64, generator=g)
    bias = torch.randn(V, dtype=torch.float64, generator=g)
    proc(head, x)  # (takes the cap)
    torch.testing.assert_close(proc(head, x, bias), _capped(head, x, bias))
    want = _capped(head, x)
    assert torch.equal(proc.get_top_tokens(head, x), want.argmax(-1))
    ids, values = proc.get_top_k_tokens(head, x, 4)
    top = torch.topk(want, 4, dim=-1)
    assert torch.equal(ids, top.indices)
    torch.testing.assert_close(values, top.values.float())
    ids, logp = proc.get_top_k_tokens(head, x, 4, return_log_probs=True)
    full = torch.log_softmax(want.float(), dim=-1)
    torch.testing.assert_close(logp, full.gather(-1, ids))
