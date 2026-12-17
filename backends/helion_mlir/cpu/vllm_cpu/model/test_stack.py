"""The stack of any layer kind (hmd_vllm/stack.py) with layer kinds of Python
calls: what it wires, keeps and rebuilds. No kernel runs:
``python -m pytest test_stack.py``."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("helion_mlir_backend")

from hmd_vllm import layer as hook
from hmd_vllm import stack
from hmd_vllm import switches

from helion_mlir_cpu_utils.vllm_prepared import Form

REFUSED = object()
WIDTH, EXPERTS, TOP_K = 8, 4, 2


def _route(x: torch.Tensor, tid: torch.Tensor) -> None:
    """A router: each row's ids from its data, written in place."""
    scores = x.float().sum(dim=1, keepdim=True)
    tid.copy_(((scores.abs() * 7).long() + torch.arange(TOP_K)) % EXPERTS)


def _experts(x: torch.Tensor, ids: torch.Tensor, scale: torch.Tensor, out) -> None:
    """Experts that read the routing through memory: each row times the
    scales of its ids."""
    rows = x.shape[0]
    picked = scale[ids.view(rows, TOP_K).long()].sum(dim=1, keepdim=True)
    out.copy_((x.float() * picked).to(out.dtype))


class Layer:
    """A layer kind with a data-dependent call: norm (new result), router
    (ids in place), experts (reads the ids through a view, writes the carry
    in place). ``refuse``: the experts' call refuses, ``missing``: rows of
    no form yet."""

    def __init__(self, index: int, refuse=False, missing=()):
        self.scale = torch.arange(EXPERTS, dtype=torch.float32) + index
        self.refuse, self.missing = refuse, set(missing)
        self.ran = []  # calls in Python ("per-layer" or "fallback")

    def context(self):
        return None, None, None

    def __call__(self, positions, h):
        self.ran.append("per-layer")
        x = (h.float() * 0.5).to(h.dtype)
        tid = torch.empty(h.shape[0], TOP_K, dtype=torch.int32)
        _route(x, tid)
        out = torch.empty_like(h)
        _experts(x, tid.view(-1), self.scale, out)
        return out

    def calls(self, rows, step, kv, absent, model):
        if rows in self.missing:
            return None

        def norm(h):
            return (h.float() * 0.5).to(h.dtype)

        def experts(x, ids, scale, out):
            if self.refuse:
                return REFUSED
            _experts(x, ids, scale, out)

        def experts_fallback(x, ids, scale, out):
            self.ran.append("fallback")
            _experts(x, ids, scale, out)

        return [
            stack.Call(Form(("n",), norm, ("h",), (), None), {"h": "in:h"}, "x", "n"),
            stack.Call(
                Form(("r",), _route, ("x", "tid"), ("tid",), None),
                {"x": "x", "tid": "buf:tid"},
                None,
                "router",
            ),
            stack.Call(
                Form(
                    ("e",),
                    experts,
                    ("x", "ids", self.scale, "out"),
                    ("out",),
                    experts_fallback,
                ),
                {"x": "x", "ids": ("view", "buf:tid", (-1,)), "out": "out:h"},
                None,
                "experts",
            ),
        ]

    def buffers(self, rows):
        return {"tid": (TOP_K, torch.int32)}

    def stamps(self):
        return (lambda: GENERATION[0],)

    def locks(self):
        return (LOCK,)


GENERATION = [0]


class _Lock:
    """Counts how often the sequence takes it."""

    def __init__(self):
        self.taken = 0

    def __enter__(self):
        self.taken += 1

    def __exit__(self, *_):
        pass


LOCK = _Lock()


class Stack(stack.Stack):
    carries = ("h",)

    def _contexts(self, positions):
        step = SimpleNamespace(plan=SimpleNamespace(q_tile=1))
        return [(step, SimpleNamespace(whole=None)) for _ in self.layers]

    def __call__(self, positions, h):
        done = self.run_sequence(positions, (h,), {})
        if done is not None:
            return done[0]
        for layer in self.layers:
            h = layer(positions, h)
        return h


@pytest.fixture
def wired(monkeypatch):
    """No step tensors: each layer's set is its own, with nothing in it."""
    monkeypatch.setattr(hook, "REFUSED", REFUSED)
    monkeypatch.setattr(stack, "STEP_NAMES", ())
    monkeypatch.setattr(stack, "step_set", lambda layer, step, kv: (id(layer), dict))
    monkeypatch.setattr(stack, "_KEPT", {})
    GENERATION[0] = 0
    LOCK.taken = 0


def _reference(layers, h):
    for layer in layers:
        h = Layer.__call__(layer, None, h)
    return h


def _h(rows, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, WIDTH, generator=g).to(torch.bfloat16)


def test_a_call_reads_what_an_earlier_call_wrote(wired):
    """The experts read the router's ids through a kept buffer: every layer's
    routing is its own step's, as layer by layer, with no Python between."""
    layers = [Layer(i) for i in range(3)]
    s = Stack(layers, [64])
    for seed in range(3):  # a new routing each step
        h = _h(5, seed)
        got = s(None, h)
        assert torch.equal(got, _reference([Layer(i) for i in range(3)], h))
    assert all(layer.ran == [] for layer in layers)
    assert len(s._sequences) == 1
    assert LOCK.taken == 3  # once per step


def test_a_refused_call_keeps_the_rest(wired):
    """One layer's refused call takes its fallback, counted; the others' calls
    and the same layer's other calls stay in the sequence."""
    layers = [Layer(0), Layer(1, refuse=True), Layer(2)]
    s = Stack(layers, [64])
    before = hook.NOT_TAKEN["bound call refused: experts"]
    h = _h(4)
    assert torch.equal(s(None, h), _reference([Layer(i) for i in range(3)], h))
    assert [layer.ran for layer in layers] == [[], ["fallback"], []]
    assert hook.NOT_TAKEN["bound call refused: experts"] == before + 1


def test_a_step_of_new_token_counts(wired):
    """Rows without forms run layer by layer; rows that have them get a
    sequence of their own; rows above the kept ones always run layer by layer."""
    layers = [Layer(0, missing={3}), Layer(1)]
    s = Stack(layers, [8])
    h = _h(3)
    assert torch.equal(s(None, h), _reference([Layer(0), Layer(1)], h))
    assert [layer.ran for layer in layers] == [["per-layer"], ["per-layer"]]
    assert not s._sequences
    layers[0].missing.clear()  # compiled by that step
    for rows in (3, 6, 3):
        h = _h(rows, rows)
        assert torch.equal(s(None, h), _reference([Layer(0), Layer(1)], h))
    assert len(s._sequences) == 2
    assert [layer.ran for layer in layers] == [["per-layer"], ["per-layer"]]
    h = _h(9)
    assert torch.equal(s(None, h), _reference([Layer(0), Layer(1)], h))
    assert layers[1].ran == ["per-layer", "per-layer"]


def test_a_stale_stamp_rebuilds_the_sequence(wired, monkeypatch):
    """Memory a form binds made again between two steps (e.g. another handle
    grew the experts' shared storage): the next step builds its sequence
    again from the layers' new forms."""
    layers = [Layer(0), Layer(1)]
    s = Stack(layers, [64])
    built = []
    sequence = s._sequence
    monkeypatch.setattr(s, "_sequence", lambda *a: built.append(1) or sequence(*a))
    h = _h(2)
    s(None, h)
    s(None, h)
    assert len(built) == 1
    GENERATION[0] += 1
    assert torch.equal(s(None, h), _reference([Layer(0), Layer(1)], h))
    assert len(built) == 2
    s(None, h)
    assert len(built) == 2


def test_the_layers_take_kept_buffers_in_turn(wired):
    """A buffer a layer writes is rewritten only SETS layers later; an in-place
    carry takes two in turn, and the last layer's is new per step."""
    layers = [Layer(i) for i in range(5)]
    s = Stack(layers, [64])
    h = _h(3)
    first = s(None, h)
    second = s(None, h)
    assert first.data_ptr() != second.data_ptr()
    tids = {k for k in stack._KEPT if k[0] == "buf tid"}
    assert len(tids) == min(switches.SETS, 5)
    carries = {k for k in stack._KEPT if k[0] == "carry h"}
    assert len(carries) == 2


def test_an_unknown_value_refuses_the_sequence(wired):
    """A call that reads a value nothing wrote: no sequence, counted, and the
    step runs layer by layer."""

    class Wrong(Layer):
        def calls(self, *args):
            made = super().calls(*args)
            call = made[1]
            made[1] = call._replace(names={**call.names, "x": "nothing"})
            return made

    layers = [Wrong(0)]
    s = Stack(layers, [64])
    h = _h(2)
    assert torch.equal(s(None, h), _reference([Layer(0)], h))
    assert layers[0].ran == ["per-layer"]


class _Two:
    """Two calls of one name, each with a tensor of its own at the same
    argument place."""

    def __init__(self):
        self.w1 = torch.full((1, WIDTH), 1.0)
        self.w2 = torch.full((1, WIDTH), 10.0)

    def context(self):
        return None, None, None

    def __call__(self, positions, h):
        return ((h.float() + self.w2) + self.w1).to(h.dtype)

    def calls(self, rows, step, kv, absent, model):
        def fill(w, t):
            t.copy_(w.expand_as(t))

        def add(w, t, h, out):
            out.copy_(((h.float() + w) + t).to(out.dtype))

        return [
            stack.Call(
                Form(("f",), fill, (self.w1, "t"), ("t",), None),
                {"t": "buf:t"},
                None,
                "same",
            ),
            stack.Call(
                Form(("a",), add, (self.w2, "t", "h", "out"), ("out",), None),
                {"t": "buf:t", "h": "in:h", "out": "out:h"},
                None,
                "same",
            ),
        ]

    def buffers(self, rows):
        return {"t": (WIDTH, torch.float32)}

    def stamps(self):
        return ()

    def locks(self):
        return ()


def test_calls_of_one_name_hold_their_own_tensors(wired):
    """Regression (Qwen3-30B's experts on the stack: a buffer's view and another
    call's tensor at the same argument place): each call holds its own."""
    layers = [_Two(), _Two()]
    s = Stack(layers, [64])
    h = _h(3)
    assert torch.equal(s(None, h), layers[1](None, layers[0](None, h)))
    assert s._sequences


def test_a_layers_own_values_free_the_last_layers(wired):
    """Regression (CellGemma's prefill on the stack): a layer's new result takes
    the last layer's place in the sequence and frees it; kept to the end, every
    layer's new tensors took fresh pages at prefill sizes."""
    import weakref

    made, alive = [], []

    class Tracked(Layer):
        def calls(self, *args):
            out = super().calls(*args)
            norm = out[0].form

            def tracked(h):
                x = norm.call(h)
                alive.append(sum(r() is not None for r in made))
                made.append(weakref.ref(x))
                return x

            out[0] = out[0]._replace(form=norm._replace(call=tracked))
            return out

    layers = [Tracked(i) for i in range(4)]
    s = Stack(layers, [64])
    h = _h(3)
    assert torch.equal(s(None, h), _reference([Layer(i) for i in range(4)], h))
    assert alive == [0, 1, 1, 1]  # only the last layer's x while the next is made


def test_the_try_cap_and_its_reset(wired):
    """Rows with a form missing step after step stop being asked for after a
    few tries, counted once; misses that a built sequence ends start the count
    again (e.g. one step per storage growth)."""
    from hmd_vllm.stack import _TRIES

    layers = [Layer(0, missing={3}), Layer(1)]
    s = Stack(layers, [64])
    asked = []
    calls = Layer.calls
    layers[0].calls = lambda *a: asked.append(a[0]) or calls(layers[0], *a)
    key = "stack: no sequence for 3 rows"
    before = hook.NOT_TAKEN[key]
    for _ in range(_TRIES - 1):
        s(None, _h(3))
    layers[0].missing.clear()
    s(None, _h(3))
    assert s._sequences and not s._failed
    layers[0].missing.add(3)
    GENERATION[0] += 1  # stale: rebuilt, and missing again
    for _ in range(_TRIES + 2):
        h = _h(3)
        assert torch.equal(s(None, h), _reference([Layer(0), Layer(1)], h))
    assert hook.NOT_TAKEN[key] == before + 1
    assert len(asked) == 2 * _TRIES  # not asked after the cap
    assert not s._sequences  # the stale one dropped when its rebuild failed


def test_a_stamp_change_drops_every_sequence(wired):
    """The stamps are every sequence's: a change drops the sequences of other
    rows too (they bind the old memory), whether the next step's rows had one
    or not."""
    s = Stack([Layer(0), Layer(1)], [64])
    s(None, _h(2))
    s(None, _h(3))
    assert len(s._sequences) == 2
    GENERATION[0] += 1
    s(None, _h(2))
    assert [k[0] for k in s._sequences] == [2]
    s(None, _h(3))
    GENERATION[0] += 1
    s(None, _h(4))  # new rows
    assert [k[0] for k in s._sequences] == [4]


def test_never_stops_asking_at_once(wired):
    """A layer whose calls never have forms for some rows: no sequence for
    them, asked once, counted once as an event and not as a refusal (every op
    stays ours, layer by layer)."""
    from hmd_vllm import stats

    from helion_mlir_cpu_utils.vllm_prepared import Never

    class Big(Layer):
        def calls(self, rows, *args):
            self.ran.append("calls")
            return (
                Never("gate: held inputs") if rows > 4 else super().calls(rows, *args)
            )

    layers = [Big(0), Layer(1)]
    s = Stack(layers, [64])
    refusals = sum(hook.NOT_TAKEN.values())
    for _ in range(3):
        h = _h(6)
        assert torch.equal(s(None, h), _reference([Layer(0), Layer(1)], h))
    assert layers[0].ran == ["calls", "per-layer", "per-layer", "per-layer"]
    assert stats.EVENTS["layer_sequence_never: Big, gate: held inputs"] == 1
    assert sum(hook.NOT_TAKEN.values()) == refusals
    s(None, _h(4))
    assert s._sequences


def test_the_layers_row_limit_caps_the_kept_rows(wired):
    """Rows above a layer's limit run layer by layer without asking for calls,
    and the kept buffers have no room for them."""

    class Capped(Layer):
        def rows_limit(self):
            return 4

    layers = [Capped(0), Layer(1)]
    s = Stack(layers, [64])
    h = _h(5)
    assert torch.equal(s(None, h), _reference([Layer(0), Layer(1)], h))
    assert not s._sequences and not s._failed
    s(None, _h(4))
    assert s._sequences
    assert all(t.shape[0] <= 4 for t in stack._KEPT.values())


class _Raising(Layer):
    """Its experts raise in the sequence; two locks of its own."""

    def __init__(self, index, locks):
        super().__init__(index)
        self._locks = locks

    def calls(self, *args):
        made = super().calls(*args)

        def raising(*a):
            raise RuntimeError("in the sequence")

        made[2] = made[2]._replace(form=made[2].form._replace(call=raising))
        return made

    def locks(self):
        return self._locks


def test_locks_are_released_on_an_exception(wired):
    """Each lock once around the sequence; all released when a call raises."""
    import threading

    locks = (threading.Lock(), threading.Lock())
    s = Stack([_Raising(0, locks), _Raising(1, locks[::-1])], [64])
    with pytest.raises(RuntimeError, match="in the sequence"):
        s(None, _h(2))
    assert not any(lock.locked() for lock in locks)
    assert len(s._sequences) == 1


def test_a_layer_cant_read_the_last_layers_own_value(wired):
    """A layer that reads an own value only the previous layer wrote: no
    sequence, counted as a refusal, layer by layer."""

    class Late(Layer):
        def calls(self, *args):
            made = super().calls(*args)
            return made[1:]  # the router reads x, which this layer doesn't make

    layers = [Layer(0), Late(1)]
    s = Stack(layers, [64])
    before = sum(v for k, v in hook.NOT_TAKEN.items() if "reads x unwritten" in k)
    h = _h(2)
    s(None, h)
    assert not s._sequences
    after = sum(v for k, v in hook.NOT_TAKEN.items() if "reads x unwritten" in k)
    assert after == before + 1


def test_a_layer_writing_no_carry_refuses(wired):
    """A layer that doesn't write a carry would pass the one before the last
    on: no sequence, counted."""

    class Dropping(Layer):
        def calls(self, *args):
            made = super().calls(*args)
            e = made[2]
            return made[:2] + [e._replace(names={**e.names, "out": "buf:tid2"})]

        def buffers(self, rows):
            return {"tid": (TOP_K, torch.int32), "tid2": (WIDTH, torch.bfloat16)}

    s = Stack([Layer(0), Dropping(1)], [64])
    before = hook.NOT_TAKEN["stack: Dropping writes no h"]
    s(None, _h(2))
    assert not s._sequences
    assert hook.NOT_TAKEN["stack: Dropping writes no h"] == before + 1


class _Pair:
    """A layer of vLLM's (x, residual) cut: add (absent residual: x itself),
    then scale by a model input; x a new result, the residual in place."""

    def __init__(self, index):
        self.w = torch.full((WIDTH,), float(index + 1))
        self.group = index // 2

    def context(self):
        return None, None, None

    def __call__(self, positions, x, residual, inputs, steps):
        total = x.float() + (x.float() if residual is None else residual.float())
        total = total.to(x.dtype)
        out = total.float() * self.w * inputs.float() + steps[self.group].float()
        return out.to(x.dtype), total

    def calls(self, rows, step, kv, absent, model):
        def add(x, residual, total):
            total.copy_((x.float() + residual.float()).to(total.dtype))

        def scale(total, w, inputs, positions):
            out = total.float() * w * inputs.float() + positions.float()
            return out.to(total.dtype)

        residual = "in:x" if "residual" in absent else "in:residual"
        return [
            stack.Call(
                Form(("add",), add, ("x", "residual", "total"), ("total",), None),
                {"x": "in:x", "residual": residual, "total": "out:residual"},
                None,
                "add",
            ),
            stack.Call(
                Form(("scale",), scale, ("t", self.w, "m", "p"), (), None),
                {"t": "out:residual", "m": "model:inputs", "p": "step:positions"},
                "out:x",
                "scale",
            ),
        ]

    def buffers(self, rows):
        return {}

    def stamps(self):
        return ()

    def locks(self):
        return ()


def test_pairs_with_an_absent_residual_model_inputs_and_kv_groups(wired, monkeypatch):
    """vLLM's cut: the first layer's residual is absent (x itself); a model
    input every layer reads; two KV groups, each with its own step tensors."""
    monkeypatch.setattr(stack, "STEP_NAMES", ("positions",))
    rows = 3
    steps = [torch.full((rows, 1), 10.0 * (g + 1)).to(torch.bfloat16) for g in (0, 1)]
    made = []

    def step_set(layer, step, kv):
        def make():
            made.append(layer.group)
            return {"positions": steps[layer.group]}

        return ("group", layer.group), make

    monkeypatch.setattr(stack, "step_set", step_set)

    class Pairs(stack.Stack):
        carries = ("x", "residual")

        def _contexts(self, positions):
            step = SimpleNamespace(plan=SimpleNamespace(q_tile=1))
            return [(step, SimpleNamespace(whole=None)) for _ in self.layers]

    layers = [_Pair(i) for i in range(4)]
    s = Pairs(layers, [64])
    x = _h(rows)
    inputs = _h(rows, 1)
    got = s.run_sequence(None, (x, None), {"inputs": inputs})
    assert got is not None
    want, residual = x, None
    for layer in layers:
        want, residual = layer(None, want, residual, inputs, steps)
    assert torch.equal(got[0], want) and torch.equal(got[1], residual)
    assert sorted(made) == [0, 1]  # one set per group


def _dense_layer(monkeypatch):
    """A dense layer of vLLM's Llama cut with fake forms (their names)."""
    from helion_mlir_cpu_utils import vllm_norm

    monkeypatch.setattr(vllm_norm, "rms_norm_form", lambda *a: "rms norm")
    monkeypatch.setattr(vllm_norm, "fused_add_rms_norm_form", lambda *a: "add norm")
    fa = hook.FusedAttention.__new__(hook.FusedAttention)
    fa.spec = SimpleNamespace(cos_sin=lambda dtype: "table", scale=1.0)
    fa.rows_of = lambda kv: ("cache", "k rows", "v rows")
    fa._call = SimpleNamespace(form=lambda *a: "attention")
    mlp = hook.FusedMLP.__new__(hook.FusedMLP)
    mlp._call = SimpleNamespace(form=lambda rows: "mlp")
    layer = hook.Layer.__new__(hook.Layer)
    norm = SimpleNamespace(weight=torch.ones(WIDTH), eps=1e-6)
    layer._attention, layer._mlp, layer._pre, layer._post = fa, mlp, norm, norm
    return layer


def test_the_dense_layers_calls(monkeypatch):
    """vLLM's first layer reads x as its residual and has no add; every layer
    writes its residual in place and its x as the MLP's result; the MLP reads
    the post-attention norm's output."""
    layer = _dense_layer(monkeypatch)
    step = SimpleNamespace(plan=SimpleNamespace(q_tile=1))
    kv = SimpleNamespace(block_size=16)
    first = layer.calls(3, step, kv, ("residual",), {})
    assert [(c.form, c.result) for c in first] == [
        ("rms norm", "n"),
        ("attention", "h"),
        ("add norm", None),
        ("mlp", "out:x"),
    ]
    assert first[0].names == {"x": "in:x"}
    assert first[1].names["x"] == "n" and first[1].names["cache"] == "cache"
    assert first[2].names == {
        "x": "h",
        "residual": "in:x",
        "out": "buf:normed",
        "total": "out:residual",
    }
    assert first[3].names == {"x": "buf:normed"}
    later = layer.calls(3, step, kv, (), {})
    assert [c.form for c in later] == ["add norm", "attention", "add norm", "mlp"]
    assert later[0].names == {
        "x": "in:x",
        "residual": "in:residual",
        "out": "buf:normed",
        "total": "buf:total",
    }
    assert later[1].names["x"] == "buf:normed"
    assert later[2].names["residual"] == "buf:total"
    assert set(layer.buffers(3)) == {"normed", "total"}


def test_why_not_a_stack():
    """The reasons every kind's stack shares, in order, with the kind's own."""
    config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
    )
    assert stack.why_not(3, 3, config) is None
    assert stack.why_not(2, 3, config) == "a layer not taken"
    assert stack.why_not(0, 0, config) == "a layer not taken"
    assert stack.why_not(3, 3, config, (("own", True),)) == "own"
    config.cache_config.kv_sharing_fast_prefill = True
    assert stack.why_not(3, 3, config) == "fast prefill of shared KV"
    config.parallel_config.pipeline_parallel_size = 2
    assert stack.why_not(3, 3, config) == "pipeline stages"


def test_the_stack_of_llama_cut_layers(monkeypatch):
    """Layers with a MoE block take the shared stack (the bound calls take
    none); dense layers keep their bound calls' stack unless the shared one is
    asked for (``HMD_VLLM_LAYER_GENERIC=1``), whatever ``HMD_VLLM_LAYER_BIND``
    says; a layer that can't give its calls keeps the bound calls' stack."""
    from hmd_vllm import switches

    moe = hook.MoEMLP.__new__(hook.MoEMLP)

    def layers(*kinds):
        return [SimpleNamespace(stackable=able, _mlp=mlp) for able, mlp in kinds]

    dense = layers((True, None), (True, None))
    mixed = layers((True, moe), (True, None))
    unable = layers((True, moe), (False, None))
    for bind in (True, False):
        monkeypatch.setattr(hook, "_BIND", bind)
        monkeypatch.setattr(switches, "GENERIC", False)
        assert hook.stack_of(dense) is hook.Stack
        assert hook.stack_of(mixed) is stack.PairStack
        assert hook.stack_of(unable) is hook.Stack
        monkeypatch.setattr(switches, "GENERIC", True)
        assert hook.stack_of(dense) is stack.PairStack
        assert hook.stack_of(unable) is hook.Stack


def test_the_moe_calls():
    """One wiring of a MoE block's calls: the gate's result feeds the top-k,
    which writes the kept routing that every experts' call reads; the
    experts' input is the [rows, H / 2, 2] view of a kept buffer. A gate that
    never has a form for these rows says so with its reason."""
    from hmd_vllm.moe_calls import MoECalls

    from helion_mlir_cpu_utils.vllm_prepared import Never

    lock = object()
    gate = SimpleNamespace(
        form=lambda rows: "gate" if rows < 8 else Never("held inputs")
    )
    router = SimpleNamespace(form=lambda rows: "top-k", top_k=TOP_K)
    experts = SimpleNamespace(forms=lambda rows, k: ["sort", "up"], lock=lock)
    moe = MoECalls(gate, router, experts)
    made = moe.calls(3, "buf:xr", "buf:x2", "out:x", WIDTH)
    assert [c.form for c in made] == ["gate", "top-k", "sort", "up"]
    assert made[0].names == {"x": "buf:xr"} and made[0].result == "logits"
    assert made[1].names["logits"] == "logits"
    assert made[1].names["topk_ids"] == made[2].names["topk_ids"] == "buf:tid"
    assert made[2].names["x pairs"] == ("view", "buf:x2", (3, WIDTH // 2, 2))
    assert made[3].names["ids"] == ("view", "buf:tid", (-1,))
    assert made[3].names["out"] == "out:x"
    assert moe.calls(8, "x", "x", "o", WIDTH) == Never("MoE gate: held inputs")
    experts.forms = lambda rows, k: None
    assert moe.calls(3, "x", "x", "o", WIDTH) is None
    assert moe.locks() == (lock,)
    assert set(moe.buffers()) == {"tw", "tid"}


def test_a_moe_slot_gives_the_moe_calls():
    """Qwen3's MoE slot: its calls, buffers, stamps, locks and row limit are
    the routed experts', on the layer's kept norm output."""
    lock = object()
    gate = SimpleNamespace(form=lambda rows: "gate", form_rows=lambda: 99)
    topk = SimpleNamespace(form=lambda rows: "top-k", top_k=TOP_K)
    experts = SimpleNamespace(forms=lambda rows, k: ["e"], lock=lock)
    slot = hook.MoEMLP(hook.MoESpec(gate, topk, experts))
    made = slot.calls(5, "buf:normed", "out:x", WIDTH)
    assert [c.form for c in made] == ["gate", "top-k", "e"]
    assert made[0].names == {"x": "buf:normed"}
    assert made[2].names["x pairs"][1] == "buf:normed"
    assert slot.locks() == (lock,) and slot.rows_limit() == 99
    assert "tid" in slot.buffers(5) and len(slot.stamps()) == 1


def test_a_staged_mlp_runs_its_own_call():
    """Rows whose MLP stages its input get the MLP's own call as their form."""
    from helion_mlir_cpu_utils.vllm_mlp import run_rows

    staged = next(r for r in range(1, 512) if run_rows(r) != r)
    mlp = SimpleNamespace(form=lambda rows: None)
    form = stack.mlp_form(mlp, staged)
    assert form.call is mlp and form.args == ("x",)
    assert stack.mlp_form(mlp, 1) is None


def test_the_gemma4_moe_layers_calls(monkeypatch):
    """Gemma 4's MoE layer: input norm, attention, the norms after it, the
    MLP, the MoE calls (gate on the router's norm, experts on theirs), and the
    tail that joins the MLP and the experts and writes the layer's h."""
    from hmd_vllm import gemma4_moe
    from hmd_vllm.moe_calls import MoECalls

    from helion_mlir_cpu_utils import vllm_norm

    monkeypatch.setattr(vllm_norm, "rms_norm_form", lambda *a: "rms norm")
    layer = gemma4_moe.Gemma4MoELayer.__new__(gemma4_moe.Gemma4MoELayer)
    layer._kernels = SimpleNamespace(
        norm_add_norms_form=lambda *a: "norms", moe_tail_form=lambda *a: "tail"
    )
    layer._input_weight = torch.ones(WIDTH)
    layer._eps, layer._post_attention, layer._next = 1e-6, None, None
    layer._tail_weights, layer._scalar = None, None
    layer._attention = SimpleNamespace(
        spec=SimpleNamespace(cos_sin=lambda dtype: "table", scale=1.0),
        rows_of=lambda kv: ("cache", "k rows", "v rows"),
        _call=SimpleNamespace(form=lambda *a: "attention"),
    )
    layer._mlp = SimpleNamespace(form=lambda rows: "mlp")
    layer._moe_calls = MoECalls(
        SimpleNamespace(form=lambda rows: "gate"),
        SimpleNamespace(form=lambda rows: "top-k", top_k=TOP_K),
        SimpleNamespace(forms=lambda rows, k: ["sort", "up"], lock=object()),
    )
    step = SimpleNamespace(plan=SimpleNamespace(q_tile=1))
    made = layer.calls(3, step, SimpleNamespace(block_size=16), (), {})
    assert [c.form for c in made] == [
        "rms norm",
        "attention",
        "norms",
        "mlp",
        "gate",
        "top-k",
        "sort",
        "up",
        "tail",
    ]
    assert made[0].names == {"x": "in:h"}
    assert made[2].names["residual"] == "in:h"
    assert made[3].names == {"x": "buf:x1"}
    assert made[4].names == {"x": "buf:xr"}
    assert made[6].names["x pairs"] == ("view", "buf:x2", (3, WIDTH // 2, 2))
    assert made[7].names["out"] == "buf:e"
    assert made[8].names == {
        "mlp": "m",
        "experts": "buf:e",
        "residual": "buf:total",
        "out": "out:h",
    }
    assert {"total", "x1", "x2", "xr", "e", "tw", "tid"} <= set(layer.buffers(3))
