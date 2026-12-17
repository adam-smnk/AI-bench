"""All decoder layers of a model as one op, whatever their kind: the layers'
calls of a step as one native sequence (``helion_mlir_backend.prepared_sequence``).

A layer kind takes part by giving its calls as data; the stack wires them. A
layer object has:

- ``context()`` -> ``(metadata, slots, kv)``: its attention's view of the step;
- ``_attention``: its fused attention block (the step's tensors are made once per
  KV group from it, :func:`step_set`);
- ``calls(rows, step, kv, absent, model)`` -> a list of :class:`Call`; None while
  one of its kernels has no form for these rows yet (the step then runs layer by
  layer, which compiles them); a :class:`Never` where one never has (the stack
  stops asking for these rows). ``absent``: the carries that are None at the
  first layer (e.g. vLLM's first residual); ``model``: the inputs every layer
  reads (e.g. Gemma 4's per-layer inputs);
- ``buffers(rows)`` -> ``{name: (width, dtype)}``: the ``buf:`` values its calls
  write in place;
- ``stamps()`` -> functions whose values change when a form the layer gave goes
  stale (memory its forms bind freed or regrown);
- ``locks()`` -> locks its calls need; the stack holds each one once around the
  whole sequence;
- optionally ``rows_limit()`` -> the most rows its calls can have forms for (the
  stack keeps buffers and runs sequences up to the smallest of them).

A :class:`Call` maps each ``str`` argument of its kernel's
:class:`~helion_mlir_cpu_utils.vllm_prepared.Form` to a value:

- ``in:<c>`` / ``out:<c>``: the carry ``c`` into and out of the layer (the
  stack's ``carries``); layer i's out is layer i + 1's in;
- ``step:<n>``: the step tensor ``n`` of the layer's KV group (``step_slots``);
- ``buf:<n>``: a kept buffer of the layer's ``buffers``; the layers take
  ``SETS`` sets in turn (rewriting memory that many threads just read is slow);
- ``model:<n>``: an input of the whole stack;
- ``("view", "buf:<n>", shape)``: a view of a kept buffer;
- a tensor: held as it is;
- any other ``str``: a value of the layer's own (e.g. a call's new result).

Values flow between calls by name or through memory: a call may read what an
earlier call wrote in place (a router's ids, a sort's counts), so nothing of a
step's data needs the host between two calls. A layer reads its ``out:``,
``buf:`` and own values only after one of its calls wrote them, and writes
every carry. A carry a call writes in place takes two kept buffers in turn, and
a new tensor at the last layer.

Every kind's stack reads its switches from :mod:`.switches`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Callable
from typing import Hashable
from typing import NamedTuple

import torch

from . import layer as hook
from . import stats
from . import switches

if TYPE_CHECKING:
    from torch import Tensor

    from helion_mlir_cpu_utils.vllm_prepared import Form
    from helion_mlir_cpu_utils.vllm_prepared import Never

# Steps of one key that may find no sequence in a row before the stack stops looking.
_TRIES = 3
STEP_NAMES = (
    "positions",
    "cos_sin",
    "slots",
    "block_table",
    *(f"step {i}" for i in range(6)),
    "query_start_loc",
    "seq_lens",
)


class Call(NamedTuple):
    """One kernel call of a layer (see the module docstring)."""

    form: object
    """Its :class:`~helion_mlir_cpu_utils.vllm_prepared.Form`."""
    names: dict
    """The form's ``str`` arguments -> values."""
    result: str | None
    """The value its new result becomes, None for a call that writes in place."""
    what: str
    """What it is, for the refusal counts."""


class _Wiring(NamedTuple):
    """A layer's calls the stack can't wire (a layer kind's mistake): no
    sequence for these rows, counted as a refusal."""

    why: str


def mlp_form(mlp, rows: int) -> Form | None:
    """The form of a gated MLP's (``PrepackedGatedMLP``) calls of ``rows`` rows:
    its native one, or where it stages its input, its own (Python) call; None
    before a first call of these rows."""
    from helion_mlir_cpu_utils.vllm_mlp import run_rows
    from helion_mlir_cpu_utils.vllm_prepared import Form

    form = mlp.form(rows)
    if form is None and run_rows(rows) != rows:
        form = Form(("staged mlp", rows, id(mlp)), mlp, ("x",), (), mlp)
    return form


def _native_type() -> type | None:
    """The type of the backend's prepared native calls, if this process has
    the native module."""
    from helion_mlir_backend._compiler.native import loaded_module

    native = loaded_module()
    return None if native is None else getattr(native, "PreparedRun", None)


def _or(call, fallback, what: str) -> tuple:
    """``call`` and the sequence's fallback for it: a refusal is counted, then the
    form's checked path runs. A call that isn't a prepared native one (timed for a
    host split) answers REFUSED itself."""

    def counted(*args):
        hook.NOT_TAKEN[f"bound call refused: {what}"] += 1
        return fallback(*args)

    native = _native_type()
    if native is not None and isinstance(call, native):
        return call, counted

    def either(*args):
        out = call(*args)
        return counted(*args) if out is hook.REFUSED else out

    return either, None


_KEPT: dict[tuple, Tensor] = {}


def _kept(name: str, at: int, rows: int, width: int, dtype: torch.dtype) -> Tensor:
    """Kept buffer ``at`` of ``name``: ``rows`` rows of one with room for the
    stack's most rows."""
    key = (name, at, width, dtype)
    t = _KEPT.get(key)
    if t is None or t.shape[0] < rows:
        with torch.inference_mode(False):
            t = _KEPT[key] = torch.empty(rows, width, dtype=dtype)
    return t[:rows]


def step_set(layer, step, kv) -> tuple:
    """The key of ``layer``'s set of step tensors (one per KV group, RoPE table
    and heads), and its maker."""
    attention = layer._attention
    spec = attention.spec
    table = spec.cos_sin(torch.bfloat16)
    key = (
        id(step),
        id(table),
        spec.q_heads,
        spec.kv_heads,
        spec.head_dim,
        spec.stores_kv,
    )

    def make() -> dict:
        from helion_mlir_cpu_utils.vllm_attn_block import step_slots

        return step_slots(
            step.plan,
            step.positions,
            step.slots if spec.stores_kv else None,
            step.block_table,
            step.query_start_loc,
            step.seq_lens,
            kv.block_size,
            attention.rows_of(kv)[0],
            table,
            (spec.q_heads, spec.kv_heads, spec.head_dim),
        )

    return key, make


def why_not(taken: int, found: int, vllm_config, checks: tuple = ()) -> str | None:
    """Why a model's layers can't run as one op, or None: every layer of the
    model must be ours (``taken`` of ``found``), pass each of the kind's own
    ``checks`` (``(why, failed)`` pairs, in order) and run one after another on
    the same tokens (no draft model, pipeline stages or fast prefill of a
    shared KV cache)."""
    if not taken or taken != found:
        return "a layer not taken"
    for why, failed in checks:
        if failed:
            return why
    if vllm_config.speculative_config is not None:
        return "a speculative config"
    if vllm_config.parallel_config.pipeline_parallel_size != 1:
        return "pipeline stages"
    cache = getattr(vllm_config, "cache_config", None)
    if getattr(cache, "kv_sharing_fast_prefill", False):
        return "fast prefill of shared KV"
    return None


def take(modules: list, attr: str, made, layers: list) -> None:
    """``made`` (a stack of ``modules``' layers) appended to ``layers``: the
    first module's forward runs it, the others' (``attr`` -1) pass their
    inputs on."""
    layers.append(made)
    for m in modules:
        setattr(m, attr, -1)
    setattr(modules[0], attr, len(layers) - 1)
    stats.event("layer_stack")


class Stack:
    """All layers of a model as one op. A kind's op (its ``__call__``) calls
    :meth:`run_sequence` and, where that gives None, its layers one by one."""

    carries: tuple[str, ...] = ()
    """The values between two layers, in the op's order. A carry that is None
    at the first layer takes the width and dtype of the first one that isn't
    (vLLM's first residual is the input itself)."""

    def __init__(self, layers: list, kept_rows: list[int]) -> None:
        self.layers = layers
        self._kept_rows = kept_rows
        """Token counts up to which a step runs as one sequence (one item, read
        per step: a kind may set it after the stack is made)."""
        self._sequences: dict[tuple, tuple] = {}
        """By (rows, absent carries, each layer's q_tile): the layers' KV caches
        and stamps when made, the step sets, the locks and the sequence."""
        self._stamps: tuple[Callable, ...] | None = None
        self._last: tuple | None = None
        """The stamps when the sequences were made: they bind what those were."""
        self._failed: dict[tuple, int] = {}
        """By key: the steps in a row that found no sequence."""
        self._never: dict[tuple, str] = {}
        """By key: why it never has one."""
        self._said: set = set()
        self._limit: int | None = None

    def _contexts(self, positions: Tensor) -> list | None:
        """Per layer: (step, KV); None in a warm-up without requests. Each
        step's plan has its work items, so its ``q_tile`` is the step's (a
        prefill's plan gets them at its first call otherwise)."""
        from helion_mlir_cpu_utils.vllm_attn_block import _step_arrays

        out = []
        for layer in self.layers:
            metadata, slots, kv = layer.context()
            if metadata is None or kv is None:
                return None
            step = hook._step_of(metadata, slots, positions)
            _step_arrays(step.plan, kv.block_size)
            out.append((step, kv))
        return out

    def stamps(self) -> tuple:
        if self._stamps is None:
            found = {}
            for layer in self.layers:
                for f in layer.stamps():
                    found.setdefault(id(f), f)
            self._stamps = tuple(found.values())
        return tuple(f() for f in self._stamps)

    def most_rows(self) -> int:
        """The most rows a step's sequence has: the kept rows, at most the
        layers' row limits."""
        if self._limit is None:
            limits = [
                layer.rows_limit()
                for layer in self.layers
                if hasattr(layer, "rows_limit")
            ]
            self._limit = min((n for n in limits if n is not None), default=-1)
        most = self._kept_rows[0]
        return most if self._limit < 0 else min(most, self._limit)

    def _likes(self, carries: tuple) -> dict:
        """Each carry's (width, dtype); an absent one's: the first present one's."""
        present = [c for c in carries if c is not None]
        return {
            name: (int(c.shape[1]), c.dtype)
            if c is not None
            else (int(present[0].shape[1]), present[0].dtype)
            for name, c in zip(self.carries, carries)
        }

    def run_sequence(
        self, positions: Tensor, carries: tuple, model: dict
    ) -> tuple | None:
        """The carries out of the last layer, all layers in one native call;
        None: not for this step (too many rows, a warm-up, a form missing)."""
        first = next(c for c in carries if c is not None)
        rows = int(first.shape[0])
        if rows > self.most_rows() or any(
            c is not None and c.dtype != torch.bfloat16 for c in carries
        ):
            return None
        contexts = self._contexts(positions)
        if contexts is None:
            return None
        absent = tuple(n for n, c in zip(self.carries, carries) if c is None)
        key = (rows, absent, *(step.plan.q_tile for step, _ in contexts))
        if key in self._never:
            return None
        stamps = self.stamps()
        if stamps != self._last:
            # The stamps are every sequence's: all of them bind the old memory.
            self._sequences.clear()
            self._last = stamps
        made = self._sequences.get(key)
        if made is None and self._failed.get(key, 0) >= _TRIES:
            return None
        caches = tuple(kv.whole for _, kv in contexts)
        if made is None or any(a is not b for a, b in zip(made[0], caches)):
            from helion_mlir_cpu_utils.vllm_prepared import Never

            self._sequences.pop(key, None)
            built = self._sequence(rows, contexts, absent, model, self._likes(carries))
            if isinstance(built, (Never, _Wiring)):
                self._never[key] = built.why
                if isinstance(built, _Wiring):
                    hook.NOT_TAKEN[f"stack: {built.why}"] += 1
                elif built.why not in self._said:
                    # (Every op stays ours: the layers run one by one.)
                    self._said.add(built.why)
                    stats.event(f"layer_sequence_never: {built.why}")
                return None
            if built is None:
                # (A first step of these rows compiles what's missing; a form
                # still missing after a few means another path for good.)
                self._failed[key] = tries = self._failed.get(key, 0) + 1
                if tries == _TRIES:
                    hook.NOT_TAKEN[f"stack: no sequence for {rows} rows"] += 1
                stats.event("layer_sequence_missing")
                return None
            self._failed.pop(key, None)
            if len(self._sequences) >= 256:
                self._sequences.clear()
            self._sequences[key] = made = (caches, stamps, *built)
        _, _, sets, inplace, locks, names, run = made
        values = [c for c in carries if c is not None]
        values.extend(model[n] for n in names)
        values.extend(torch.empty(rows, width, dtype=dtype) for width, dtype in inplace)
        for at, make in sets:
            slots = make(*contexts[at])
            values.extend(slots[name] for name in STEP_NAMES)
        if not locks:
            return run(*values)
        if len(locks) == 1:
            with locks[0]:
                return run(*values)
        taken = []
        try:
            for lock in locks:
                lock.acquire()
                taken.append(lock)
            return run(*values)
        finally:
            for lock in reversed(taken):
                lock.release()

    def _sequence(
        self, rows: int, contexts: list, absent: tuple, model: dict, likes: dict
    ) -> tuple | Never | _Wiring | None:
        """The step sets, the carries written in place (width, dtype), the locks,
        the model inputs' names and the prepared sequence of every layer's
        calls; None while a layer has no calls for these rows, a
        :class:`Never` where one never has. ``likes``: each carry's width and
        dtype."""
        from helion_mlir_backend import prepared_sequence

        from helion_mlir_cpu_utils.vllm_prepared import Never

        calls_of = []
        for i, (layer, (step, kv)) in enumerate(zip(self.layers, contexts)):
            made = layer.calls(rows, step, kv, absent if i == 0 else (), model)
            if made is None:
                return None
            if isinstance(made, Never):
                return Never(f"{type(layer).__name__}, {made.why}")
            calls_of.append(made)
        # One set of step tensors per KV group, RoPE table and heads.
        sets, set_of, by = [], [], {}
        for at, (layer, (step, kv)) in enumerate(zip(self.layers, contexts)):
            k, _ = step_set(layer, step, kv)
            if k not in by:
                by[k] = len(sets)
                sets.append((at, _set_maker(layer)))
            set_of.append(by[k])
        # Carries a call writes in place: two kept buffers in turn, a new one last.
        inplace = []
        for made in calls_of:
            for call in made:
                for arg in call.form.results:
                    v = call.names.get(arg)
                    if isinstance(v, str) and v.startswith("out:"):
                        if v[4:] not in inplace:
                            inplace.append(v[4:])
        n, most = len(self.layers), self.most_rows()
        held: dict = {}
        wired = []
        locks: dict = {}
        model_names = tuple(sorted(model))

        def carry(c: str, after: int) -> Hashable:
            """The carry ``c`` after layer ``after`` (-1: the stack's input)."""
            if after < 0:
                return f"{c} in"
            if after == n - 1:
                return f"{c} out"
            key = ("carry", c, after % 2)
            if c in inplace:
                held[key] = _kept(f"carry {c}", after % 2, most, *likes[c])[:rows]
            return key

        for i, (layer, made) in enumerate(zip(self.layers, calls_of)):
            kind = type(layer).__name__
            for lock in layer.locks():
                locks.setdefault(id(lock), lock)
            buffers = layer.buffers(rows)
            written: set = set()  # the layer's out:, buf: and own values so far

            def buffer(name: str, i=i, buffers=buffers) -> tuple:
                width, dtype = buffers[name]
                sets = switches.SETS
                key = ("buf", name, i % sets, width, dtype)
                if key not in held:
                    t = _kept(f"buf {name}", i % sets, most, width, dtype)
                    held[key] = t[:rows]
                return key

            def value(v, k: int, j: int, i=i, buffer=buffer) -> Hashable | None:
                """``v`` as a value name; ``k``: the argument, ``j``: the call
                (held tensors are each call's own)."""
                if isinstance(v, torch.Tensor):
                    key = ("held", i, j, k)
                    held[key] = v
                    return key
                if isinstance(v, tuple):  # ("view", "buf:<n>", shape)
                    if len(v) != 3 or v[0] != "view" or not v[1].startswith("buf:"):
                        return None
                    key = ("view", i, j, k)
                    held[key] = held[buffer(v[1][4:])].view(v[2])
                    return key
                if not isinstance(v, str):
                    return None
                if v.startswith("in:"):
                    return carry(v[3:], i - 1)
                if v.startswith("out:"):
                    return carry(v[4:], i)
                if v.startswith("step:"):
                    return f"set {set_of[i]} {v[5:]}"
                if v.startswith("buf:"):
                    return buffer(v[4:])
                if v.startswith("model:"):
                    return f"model {v[6:]}"
                # A value of the layer's own: one name for every layer, so that a
                # layer's result replaces the last layer's and frees it (new
                # tensors of every layer kept to the end take fresh pages at
                # prefill sizes, which the kernels writing them pay for).
                return ("own", v)

            def read(v) -> str | None:
                """The ``out:``, ``buf:`` or own value an argument ``v`` reads."""
                if isinstance(v, tuple) and len(v) == 3:
                    v = v[1]
                if not isinstance(v, str) or v.startswith(("in:", "step:", "model:")):
                    return None
                return v

            for j, call in enumerate(made):
                form, args, writes = call.form, [], set()
                for k, arg in enumerate(form.args):
                    if isinstance(arg, str):
                        bound = call.names.get(arg)
                        if bound is None:
                            return _Wiring(f"{kind}, {call.what}: {arg} unbound")
                        if arg in form.results:
                            writes.add(bound)
                        elif (r := read(bound)) is not None and r not in written:
                            return _Wiring(f"{kind}, {call.what}: reads {r} unwritten")
                    else:
                        bound = arg
                    bound = value(bound, k, j)
                    if bound is None:
                        return _Wiring(f"{kind}, {call.what}: argument {k} unknown")
                    args.append(bound)
                if form.results and call.result is not None:
                    return _Wiring(f"{kind}, {call.what}: a result and writes")
                result = None
                if call.result is not None:
                    writes.add(call.result)
                    result = value(call.result, -1, j)
                written |= writes
                function, fallback = _or(form.call, form.fallback, call.what)
                wired.append((function, tuple(args), result, fallback))
            for c in self.carries:
                if f"out:{c}" not in written:
                    return _Wiring(f"{kind} writes no {c}")
        varying = (
            *(f"{c} in" for c in self.carries if c not in absent),
            *(f"model {name}" for name in model_names),
            *(f"{c} out" for c in inplace),
            *(f"set {k} {name}" for k in range(len(sets)) for name in STEP_NAMES),
        )
        results = tuple(f"{c} out" for c in self.carries)
        try:
            run = prepared_sequence(wired, held, varying, results)
        except ValueError as e:  # a name read before it has a value
            return _Wiring(str(e))
        stats.event("layer_sequence")
        written_in_place = tuple(likes[c] for c in inplace)
        return sets, written_in_place, tuple(locks.values()), model_names, run


def _set_maker(layer) -> Callable:
    """``(step, kv) -> `` the step tensors of ``layer``'s set."""
    return lambda step, kv: step_set(layer, step, kv)[1]()


class PairStack(Stack):
    """All layers of a model whose layers have vLLM's Llama cut (``(x,
    residual)`` in and out; :class:`~.layer.Layer`) as one op: the first
    layer's op runs them all, the others' forwards pass their inputs on; with
    ``HMD_VLLM_LAYER_SEQUENCE=1`` as one native sequence."""

    carries = ("x", "residual")

    def __init__(self, layers: list) -> None:
        super().__init__(layers, hook._LAYER_ROWS)

    def __call__(
        self, positions: Tensor, x: Tensor, residual: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        if switches.SEQUENCE:
            done = self.run_sequence(positions, (x, residual), {})
            if done is not None:
                return done
        for layer in self.layers:
            x, residual = layer(positions, x, residual)
        return x, residual
