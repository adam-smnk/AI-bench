"""Calls on our kernels and calls that fell back to vLLM's or torch's own
implementation, per family and engine step.

``bench.py`` runs every case once more after the timed reps, under torch's
profiler, and counts what ran (``HMD_VLLM_OPCOUNT=0`` turns it off). The timed
reps are not touched: the hooks below are put in for the counting rep only.

What is seen, whether it was chosen at trace time or at run time:
- dispatcher ops: ours (``hmd::*``), vLLM's C++ ops (``_C::*``), torch's
  (``aten::*``), from the compiled graph and from eager code;
- Inductor's generated kernels (``cpp_fused_*``, not dispatcher ops): every
  generated module is noted when it is loaded, and its kernels are wrapped for
  the counting rep (family from the name and the code; pure casts are ``other``);
- entry points that are plain Python functions (the paged attention's three in
  ``vllm._cpu_ops``, the lm_head's ``cpu_linear``): wrapped for the rep.

An op of ours counts once, whatever runs inside it. Every vLLM or torch op
inside it counts as a fallback too (named ``ours>op``), whether or not it maps
to a family: one of no family counts in the family of our op around it (vLLM's
eager code run inside our layer op is a fallback). Only its outermost such op
counts, not what that op calls. Not counted inside ours: torch ops that only
make views or allocate (as everywhere), the ops of INSIDE_OURS (by name and
inputs) and what runs in our wrappers' functions of WRAPPERS, each with its
reason. Outside our ops, torch ops of no family are listed under ``other`` if
they don't compute on the model's values (NOT_COMPUTE: sampling, indexing,
copies and casts); any other is a fallback, in the family of the scope it runs
in (the logits processor's is ``lm_head``) or else in ``unmapped``.

A new op of ours needs an entry in OURS if it belongs to a known family (else it
is listed under its own name); one that isn't a dispatcher op runs its body in
``region("name")``."""

from collections import Counter
from collections import defaultdict
import contextlib
import os
import re
import sys

FAMILIES = (
    "layer",
    "linear",
    "lm_head",
    "attn",
    "attn_meta",
    "kv_write",
    "norm",
    "act",
    "rope",
    "embed",
    "moe_router",
    "moe",
    "inductor_other",
    "unmapped",
)
OURS = {
    "decoder_layer": "layer",
    "gemma4_layer": "layer",
    "gemma4_moe_layer": "layer",
    "linear": "linear",
    "rms_norm": "norm",
    "fused_add_rms_norm": "norm",
    "silu_and_mul": "act",
    "rope_neox": "rope",
    "qk_norm_rope": "rope",
    "embedding": "embed",
    "scaled_embedding": "embed",
    "gemma4_inputs": "embed",
    "moe_topk": "moe_router",
    "moe_experts": "moe",
}
VLLM = {
    "onednn_mm": "linear",
    "cpu_attention_with_kv_cache": "attn",
    "get_scheduler_metadata": "attn_meta",
    "cpu_attn_reshape_and_cache": "kv_write",
    "cpu_fused_moe": "moe",
    "weight_packed_linear": "linear",
    "biased_topk_cpu": "moe_router",
    "hash_topk_cpu": "moe_router",
}
TORCH = {
    "mm": "linear",
    "addmm": "linear",
    "matmul": "linear",
    "linear": "linear",
    "bmm": "linear",
    "einsum": "linear",
    "embedding": "embed",
    "silu": "act",
    "silu_": "act",
    "rms_norm": "norm",
    "layer_norm": "norm",
    "scaled_dot_product_attention": "attn",
    "topk": "moe_router",
    "softmax": "moe_router",
    "_softmax": "moe_router",
    "logsumexp": "moe_router",
}
# Transparent: what runs inside them is counted (a copy), if anything does.
_THROUGH = {"to", "contiguous", "reshape", "flatten", "type_as", "float", "item"}
_FREE = {
    "view", "_unsafe_view", "_reshape_alias", "slice", "select", "t", "transpose", "permute",
    "expand", "as_strided", "unsqueeze", "squeeze", "split", "split_with_sizes", "chunk",
    "narrow", "detach", "detach_", "alias", "unbind", "resolve_conj", "resolve_neg", "empty",
    "empty_like", "new_empty", "empty_strided", "set_", "resize_", "lift_fresh", "unfold",
    "is_nonzero", "_local_scalar_dense", "view_as", "expand_as", "result_type", "movedim",
    "tensor_split", "numpy_T", "swapaxes", "unflatten",
}  # fmt: skip
# torch ops inside one of ours that are part of our wrappers by design, with
# the reason. Anything else inside ours is a fallback, and so is a copy_ that
# changes the dtype (a cast). What zeros runs (zero_, fill_) isn't counted; a
# zero_ or fill_ of its own is a fallback.
INSIDE_OURS = {
    "copy_": "a copy into a buffer of ours: moves data, computes nothing",
    "clone": "a copy (contiguous() of an input before a kernel): moves data",
    "zeros": "a zeroed buffer of ours (also the output of a warm-up step)",
    "new_zeros": "as zeros (a zeroed buffer of ours)",
}
# torch ops outside ours that don't compute on the model's values, with the
# reason. Any other torch op of no family outside ours is a fallback.
NOT_COMPUTE = {
    "arange": "indices (positions, the last tokens' rows)",
    "index": "picks rows (the last tokens' hidden states)",
    "index_select": "as index",
    "max": "sampling: the greedy token",
    "argmax": "sampling: the greedy token",
    "copy_": "a copy: moves data",
    "_to_copy": "a copy or a cast (the head's dtype, int32 ids)",
    "clone": "a copy",
    "cat": "joins tensors: moves data",
    "zeros": "a zeroed buffer",
    "new_zeros": "as zeros",
    "ones": "a buffer of ones",
    "new_ones": "as ones",
    "full": "a filled buffer",
    "zero_": "zeroes a buffer",
    "fill_": "fills a buffer",
}
# Functions of our wrappers whose torch ops aren't counted inside ours (module,
# name, reason): they compute nothing on the model's values.
WRAPPERS = (
    (
        "helion_mlir_cpu_utils.vllm_attn_block",
        "_step_arrays",
        "our attention plan's index arrays of the step (work items, token rows,"
        " their order; small int tensors), made at its first layer",
    ),
    (
        "helion_mlir_cpu_utils.vllm_mlp",
        "_staged",
        "our MLP's staged input: its rows copied, zero rows of padding up to the"
        " kernel's row tile (no model values computed)",
    ),
)
_TAG = "opcount|"
_ACTIVE = [False]
_MODULES: list = []  # Inductor's generated modules
_LM_HEADS: list = []
_INSTALLED = [False]


def enabled() -> bool:
    return os.environ.get("HMD_VLLM_OPCOUNT", "1") == "1"


def region(family: str):
    """Marks a body of ours that isn't a dispatcher op (free unless counting)."""
    if not _ACTIVE[0]:
        return contextlib.nullcontext()
    import torch

    return torch.profiler.record_function(f"{_TAG}ours|{family}")


def step(i: int):
    if not _ACTIVE[0]:
        return contextlib.nullcontext()
    import torch

    return torch.profiler.record_function(f"{_TAG}step|{i}")


def inductor_family(name: str, code: str | None) -> str:
    """A generated kernel's family. Its name lists neighbouring ops too (a cast
    of the token ids is called ``cpp_fused__to_copy_embedding_0``), so a kernel
    whose code neither computes nor gathers is a ``cast``."""
    from .famtimer import inductor_family as family

    if code is not None and not _WORK.search(_INDEX_MATH.sub("", code)):
        return "cast"
    return family(name)


# In a kernel's C++: arithmetic or a function of loaded values, or an index
# that was loaded; after taking out the loop bounds' integer divisions.
_INDEX_MATH = re.compile(r"c10::div_floor_integer\([^;]*?\)\)")
_WORK = re.compile(
    r"tmp\w*\s*[-+*/]\s|[-+*/]\s*tmp|fmadd|\.(?:exp|rsqrt|sqrt|sin|cos|neg|pow|reciprocal|sigmoid|tanh|log)\w*\("
    r"|in_ptr\d+\[[^;]*tmp|in_ptr\d+ \+[^;]*tmp"
)
_SOURCES: dict = {}


def _kernel_code(mod, name: str) -> str | None:
    path = getattr(mod, "__file__", None)
    if path not in _SOURCES:
        try:
            with open(path) as f:
                _SOURCES[path] = f.read()
        except (OSError, TypeError):
            _SOURCES[path] = ""
    m = re.search(
        rf"^{re.escape(name)} = .*?r\'\'\'(.*?)\'\'\'\)", _SOURCES[path], re.S | re.M
    )
    return m.group(1) if m else None


def install_early() -> None:
    """At plugin registration, on both sides: notes Inductor's modules and the
    lm_head layers (nothing is wrapped yet)."""
    if not enabled() or _INSTALLED[0]:
        return
    _INSTALLED[0] = True
    from torch._inductor import codecache
    from vllm.model_executor.layers import utils
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    load = codecache.PyCodeCache.load_by_key_path.__func__

    def load_by_key_path(klass, *args, **kwargs):
        mod = load(klass, *args, **kwargs)
        if not any(m is mod for m in _MODULES):
            _MODULES.append(mod)
        return mod

    codecache.PyCodeCache.load_by_key_path = classmethod(load_by_key_path)
    dispatch = utils.dispatch_cpu_unquantized_gemm

    def dispatch_cpu_unquantized_gemm(layer, remove_weight):
        out = dispatch(layer, remove_weight)
        if isinstance(layer, ParallelLMHead):
            _LM_HEADS.append(layer)
        return out

    utils.dispatch_cpu_unquantized_gemm = dispatch_cpu_unquantized_gemm


def _tagged(fn, tag: str):
    import torch

    def tagged(*args, **kwargs):
        with torch.profiler.record_function(tag):
            return fn(*args, **kwargs)

    return tagged


@contextlib.contextmanager
def _hooks():
    """The Inductor kernels, the lm_head and the attention entry points tagged."""
    import torch
    from vllm import _cpu_ops

    undo = []

    def swap(obj, name, tag):
        fn = getattr(obj, name)
        setattr(obj, name, _tagged(fn, tag))
        undo.append((obj, name, fn))

    try:
        for mod in _MODULES:
            for name, fn in list(vars(mod).items()):
                if "cpp_fused" in name and callable(fn):
                    fam = inductor_family(name, _kernel_code(mod, name))
                    swap(mod, name, f"{_TAG}inductor|{fam}:{name}")
        # The profiler doesn't see every op of ours called through its overload
        # (as the compiled graph does): those registered with custom_op.
        for op, packet in list(vars(torch.ops.hmd).items()):
            if isinstance(packet, torch._ops.OpOverloadPacket):
                swap(packet, "default", f"{_TAG}ours|{OURS.get(op, op)}")
        for layer in _LM_HEADS:
            if hasattr(layer, "cpu_linear"):
                swap(layer, "cpu_linear", f"{_TAG}scope|lm_head")
        # The logits processor's own torch ops (a softcap, a scale) belong to the
        # LM head.
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        swap(LogitsProcessor, "forward", f"{_TAG}scope|lm_head")
        for module, name, _ in WRAPPERS:
            mod = sys.modules.get(module)
            if mod is not None and callable(getattr(mod, name, None)):
                swap(mod, name, f"{_TAG}wrapper|{name}")
        for name in (
            "cpu_attention_with_kv_cache",
            "cpu_attn_get_scheduler_metadata",
            "cpu_attn_reshape_and_cache",
        ):
            fn = getattr(_cpu_ops, name, None)
            if fn is not None and _is_ours(fn):
                fam = VLLM[name.replace("cpu_attn_get_", "get_")]
                swap(_cpu_ops, name, f"{_TAG}ours|{fam}")
        _ACTIVE[0] = True
        yield
    finally:
        _ACTIVE[0] = False
        for obj, name, fn in reversed(undo):
            setattr(obj, name, fn)


def _is_ours(fn) -> bool:
    while hasattr(fn, "__wrapped__"):  # (famtimer's wrapper)
        fn = fn.__wrapped__
    return getattr(fn, "__module__", "").split(".")[0] in (
        "hmd_vllm",
        "helion_mlir_cpu_utils",
    )


def _classify(name: str):
    """(side, family, label) of a counted event, else None."""
    if name.startswith(_TAG):
        _, what, arg = name.split("|", 2)
        if what == "ours":
            return "ours", arg, arg
        if what == "inductor":
            fam, _, kernel = arg.partition(":")
            label = re.sub(r"_\d+$", "", kernel)  # the same kernel of several graphs
            if len(label) > 48:
                label = label[:45] + "..."
            return (
                ("other", "other", f"{label} [cast]")
                if fam == "cast"
                else ("fallback", fam, label)
            )
        return None
    ns, _, op = name.partition("::")
    op = op.split(".")[0]
    if ns == "hmd":
        return "ours", OURS.get(op, op), name
    if ns == "_C":
        return "fallback", VLLM.get(op, op), name
    if ns == "aten" and op not in _FREE and op not in _THROUGH:
        fam = TORCH.get(op)
        if fam is not None:
            return "fallback", fam, name
        # (Model compute of no family: its scope's family, else unmapped.)
        return (
            ("other", "other", name) if op in NOT_COMPUTE else ("fallback", None, name)
        )
    # (hmd_scope: our own profiler ranges, stats.OpScope; transparent.)
    if ns and _ and ns not in ("aten", "vllm", "autograd", "torch", "hmd_scope"):
        return "other", "other", name
    return None


def _inside_ours_ok(label: str, event) -> bool:
    ns, _, op = label.partition("::")
    op = op.split(".")[0]
    if ns != "aten" or op not in INSIDE_OURS:
        return False
    if op == "copy_":  # (a cast is a computation)
        dtypes = getattr(event, "input_dtypes", None) or []
        return len(dtypes) < 2 or dtypes[0] == dtypes[1]
    return True


def _count(events, steps) -> dict:
    per_step = [defaultdict(Counter) for _ in steps]
    seen = {}  # id(event) -> (step, scope family, class of the nearest counted ancestor)

    def context(e):
        chain = []
        while e is not None and id(e) not in seen:
            chain.append(e)
            e = e.cpu_parent
        ctx = seen[id(e)] if e is not None else (None, None, None)
        for e in reversed(chain):
            st, scope, inside = ctx
            if e.name.startswith(_TAG + "step|"):
                st = int(e.name.rsplit("|", 1)[1])
            elif e.name.startswith(_TAG + "scope|"):
                scope = e.name.rsplit("|", 1)[1]
            elif e.name.startswith(_TAG + "wrapper|"):
                if inside is not None and inside[0] == "ours":
                    inside = ("allowed", None, e.name)
            else:
                c = _classify(e.name)
                if c is not None:
                    side, fam, label = c
                    if scope is not None and fam in ("linear", None):
                        fam = scope
                    if inside is not None and inside[0] == "ours" and side != "ours":
                        # Inside ours: a fallback, unless allowed by design.
                        if _inside_ours_ok(label, e):
                            inside = ("allowed", None, label)
                        else:
                            if side == "other" or fam is None:
                                side, fam = "fallback", inside[1]
                            if st is not None:
                                per_step[st][side][(fam, f"{inside[2]}>{label}")] += 1
                            inside = (side, fam, label)
                    elif inside is None:
                        if fam is None:
                            fam = "unmapped"
                        if st is not None:
                            per_step[st][side][(fam, label)] += 1
                        inside = (side, fam, label)
            ctx = seen[id(e)] = (st, scope, inside)

    for e in events:
        context(e)
    out = {}
    kinds = sorted({k for k, *_ in steps})
    for kind in kinds:
        idx = [i for i, s in enumerate(steps) if s[0] == kind]
        rec = {"steps": len(idx), "families": {}, "other": {}}
        fams = {}
        for i in idx:
            for side in ("ours", "fallback"):
                for (fam, label), n in per_step[i][side].items():
                    f = fams.setdefault(
                        fam, {"ours": 0, "fallback": 0, "names": Counter()}
                    )
                    f[side] += n
                    if side == "fallback":
                        f["names"][label] += n
            for (_, label), n in per_step[i]["other"].items():
                rec["other"][label] = rec["other"].get(label, 0) + n
        k = len(idx)
        for fam in [f for f in FAMILIES if f in fams] + sorted(
            set(fams) - set(FAMILIES)
        ):
            f = fams[fam]
            rec["families"][fam] = {
                "ours": round(f["ours"] / k, 3),
                "fallback": round(f["fallback"] / k, 3),
                "fallback_ops": {
                    n: round(c / k, 3) for n, c in f["names"].most_common()
                },
            }
        rec["other"] = {n: round(c / k, 3) for n, c in sorted(rec["other"].items())}
        refused = getattr(sys.modules.get("hmd_vllm.layer"), "NOT_TAKEN", None)
        if refused:  # layers and blocks that keep the separate kernels, by reason
            rec["layers_refused"] = dict(refused)
        rec["all_ours"] = bool(fams) and all(f["fallback"] == 0 for f in fams.values())
        out[kind] = rec
    return out


def count(run, steps) -> dict:
    """``run()`` under the profiler; ``steps`` is the list it fills, one entry
    per engine step, the step's kind first. Per kind: calls per step."""
    import torch

    with (
        _hooks(),
        torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
        ) as prof,
    ):
        run()
    out = _count(prof.events(), steps)
    if not any(r["families"] for r in out.values()):
        raise RuntimeError("opcount: no op of any family was seen")
    return out


def table(counts: dict, prefix: str = "") -> str:
    """TSV of bench.json's ``op_counts``: per case, step kind and family the
    calls per step on our kernels and the fallbacks, by name."""
    lines = [f"{prefix}case\tsteps\tfamily\tours/step\tfallback/step\tfallback ops"]
    for case, kinds in counts.items():
        for kind, r in kinds.items():
            where = f"{prefix}{case}\t{kind} x{r['steps']}"
            for fam, f in r["families"].items():
                ops = ", ".join(f"{n} {c:g}" for n, c in f["fallback_ops"].items())
                lines.append(f"{where}\t{fam}\t{f['ours']:g}\t{f['fallback']:g}\t{ops}")
            other = ", ".join(f"{n} {c:g}" for n, c in r["other"].items())
            lines.append(f"{where}\tother torch ops\t\t\t{other}")
            for why, n in r.get("layers_refused", {}).items():
                lines.append(f"{where}\tnot in a layer op: {why}\t{n}\t\t")
            lines.append(f"{where}\tALL OURS: {'yes' if r['all_ours'] else 'NO'}\t\t\t")
    return "\n".join(lines)


def verdict(info: dict, cases=None) -> str:
    """One line for a run's bench.json: the fallbacks per step, or none."""
    counts = info.get("op_counts")
    if not counts:
        return "op counts: not recorded"
    bad = [
        f"{case} {kind} {fam} {f['fallback']:g}/step"
        for case, kinds in counts.items()
        if cases is None or case in cases
        for kind, r in kinds.items()
        for fam, f in r["families"].items()
        if f["fallback"]
    ]
    return "op counts: " + (
        "FALLBACKS: " + "; ".join(bad) if bad else "every op on our kernels"
    )
