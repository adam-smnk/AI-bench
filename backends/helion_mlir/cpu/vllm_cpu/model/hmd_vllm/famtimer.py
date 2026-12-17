"""Symmetric per-family timers, ours and unmodified vLLM (HMD_VLLM_FAMTIME=1).

The same wrapper on both sides: ``time.perf_counter_ns`` around the call, the time and a
count added to two preallocated lists indexed by family (no locks, no per-call dict or
object). ``bench.py`` reads the lists before and after every engine step, so a step's
family sums come with its kind (prefill / decode / mixed) and wall time; "other" is the
step time minus the families.

Entry points per family (each call counted once: the outermost wrapped call wins):
  linear    in the compiled graph: ours torch.ops.hmd.linear.default, vLLM
            torch.ops._C.onednn_mm.default
  lm_head   the ParallelLMHead's ``cpu_linear`` (both sides set it in
            dispatch_cpu_unquantized_gemm; called outside the graph)
  attn      vllm._cpu_ops.cpu_attention_with_kv_cache; attn_meta: cpu_attn_get_scheduler_metadata
            (ours replaces these module functions; the wrapper goes around what is there)
  kv_write  vllm._cpu_ops.cpu_attn_reshape_and_cache
  norm, act, rope, embed
            ours: torch.ops.hmd.{rms_norm,fused_add_rms_norm}, silu_and_mul, rope_neox,
            embedding (.default); both sides: Inductor's generated cpp_fused_* kernels,
            named by share.py's rules (vLLM fuses its norm, act and rope there)
  inductor_other  the other cpp_fused_* kernels (residual adds, casts, ...)
Not covered: Python and dispatch glue between ops, aten ops outside these entry points
(they land in "other").

install_early() at plugin registration (wraps lm_head dispatch and Inductor's kernel
loading; both run at model load and compile); install_ops() after the warm-up (the
graph's op overloads: Dynamo reads an overload's attributes when it traces, so they are
replaced only once everything is compiled; the compiled code looks them up per call)."""

import array
import os
import time

# HMD_VLLM_FAMTIME_LINSPLIT=1 times the graph's linears per Llama projection instead of "linear"
# (by the output's columns: 6144 qkv, 28672 gate_up, else o after a qkv call and down after a gate_up call).
LINSPLIT = os.environ.get("HMD_VLLM_FAMTIME_LINSPLIT") == "1"
FAMILIES = (
    "linear",
    "linear_qkv",
    "linear_o",
    "linear_gu",
    "linear_down",
    "lm_head",
    "attn",
    "kv_write",
    "norm",
    "act",
    "rope",
    "embed",
    "inductor_other",
    "attn_meta",
    "layer",
    "native",
    # install_parts(): inclusive host parts of an engine step, and the native calls in two
    "schedule",
    "update",
    "process_outputs",
    "execute_model",
    "prepare_inputs",
    "prepare_attn",
    "sample_tokens",
    "forward",
    "forward_native",
    "layer_native",
    # The MoE: ours hmd::moe_experts and hmd::moe_topk, vLLM's _C::cpu_fused_moe (the
    # gate's _C::weight_packed_linear counts as linear, vLLM's routing as Inductor's)
    "moe",
    "moe_router",
)
IDX = {f: i for i, f in enumerate(FAMILIES)}
NS = [0] * len(FAMILIES)  # total ns per family
CALLS = [0] * len(FAMILIES)
_DEPTH = [0]  # >0 inside a wrapped call: nested wrapped calls are not counted again
NATIVE = os.environ.get("HMD_VLLM_FAMTIME") == "native"  # see install_native()
ENABLED = NATIVE or os.environ.get("HMD_VLLM_FAMTIME") == "1"
_INSTALLED = {"early": False, "ops": False}
# HMD_VLLM_CALLLOG=1 appends (family index, start ns, ns) per counted call to LOG.
CALLLOG = os.environ.get("HMD_VLLM_CALLLOG") in ("1", "2", "3")
# HMD_VLLM_CALLLOG=2: entries get a 4th field, the call's minor faults (getrusage, read outside the timed window)
CALLLOG_FLT = os.environ.get("HMD_VLLM_CALLLOG") == "2"
LOG: list = []
# HMD_VLLM_CALLLOG=3: entries are (family, t0, ns, name, args, results), the last two lists of (data_ptr, shape)
# of the call's tensors (no references kept); HMD_VLLM_INDSRC=DIR copies Inductor's generated modules to DIR.
CALLLOG_PTR = os.environ.get("HMD_VLLM_CALLLOG") == "3"


def _ptrs(xs):
    out = []
    for x in xs:
        if hasattr(x, "data_ptr"):
            out.append((x.data_ptr(), list(x.shape), str(x.dtype)))
        elif isinstance(x, (tuple, list)):
            out.extend(_ptrs(x))
    return out


# HMD_VLLM_SUBLOG=1 appends (code, start ns, ns) to SUBLOG (one flat array('q')) per call of the
# families in SUBCODES and of the sub-calls install_sub() wraps (counted at any depth); bench.py stores each
# step's index range and writes DIR/sublog.bin. HMD_VLLM_SUBLOG=2: more of our attention's host path.
SUBCODES = {
    "attn": 0,
    "attn_meta": 1,
    "kv_write": 2,
    "native": 3,
    "plan_items": 4,
    "rope": 5,
    "py_attn": 6,
    "rows_entry": 7,
    "vnni_views": 8,
    "scratch": 9,
}
SUBLOG = array.array("q")
SUBLOG_ON = os.environ.get("HMD_VLLM_SUBLOG") in ("1", "2")
SUBLOG_DIAG = os.environ.get("HMD_VLLM_SUBLOG") == "2"
LAYERS: list = []  # linear layers (not lm_head) in GEMM-dispatch order, both sides


def wrap(fn, fam: str, name: str = ""):
    i = IDX[fam]
    clock = time.perf_counter_ns
    depth = _DEPTH
    ns, calls = NS, CALLS
    log, log_on, flt = LOG, CALLLOG, CALLLOG_FLT
    code = SUBCODES.get(fam) if SUBLOG_ON else None
    sublog = SUBLOG.extend
    import resource

    ru = resource.getrusage
    RS = resource.RUSAGE_SELF

    def timed(*args, **kwargs):
        if depth[0]:
            return fn(*args, **kwargs)
        depth[0] = 1
        f0 = ru(RS).ru_minflt if flt else 0
        if CALLLOG_PTR:
            t0 = clock()
            out = fn(*args, **kwargs)
            d = clock() - t0
            ns[i] += d
            calls[i] += 1
            depth[0] = 0
            log.append((i, t0, d, name or fam, _ptrs(args), _ptrs([out])))
            return out
        t0 = clock()
        try:
            return fn(*args, **kwargs)
        finally:
            d = clock() - t0
            ns[i] += d
            calls[i] += 1
            depth[0] = 0
            if log_on:
                log.append((i, t0, d, ru(RS).ru_minflt - f0) if flt else (i, t0, d))
            if code is not None:
                sublog((code, t0, d))

    timed._hmd_famtime = True
    timed.__wrapped__ = fn
    return timed


def wrap_linear_split(fn):
    clock = time.perf_counter_ns
    depth = _DEPTH
    ns, calls = NS, CALLS
    log, log_on = LOG, CALLLOG
    iq, io, ig, idn, il = (
        IDX["linear_qkv"],
        IDX["linear_o"],
        IDX["linear_gu"],
        IDX["linear_down"],
        IDX["linear"],
    )
    last = [il]

    def timed(*args, **kwargs):
        if depth[0]:
            return fn(*args, **kwargs)
        depth[0] = 1
        t0 = clock()
        out = None
        try:
            out = fn(*args, **kwargs)
            return out
        finally:
            d = clock() - t0
            # vLLM's _C.onednn_mm writes its first argument and returns None.
            res = out if out is not None else (args[0] if args else None)
            n = int(res.shape[-1]) if hasattr(res, "shape") else 0
            if n == 6144:
                i = iq
            elif n == 28672:
                i = ig
            elif n == 4096 and last[0] == iq:
                i = io
            elif n == 4096 and last[0] == ig:
                i = idn
            else:
                i = il
            last[0] = i
            ns[i] += d
            calls[i] += 1
            depth[0] = 0
            if log_on:
                log.append((i, t0, d))

    timed._hmd_famtime = True
    timed.__wrapped__ = fn
    return timed


def snapshot() -> tuple[list[int], list[int]]:
    return NS[:], CALLS[:]


def inductor_family(name: str) -> str:
    n = name.lower()
    if "rsqrt" in n or "mean" in n:
        return "norm"
    if "silu" in n or "sigmoid" in n:
        return "act"
    if "index_select" in n or "cos" in n or "sin" in n:
        return "rope"
    if "embedding" in n:
        return "embed"
    return "inductor_other"


BY_KERNEL: dict = {}  # install_native(): kernel -> [ns, calls]


def _kernel_label(entry) -> str:
    """The kernel's name, a GEMM's with its weight's ``[N, K]``."""
    name = getattr(entry.kernel, "name", None) or type(entry.kernel).__name__
    bound = entry.bound
    if "matmul_prepacked" in name and bound and getattr(bound[0], "ndim", 0) == 4:
        panels, pairs, panel, vnni = bound[0].shape
        name = f"{name}[{panels * panel}x{pairs * vnni}]"
    return name


def install_native() -> None:
    """HMD_VLLM_FAMTIME=native: only the prepared native calls of our kernels
    (``Entry.call``), as family ``native``, and the layer family's op: on both the
    per-op path and the layer family the step minus ``native`` is the time outside
    our kernels."""
    from helion_mlir_cpu_utils import vllm_prepared as vp

    i, clock, ns, calls = IDX["native"], time.perf_counter_ns, NS, CALLS
    init = vp.Entry.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        native = self.call
        if native is vp.refused:
            return
        rec = BY_KERNEL.setdefault(_kernel_label(self), [0, 0])

        def call(*a):
            t0 = clock()
            out = native(*a)
            d = clock() - t0
            ns[i] += d
            calls[i] += 1
            rec[0] += d
            rec[1] += 1
            if CALLLOG:
                LOG.append((i, t0, d))
            return out

        self.call = call

    vp.Entry.__init__ = __init__


def install_parts(engine) -> None:
    """The step's host parts (families named after the methods), and
    the native calls' time inside the model's forward and inside the layer ops."""
    core = engine.engine_core.engine_core
    runner = core.model_executor.driver_worker.worker.model_runner
    clock, ns, calls, native = time.perf_counter_ns, NS, CALLS, IDX["native"]

    def part(obj, attr: str, key: str, inner: str = "") -> None:
        fn, i, j = getattr(obj, attr), IDX[key], IDX.get(inner)

        def timed(*args, **kwargs):
            n0, t0 = ns[native], clock()
            try:
                return fn(*args, **kwargs)
            finally:
                ns[i] += clock() - t0
                calls[i] += 1
                if j is not None:
                    ns[j] += ns[native] - n0

        object.__setattr__(obj, attr, timed)

    part(core.scheduler, "schedule", "schedule")
    part(core.scheduler, "update_from_output", "update")
    part(engine.output_processor, "process_outputs", "process_outputs")
    for name in ("execute_model", "prepare_inputs", "prepare_attn", "sample_tokens"):
        part(runner, name, name)
    part(runner.model, "forward", "forward", "forward_native")
    import torch

    if hasattr(torch.ops.hmd, "decoder_layer"):
        part(torch.ops.hmd.decoder_layer, "default", "layer", "layer_native")


def install_early() -> None:
    if not ENABLED or _INSTALLED["early"]:
        return
    _INSTALLED["early"] = True
    if NATIVE:
        install_native()
        return
    from torch._inductor import codecache
    from vllm.model_executor.layers import utils
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    dispatch = utils.dispatch_cpu_unquantized_gemm  # ours if the plugin replaced it

    def dispatch_cpu_unquantized_gemm(layer, remove_weight):
        lin2d = layer.weight.ndim == 2 and not layer.weight.is_meta
        out = dispatch(layer, remove_weight)
        if (
            lin2d
            and not isinstance(layer, VocabParallelEmbedding)
            and hasattr(layer, "cpu_linear")
        ):
            LAYERS.append(layer)
        if isinstance(layer, ParallelLMHead) and hasattr(layer, "cpu_linear"):
            layer.cpu_linear = wrap(layer.cpu_linear, "lm_head")
        return out

    utils.dispatch_cpu_unquantized_gemm = dispatch_cpu_unquantized_gemm

    load = codecache.PyCodeCache.load_by_key_path.__func__

    def load_by_key_path(klass, *args, **kwargs):
        mod = load(klass, *args, **kwargs)
        for name, fn in list(vars(mod).items()):
            if (
                "cpp_fused" in name
                and callable(fn)
                and not getattr(fn, "_hmd_famtime", False)
            ):
                setattr(mod, name, wrap(fn, inductor_family(name), name))
        if os.environ.get("HMD_VLLM_INDSRC") and getattr(mod, "__file__", None):
            import shutil

            os.makedirs(os.environ["HMD_VLLM_INDSRC"], exist_ok=True)
            shutil.copy(mod.__file__, os.environ["HMD_VLLM_INDSRC"])
        return mod

    codecache.PyCodeCache.load_by_key_path = classmethod(load_by_key_path)


def install_ops() -> list[str]:
    """Wrap the graph's op overloads and vLLM's attention entry points; returns what was wrapped."""
    if not ENABLED or NATIVE or _INSTALLED["ops"]:
        return ["native"] if NATIVE else []
    _INSTALLED["ops"] = True
    import torch
    from vllm import _cpu_ops

    done = []
    for ns, name, fam in (
        ("hmd", "linear", "linear"),
        ("_C", "onednn_mm", "linear"),
        ("hmd", "rms_norm", "norm"),
        ("hmd", "fused_add_rms_norm", "norm"),
        ("hmd", "silu_and_mul", "act"),
        ("hmd", "rope_neox", "rope"),
        ("hmd", "embedding", "embed"),
        ("hmd", "decoder_layer", "layer"),
        ("hmd", "gemma4_moe_layer", "layer"),
        ("hmd", "moe_experts", "moe"),
        ("_C", "cpu_fused_moe", "moe"),
        ("hmd", "moe_topk", "moe_router"),
        ("_C", "weight_packed_linear", "linear"),
        ("hmd", "qk_norm_rope", "rope"),
    ):
        space = getattr(torch.ops, ns)
        if not hasattr(space, name):
            continue
        packet = getattr(space, name)
        try:
            packet.default = (
                wrap_linear_split(packet.default)
                if LINSPLIT and fam == "linear"
                else wrap(packet.default, fam, f"{ns}.{name}")
            )
        except Exception:  # noqa: BLE001 - not every overload packet takes the attribute
            continue
        done.append(f"{ns}.{name}")
    for name, fam in (
        ("cpu_attention_with_kv_cache", "attn"),
        ("cpu_attn_get_scheduler_metadata", "attn_meta"),
        ("cpu_attn_reshape_and_cache", "kv_write"),
    ):
        if hasattr(_cpu_ops, name):
            setattr(_cpu_ops, name, wrap(getattr(_cpu_ops, name), fam, name))
            done.append(f"_cpu_ops.{name}")
    if SUBLOG_ON:
        done += install_sub()
    return done


def sub_wrap(fn, tag: str):
    """``fn`` timed into SUBLOG under ``tag`` at any depth."""
    code = SUBCODES[tag]
    clock = time.perf_counter_ns
    log = SUBLOG.extend

    def timed(*args, **kwargs):
        t0 = clock()
        try:
            return fn(*args, **kwargs)
        finally:
            log((code, t0, clock() - t0))

    timed._hmd_sub = True
    return timed


def install_sub() -> list[str]:
    """The attention's native call on both sides, and ours' plan building.
    vLLM: torch.ops._C.cpu_attention_with_kv_cache (dispatcher + C++ op), looked up per call by
    vllm._cpu_ops. Ours: every prepared Entry of the attention kernel gets a timed ``call``
    (the C++ native entry: argument checks and the kernel), and _plan_items is timed."""
    import sys

    import torch

    done = []
    pa = sys.modules.get("helion_mlir_cpu_utils.vllm_paged_attention")
    if pa is not None and os.environ.get("HMD_VLLM_OPS", ""):
        kern = pa._attention_kernel()
        n = 0
        for e in pa._PREPARED.entries.values():
            if e.kernel is kern and not getattr(e.call, "_hmd_sub", False):
                e.call = sub_wrap(e.call, "native")
                n += 1
        pa._plan_items = sub_wrap(pa._plan_items, "plan_items")
        if SUBLOG_DIAG:
            pa.attention_with_kv_cache = sub_wrap(pa.attention_with_kv_cache, "py_attn")
            pa._rows_entry = sub_wrap(pa._rows_entry, "rows_entry")
            pa._vnni_views = sub_wrap(pa._vnni_views, "vnni_views")
            pa._scratch = sub_wrap(pa._scratch, "scratch")
            done.append("diag: py_attn, _rows_entry, _vnni_views, _scratch")
        done.append(f"ours native entries {n}, _plan_items")
    else:
        packet = torch.ops._C.cpu_attention_with_kv_cache
        setattr(torch.ops._C, "cpu_attention_with_kv_cache", sub_wrap(packet, "native"))
        done.append("vllm torch.ops._C.cpu_attention_with_kv_cache")
    return done
