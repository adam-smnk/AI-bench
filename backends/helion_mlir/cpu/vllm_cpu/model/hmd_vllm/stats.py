"""Per-process counters of the swapped-in ops and of Helion-MLIR compiles.

Counters: calls per op (and per token count T), compiles (helion-mlir's
``compile_kernel``: trace, MLIR lowering and JIT of one kernel form) with their
wall time, and JIT compiles proper (``execution._compile_entry``, the cache
misses of identical modules). Written as JSON to ``$HMD_VLLM_STATS/<pid>.json``
at exit, if that directory is set."""

from __future__ import annotations

import atexit
import collections
import functools
import json
import os
import threading
import time

_LOCK = threading.RLock()  # reentrant: the GC callback may run inside a locked section
CALLS: collections.Counter = collections.Counter()
TOKENS: dict[str, set] = collections.defaultdict(set)
EVENTS: collections.Counter = collections.Counter()
COMPILES: list[dict] = []
JITS: list[float] = []
_CURRENT_OP: list[str] = []
_INSTALLED = False


_LAST_DUMP = [0.0]
_CALL_DUMP_SECONDS = float(os.environ.get("HMD_VLLM_FLUSH_SECONDS", "0")) or float(
    "inf"
)


# Diagnostics (HMD_VLLM_DIAG=1): time and calls per (op, T), per linear shape,
# refusals of prepared native calls per op, argument signatures.
OP_T: dict = collections.defaultdict(lambda: [0, 0.0])  # "op|T" -> [calls, seconds]
_LAST_T: dict = {}
SLOW: list = []  # (op, T, seconds, end time) of compile-free op calls over 2 ms
SHAPE_T: dict = collections.defaultdict(lambda: [0, 0.0])  # "kind|M|N|K" -> [calls, s]
SUB: dict = collections.defaultdict(
    lambda: [0, 0.0]
)  # "part|T" -> [calls, s] (diagnostics)


def sub(part: str, tokens, dt: float) -> None:
    rec = SUB[f"{part}|{tokens}"]
    rec[0] += 1
    rec[1] += dt


def call(op: str, tokens: int | None = None) -> None:
    _LAST_T[op] = tokens
    with _LOCK:
        CALLS[op] += 1
        if tokens is not None:
            TOKENS[op].add(int(tokens))
    now = time.monotonic()
    if (
        now - _LAST_DUMP[0] > _CALL_DUMP_SECONDS
    ):  # the engine process may be killed, not exit
        _LAST_DUMP[0] = now
        _dump()


def event(name: str) -> None:
    with _LOCK:
        EVENTS[name] += 1


# Op time outside compiles, per wall-clock second (int(time.time())) and op, so
# that a driver can sum it over its own timed window.
TIME_BINS: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
_COMPILE_SECONDS = [0.0]  # compile time so far (this process)
_PROFILE = os.environ.get("HMD_VLLM_PROFILE") == "1"


class OpScope:
    """Attributes the compiles inside it to ``op`` and adds its time, without
    the compiles inside it, to ``TIME_BINS``."""

    def __init__(self, op: str) -> None:
        self.op = op

    def __enter__(self):
        _CURRENT_OP.append(self.op)
        if _PROFILE:  # named range for the torch profiler (per-op share runs only)
            import torch

            self.rf = torch.profiler.record_function("hmd_scope::" + self.op)
            self.rf.__enter__()
        self.t0 = time.perf_counter()
        self.c0 = _COMPILE_SECONDS[0]

    def __exit__(self, *exc):
        _CURRENT_OP.pop()
        dt = time.perf_counter() - self.t0 - (_COMPILE_SECONDS[0] - self.c0)
        if self.c0 == _COMPILE_SECONDS[0]:  # calls without a compile inside
            rec = OP_T[f"{self.op}|{_LAST_T.get(self.op)}"]
            rec[0] += 1
            rec[1] += dt
            if dt > 2e-3 and len(SLOW) < 2000:  # compile-free calls over 2 ms
                SLOW.append(
                    (self.op, _LAST_T.get(self.op), round(dt, 5), round(time.time(), 4))
                )
        if _PROFILE:
            self.rf.__exit__(*exc)
        with _LOCK:
            TIME_BINS[int(time.time())][self.op] += dt


STEPS: list = []  # (kind, t0, t1, [(req, tokens)] or None), see plugin._trace_steps
_FLUSHER = [False]


def step(kind: str, t0: float, t1: float, sched) -> None:
    with _LOCK:
        STEPS.append((kind, round(t0, 6), round(t1, 6), sched))


GC_PAUSES: list = []  # (end time, generation, seconds) of collections over 1 ms
_GC_T0 = [0.0]


def _gc_callback(phase: str, info: dict) -> None:
    if phase == "start":
        _GC_T0[0] = time.perf_counter()
        return
    dt = time.perf_counter() - _GC_T0[0]
    # No lock here (a collection can start inside any locked section of any thread):
    # list.append is atomic under the GIL; summary() copies the list.
    if dt > 1e-3:
        GC_PAUSES.append((round(time.time(), 4), info.get("generation"), round(dt, 5)))


def install_flusher() -> None:
    if _FLUSHER[0]:
        return
    _FLUSHER[0] = True
    import gc

    gc.callbacks.append(_gc_callback)  # Python GC pauses, per second (TIME_BINS)

    # Each dump formats the whole summary as JSON under the GIL: it stalls the model's
    # Python for that long. HMD_VLLM_FLUSH_SECONDS: period of the dumps; default 0 =
    # none, only at exit (the in-process engine exits normally; set it for the
    # multiprocess engine, whose worker may be killed).
    every = float(os.environ.get("HMD_VLLM_FLUSH_SECONDS", "0"))
    if every <= 0:
        return

    def flusher() -> None:  # the engine process may be killed at the end, not exit
        while True:
            time.sleep(every)
            try:
                _dump()
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=flusher, name="hmd-stats", daemon=True).start()


def install_compile_hooks() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    install_flusher()
    from helion_mlir_backend._compiler import execution
    from helion_mlir_backend._compiler.mlir import driver

    inner = driver.compile_kernel

    @functools.wraps(inner)
    def compile_kernel(hf, config, env, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return inner(hf, config, env, *args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            with _LOCK:
                _COMPILE_SECONDS[0] += dt
                COMPILES.append(
                    {
                        "at": round(time.time(), 3),
                        "op": _CURRENT_OP[-1] if _CURRENT_OP else "?",
                        "kernel": getattr(hf, "name", None)
                        or str(getattr(hf, "fn", "?")),
                        "seconds": round(dt, 4),
                    }
                )

    driver.compile_kernel = compile_kernel

    jit = execution._compile_entry

    @functools.wraps(jit)
    def _compile_entry(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return jit(*args, **kwargs)
        finally:
            with _LOCK:
                JITS.append(time.perf_counter() - t0)

    execution._compile_entry = _compile_entry


def summary() -> dict:
    per_op: dict[str, dict] = collections.defaultdict(
        lambda: {"count": 0, "seconds": 0.0}
    )
    for c in COMPILES:
        per_op[c["op"]]["count"] += 1
        per_op[c["op"]]["seconds"] += c["seconds"]
    return {
        "pid": os.getpid(),
        "ops": os.environ.get("HMD_VLLM_OPS", ""),
        "calls": dict(CALLS),
        "token_counts": {k: sorted(v) for k, v in TOKENS.items()},
        "events": dict(EVENTS),
        "compiles": len(COMPILES),
        "compile_seconds": round(sum(c["seconds"] for c in COMPILES), 3),
        "compiles_per_op": {
            k: {"count": v["count"], "seconds": round(v["seconds"], 3)}
            for k, v in per_op.items()
        },
        "jit_compiles": len(JITS),
        "jit_seconds": round(sum(JITS), 3),
        "compile_list": COMPILES,
        "threads": _threads(),
        "steps": STEPS,
        "gc_pauses": list(GC_PAUSES),
        "op_t": {k: [v[0], round(v[1], 6)] for k, v in list(OP_T.items())},
        "shape_t": {k: [v[0], round(v[1], 6)] for k, v in list(SHAPE_T.items())},
        "sub": {k: [v[0], round(v[1], 6)] for k, v in list(SUB.items())},
        "slow_calls": list(SLOW),
        "time_bins": {
            str(k): {o: round(v, 6) for o, v in c.items()} for k, c in TIME_BINS.items()
        },
    }


def _threads() -> dict:
    """What the kernels see for the thread count in this process."""
    import torch

    try:
        from helion_mlir_cpu_utils.kernels import omp_threads

        ours = omp_threads()
    except Exception as e:  # noqa: BLE001
        ours = repr(e)
    return {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "KMP_AFFINITY": os.environ.get("KMP_AFFINITY"),
        "omp_threads": ours,
        "torch_threads": torch.get_num_threads(),
        "affinity_cpus": len(os.sched_getaffinity(0)),
    }


_DUMP_LOCK = threading.RLock()


def _dump() -> None:
    try:
        with _DUMP_LOCK:
            _dump_locked()
    except Exception:  # noqa: BLE001  (stats must never break a run)
        pass


def _dump_locked() -> None:
    d = os.environ.get("HMD_VLLM_STATS")
    if not d or not (CALLS or COMPILES or STEPS):
        return
    os.makedirs(d, exist_ok=True)
    with _LOCK:
        data = summary()
    tmp = os.path.join(d, f".{os.getpid()}.{threading.get_ident()}.json.tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, os.path.join(d, f"{os.getpid()}.json"))


atexit.register(_dump)


# HMD_VLLM_LEAN=1: no per-call bookkeeping in our ops (call counts, op scopes,
# per-op times): what a deployment would run. Steps, compiles and events still work.
# HMD_VLLM_NOSTATS=1: the same without changing how the ops are registered.
NOSTATS = (
    os.environ.get("HMD_VLLM_LEAN") == "1" or os.environ.get("HMD_VLLM_NOSTATS") == "1"
)
if NOSTATS:

    def call(op: str, tokens: int | None = None) -> None:  # noqa: F811
        return None

    class OpScope:  # noqa: F811
        __slots__ = ()

        def __init__(self, op: str) -> None:
            pass

        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return None
