"""Probe: symbols for our JIT'd kernels in `perf` (HMD_VLLM_PERFMAP=1).

The MLIR ExecutionEngine of the venv's MLIR has no perf JIT listener (LLVM built
without LLVM_USE_PERF: only the GDB registration listener is in libMLIRPythonCAPI.so),
so perf sees JIT code as anonymous memory. This writes perf's map file instead:
after lighthouse's Runner creates an engine, its object file is dumped
(ExecutionEngine.dump_to_object_file), the object's function symbols are read with
`nm`, one exported packed wrapper (`_mlir_<name>`) is looked up in the engine
(raw_lookup) to get the load address of the object's .text, and every .text function
is appended to /tmp/perf-<pid>.map as "<addr> <size> <name>" (hex). perf report then
names samples in JIT code. Assumes the engine loads .text as one section (offsets
kept): checked by looking up a second exported symbol where there is one.
Objects go to $HMD_VLLM_PERFMAP_DIR (default /tmp/hmd-perfmap-<pid>)."""

import os
import subprocess

_N = [0]
LOG = []


def _text_symbols(obj: str) -> list[tuple[int, int, str]]:
    out = subprocess.run(
        ["nm", "-S", "--defined-only", obj], capture_output=True, text=True, check=True
    ).stdout
    syms = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[2] in ("T", "t"):
            syms.append((int(parts[0], 16), int(parts[1], 16), parts[3]))
    return syms


def write_map(engine) -> None:
    pid = os.getpid()
    d = os.environ.get("HMD_VLLM_PERFMAP_DIR", f"/tmp/hmd-perfmap-{pid}")
    os.makedirs(d, exist_ok=True)
    _N[0] += 1
    obj = os.path.join(d, f"k{_N[0]}.o")
    try:
        engine.dump_to_object_file(obj)
        syms = _text_symbols(obj)
    except Exception as e:  # noqa: BLE001 - a probe: record and go on
        LOG.append(f"k{_N[0]}: dump/nm failed: {e!r}")
        return
    bases = []
    for value, _size, name in syms:
        if not name.startswith("_mlir_") or name.startswith("_mlir_ciface_"):
            continue
        try:
            addr = engine.raw_lookup(name[len("_mlir_") :])
        except Exception:  # noqa: BLE001
            continue
        if addr:
            bases.append(addr - value)
        if len(bases) == 2:
            break
    if not bases:
        LOG.append(f"k{_N[0]}: no exported packed wrapper found ({len(syms)} symbols)")
        return
    if len(bases) == 2 and bases[0] != bases[1]:
        LOG.append(f"k{_N[0]}: .text not contiguous ({bases[0]:#x} vs {bases[1]:#x})")
        return
    base = bases[0]
    with open(f"/tmp/perf-{pid}.map", "a") as f:
        for value, size, name in syms:
            f.write(f"{base + value:x} {max(size, 1):x} hmd:k{_N[0]}:{name}\n")
    LOG.append(
        f"k{_N[0]}: {len(syms)} symbols at base {base:#x} (checked with {len(bases)} lookups)"
    )


def install() -> None:
    from lighthouse.execution import runner

    get = runner.Runner._get_engine

    def _get_engine(self):
        engine = get(self)
        write_map(engine)
        return engine

    runner.Runner._get_engine = _get_engine
    import atexit

    def dump_log():
        d = os.environ.get("HMD_VLLM_PERFMAP_DIR", f"/tmp/hmd-perfmap-{os.getpid()}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "log.txt"), "w") as f:
            f.write("\n".join(LOG) + "\n")

    atexit.register(dump_log)
