"""Keeps CPython from unmapping memory on every call.

CPython 3.12 keeps Python frames in 16 KiB chunks and unmaps a chunk as soon as
its first frame returns. A call whose frames cross a chunk boundary therefore
maps, faults and unmaps one each time, and an munmap in a process with a busy
OpenMP team interrupts every core of the team. Which call does depends on the
Python call depth alone.

``install()`` puts an arena allocator (``PyObject_SetArenaAllocator``, public API)
over CPython's that keeps up to 4 freed blocks per size: the chunks and pymalloc's
1 MiB arenas, at most a few MiB in all. ``HMD_VLLM_ARENA_CACHE=1`` makes the plugin
call it at import when ops of ours are on (off by default).

``_arena_cache.c`` is built with the system C compiler on first use, once per
Python, compiler and source version, into ``HMD_VLLM_NATIVE_CACHE`` (default
``~/.cache/hmd_vllm``). Without a compiler nothing changes but the speed."""

import fcntl
import hashlib
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile

_SOURCE = Path(__file__).with_name("_arena_cache.c")
_MODULE: list = []


def enabled() -> bool:
    return os.environ.get("HMD_VLLM_ARENA_CACHE", "0") == "1"


def _compiler() -> str:
    for name in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if name and (path := shutil.which(name)):
            return path
    raise RuntimeError("no C compiler found (set CC)")


def _build() -> Path:
    cc = _compiler()
    flags = ["-O2", "-std=c11", "-shared", "-fPIC"]
    include = sysconfig.get_paths()["include"]
    version = subprocess.run(
        [cc, "--version"], capture_output=True, text=True, check=True, timeout=60
    ).stdout
    parts = [_SOURCE.read_text(), sys.version, platform.machine(), version, *flags]
    key = hashlib.sha256("\0".join(parts).encode()).hexdigest()[:20]
    root = os.environ.get("HMD_VLLM_NATIVE_CACHE")
    cache = Path(root) if root else Path.home() / ".cache" / "hmd_vllm"
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / f"_arena_cache-{key}{sysconfig.get_config_var('EXT_SUFFIX')}"
    if lib.exists():
        return lib
    with open(cache / "build.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not lib.exists():
            fd, out = tempfile.mkstemp(dir=cache, suffix=".so.tmp")
            os.close(fd)
            done = subprocess.run(
                [cc, *flags, "-isystem", include, str(_SOURCE), "-o", out],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if done.returncode:
                raise RuntimeError(f"{cc} failed: {done.stderr[-2000:]}")
            os.chmod(out, 0o755)
            os.replace(out, lib)
    return lib


def module():
    """The extension module, built on first use (raises if it can't be)."""
    if not _MODULE:
        path = str(_build())
        loader = importlib.machinery.ExtensionFileLoader("_arena_cache", path)
        spec = importlib.util.spec_from_file_location(
            "_arena_cache", path, loader=loader
        )
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        _MODULE.append(mod)
    return _MODULE[0]


def install() -> str:
    """Installs the cache; "on", or why not (never raises)."""
    try:
        module().install()
    except Exception as e:  # noqa: BLE001 - only speed depends on it
        return f"unavailable: {e}"
    return "on"
