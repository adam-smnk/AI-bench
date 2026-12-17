"""Release TCMalloc's free memory after the model is loaded.

The packed linears come from the backend's output pool (its own mappings), so
the parameters vLLM drops after packing stay resident in the preloaded
TCMalloc's page heap; vLLM's oneDNN packs come from malloc and reuse them. The
plugin installs this on both sides of a comparison unless
``HMD_VLLM_TCMALLOC_RELEASE=0``: after the worker's ``load_model`` and
``compile_or_warm_up_model``, ``MallocExtension_ReleaseFreeMemory`` hands the
free memory back to the OS, and an event records the RSS before and after
(``tcmalloc_release:unavailable`` without TCMalloc)."""

import ctypes
import os


def enabled() -> bool:
    return os.environ.get("HMD_VLLM_TCMALLOC_RELEASE", "1") == "1"


def _rss_gb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1e6
    return 0.0


def install() -> None:
    from vllm.v1.worker import cpu_worker

    from . import stats

    try:
        release = ctypes.CDLL(None).MallocExtension_ReleaseFreeMemory
    except AttributeError:
        stats.event("tcmalloc_release:unavailable")
        return
    cls = cpu_worker.CPUWorker
    for name in ("load_model", "compile_or_warm_up_model"):
        original = getattr(cls, name)

        def wrapped(self, *args, _original=original, _name=name, **kwargs):
            out = _original(self, *args, **kwargs)
            before = _rss_gb()
            release()
            stats.event(f"tcmalloc_release:{_name}:{before:.2f}->{_rss_gb():.2f}GB")
            return out

        setattr(cls, name, wrapped)
