"""Is the loaded model's RoPE table good?

vLLM makes its cos/sin table with torch when the model loads, and a process's
first threaded ``cos()`` may be off by up to 1.5e-4 in blocks of 64 positions
(``sin()`` and later calls weren't). Every kernel then gets wrong positions, so
the run's tokens and logprobs can't be compared with another's; its timings are
unaffected. That happened in both of the first two model runs checked.

:func:`warm_up`, before the model is made, lets the harness make that first call,
for every side alike; vLLM isn't touched. :func:`check` computes each table again
with one thread, by vLLM's own code, and counts the entries that differ. vLLM's
table stays as it is."""

import os

import torch


def warm_up() -> None:
    """The process's first threaded vector-math calls. HMD_ROPE_WARMUP=0: none, as
    vLLM runs by itself."""
    if os.environ.get("HMD_ROPE_WARMUP", "1") == "1":
        x = torch.arange(1 << 18, dtype=torch.float32) * 0.01
        x.sin()
        x.cos()


def _serial_table(module, positions: int) -> torch.Tensor:
    """vLLM's ``_compute_cos_sin_cache`` in pieces too small for torch to use
    threads (below 32768 values). Not ``torch.set_num_threads(1)``: vLLM's CPU
    worker replaces that with a function that does nothing."""
    inv_freq = module._compute_inv_freq(module.base)
    rows = max(1, 8192 // inv_freq.numel())
    pieces = []
    for at in range(0, positions, rows):
        t = torch.arange(at, min(at + rows, positions), dtype=torch.float)
        freqs = t[:, None] * inv_freq
        pieces.append(torch.cat((freqs.cos(), freqs.sin()), dim=-1))
    return torch.cat(pieces)


def check(llm) -> tuple[dict[str, int], list[str]]:
    """Entries that differ from a one-thread table, by RoPE table (0: good), and the
    tables not checked: only tables of vLLM's base computation are checked
    (:func:`_serial_table` repeats it). Callers record both, so that a run whose
    tables were all unchecked doesn't read as a pass."""
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbeddingBase

    base = RotaryEmbeddingBase._compute_cos_sin_cache
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    found: dict[int, tuple] = {}
    for module in worker.get_model().modules():
        if isinstance(getattr(module, "cos_sin_cache", None), torch.Tensor):
            found[id(module)] = (module, module.cos_sin_cache)
    bad, unchecked = {}, []
    for i, (module, table) in enumerate(found.values()):
        name = f"{i}:{type(module).__name__}{list(table.shape)}"
        if getattr(type(module), "_compute_cos_sin_cache", None) is not base:
            unchecked.append(name)
            continue
        again = _serial_table(module, table.shape[0]).to(table.dtype)
        bad[name] = int((again != table).sum())
    verdict = (
        "good" if bad and not any(bad.values()) else "BAD" if bad else "NONE CHECKED"
    )
    more = f" not checked: {unchecked}" if unchecked else ""
    print(f"RoPE table against one thread: {verdict} {bad}{more}", flush=True)
    return bad, unchecked
