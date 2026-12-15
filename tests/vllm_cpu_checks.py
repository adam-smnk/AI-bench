"""Checks the vLLM CPU kernel tests share (``tests/test_vllm_cpu_*.py``).

- ``kernel_test``: marks a test that compiles kernels; it runs only with
  ``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
- ``assert_close_max(out, ref, tol)``: the largest error, normalized by the
  reference's largest magnitude, is at most ``tol``.
- ``inference_orders(work, first_inference)``: ``work(mode)`` inside and
  outside ``torch.inference_mode``, starting with ``first_inference``, then
  the other mode, then the first again (parametrize ``first_inference``
  over both to test both orders).
- ``in_threads(work, args)``: ``work(*a)`` on a thread per ``a`` in
  ``args``, all at once; the first exception of any thread is raised.
- ``first_max_order(x)``: per row, the ids in the order of the kernels'
  ``first_max`` (NaN first, then larger values, ties by lower id), for x
  without +inf next to a NaN.
- ``assert_parallel(kernel, args, phases)``: the kernel's ``phases`` top-level
  grids all run in parallel.
- ``assert_native(prepared, work, calls)``: ``work()`` makes ``calls`` calls of
  the entries of ``prepared`` (a ``Prepared``), and all of them run natively.
- ``fresh_prepared(monkeypatch, module)``: the module's prepared-call
  registries and cached kernel factories replaced by empty ones for the
  test, e.g. to run its kernels in Helion's reference mode.
"""

from __future__ import annotations

import functools
import os
import threading

import pytest
import torch

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1 to run",
)


def assert_close_max(out: torch.Tensor, ref: torch.Tensor, tol: float) -> None:
    ref = ref.double()
    err = float((out.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
    assert err <= tol, f"max-normalized error {err:.3g} > {tol:.3g}"


def inference_orders(work, first_inference: bool) -> None:
    for mode in (first_inference, not first_inference, first_inference):
        with torch.inference_mode(mode):
            work(mode)


def in_threads(work, args) -> None:
    errors: list[BaseException] = []

    def run(*a):
        try:
            work(*a)
        except BaseException as e:  # noqa: BLE001 - raised in the main thread
            errors.append(e)

    threads = [threading.Thread(target=run, args=tuple(a)) for a in args]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def assert_parallel(kernel, args, phases: int) -> None:
    """The backend lowers a grid whose iterations may share what they store to a
    loop on one thread: the same values, only slower."""
    from helion_mlir_backend import generate_mlir

    assert str(generate_mlir(kernel, list(args))).count("scf.forall (") == phases


def _native_runs(prepared) -> dict[int, tuple]:
    runs = {}
    for entry in list(prepared.entries.values()):
        for bound in list(getattr(entry.kernel, "_bound_kernels", {}).values()):
            run = getattr(bound, "_run", None)
            if hasattr(run, "refusals"):
                runs[id(run)] = (run, run.native_calls, run.refusals)
    return runs


def assert_native(prepared, work, calls: int) -> None:
    """Pass the model's own tensors: a native call refuses arguments that don't fit
    its plan (e.g. a size the kernel never reads, kept from the priming run) and
    takes the general path, with the same values, only many times slower."""
    before = _native_runs(prepared)
    work()
    native = 0
    for key, (run, count, refusals) in _native_runs(prepared).items():
        _, count_before, refused_before = before.get(
            key, (run, 0, (0,) * len(refusals))
        )
        assert refusals == refused_before, (
            f"refused: (check, argument) {run.last_refusal}, counts per check "
            f"{refusals}, before {refused_before}"
        )
        native += count - count_before
    assert native == calls, f"{native} of {calls} calls ran natively"


def fresh_prepared(monkeypatch, module) -> None:
    from helion_mlir_cpu_utils.vllm_prepared import Prepared

    for name, value in list(vars(module).items()):
        if isinstance(value, Prepared):
            monkeypatch.setattr(module, name, type(value)(value.max_entries))
        elif (
            callable(value)
            and hasattr(value, "cache_clear")
            and hasattr(value, "__wrapped__")
        ):
            monkeypatch.setattr(module, name, functools.cache(value.__wrapped__))


def first_max_order(x: torch.Tensor) -> torch.Tensor:
    key = torch.where(x.isnan(), torch.inf, x.double())
    return key.sort(dim=-1, descending=True, stable=True).indices
