"""The routed experts of a MoE layer on the shared layer stack (:mod:`.stack`):
the gate, the router's top-k and the experts' calls, one wiring for every MoE
layer kind (Qwen3's MoE MLP slot, Gemma 4's MoE layers). The router writes the
routing into kept buffers and the experts' calls read it from there, so no
host decision lies between them."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .stack import Call


class MoECalls(NamedTuple):
    """A MoE block's kernels: the gate (``PrepackedLinear``), the router's top-k
    (a router with ``form(rows)`` and ``top_k``) and the experts
    (``PrepackedMoE``)."""

    gate: object
    router: object
    experts: object

    def calls(self, rows: int, x: str, pairs: str, out: str, width: int):
        """The :class:`~.stack.Call` of the gate (input ``x``), the top-k and the
        experts (input: the ``[rows, width / 2, 2]`` view of the kept buffer
        ``pairs``, written into ``out``) for ``rows`` rows; None before a first
        call compiled one; a ``Never`` where the gate never has a form."""
        from helion_mlir_cpu_utils.vllm_prepared import Never

        gate = self.gate.form(rows)
        if isinstance(gate, Never):
            return Never(f"MoE gate: {gate.why}")
        router = self.router.form(rows)
        experts = self.experts.forms(rows, self.router.top_k)
        if gate is None or router is None or experts is None:
            return None
        routed = {
            "ids": ("view", "buf:tid", (-1,)),
            "x pairs": ("view", pairs, (rows, width // 2, 2)),
            "topk_ids": "buf:tid",
            "topk_weights": "buf:tw",
            "out": out,
        }
        names = {"logits": "logits", "topk_weights": "buf:tw", "topk_ids": "buf:tid"}
        return [
            Call(gate, {"x": x}, "logits", "MoE gate"),
            Call(router, names, None, "MoE top-k"),
            *(Call(f, routed, None, "MoE experts") for f in experts),
        ]

    def buffers(self) -> dict:
        """The router's outputs, kept: the experts' calls read them."""
        k = self.router.top_k
        return {"tw": (k, torch.float32), "tid": (k, torch.int32)}

    def stamps(self) -> tuple:
        from helion_mlir_cpu_utils.vllm_moe import generation

        return (generation,)

    def locks(self) -> tuple:
        """The experts' lock (their storage is every handle's), held around
        the whole sequence."""
        return (self.experts.lock,)

    def rows_limit(self) -> int | None:
        return self.gate.form_rows()
