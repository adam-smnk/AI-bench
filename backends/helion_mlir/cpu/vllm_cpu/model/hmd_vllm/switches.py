"""The switches of every layer kind's stack (:mod:`.stack`), read once here."""

from __future__ import annotations

import os

# All layers of a model as one op.
STACK = os.environ.get("HMD_VLLM_LAYER_STACK", "0") == "1"
# With the stack: a step's calls of every layer as one native sequence.
SEQUENCE = os.environ.get("HMD_VLLM_LAYER_SEQUENCE", "0") == "1"
# Llama's and Qwen3's dense layers on the shared stack instead of their bound calls.
GENERIC = os.environ.get("HMD_VLLM_LAYER_GENERIC", "0") == "1"
# Token counts up to which a step runs as one sequence (None, unset: the kind's default).
_ROWS = os.environ.get("HMD_VLLM_LAYER_KEPT_ROWS")
KEPT_ROWS = None if _ROWS is None else int(_ROWS)
# Sets of the kept buffers between calls that the layers take in turn.
SETS = int(os.environ.get("HMD_VLLM_LAYER_KEPT_SETS", "3"))
