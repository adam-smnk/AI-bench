# vLLM CPU model runs

Runs whole models in vLLM (v0.34.0, CPU) with and without our kernels: `bench.py` times them,
`gen.py`, `compare.py` and `famcheck.py` compare logprobs, `layercheck.py` and `gemma4check.py`
compare bits, and `gsm8k.py` runs vLLM's GSM8K evaluation.

## Running

The kernels come from vLLM's general plugin `hmd` (`hmd_vllm/plugin.py`). vLLM finds general plugins
through installed distributions' entry points; `hmd_vllm-0.1.0.dist-info` provides that entry point once
this directory is on `PYTHONPATH`, so nothing is installed into the environment.

- An environment with vLLM 0.34.0 (CPU), `helion_mlir_backend` and AI-bench's `helion_mlir_cpu_utils`.
- `HMD_LLM_EXTRA`: JSON of further arguments for vLLM's `LLM()` in `bench.py`, `layercheck.py` and
  `gsm8k.py`, the same on both sides of a comparison; e.g. `{"language_model_only": true}` runs a
  multimodal model's text part alone (gemma-4-26B-A4B).
- `PYTHONPATH` with this directory; run the scripts from it.
- `HMD_VLLM_OPS`: the op families (`all`, or a comma list; see `hmd_vllm/plugin.py`); unset: unmodified vLLM.
- `VT`: vLLM's source tree, whose `tests/` the logprob comparisons use.

```
HMD_VLLM_OPS=all,layer python bench.py --out runs/ours --model unsloth/Meta-Llama-3.1-8B-Instruct
python bench.py --out runs/vllm --model unsloth/Meta-Llama-3.1-8B-Instruct
python bench_table.py runs --ours ours --vllm vllm
```

Tests: `python -m pytest test_*.py`.

`bench.py`'s prompts come from vLLM's own `random` dataset, the one its CPU serving benchmarks use
(`--prompts vllm-random`, the default, with `--prompt-seed`): exact lengths, distinct requests. For a
mixture-of-experts model the content sets the expert routing. `--prompts sentence` repeats one sentence,
as the runs before them did; `layercheck.py` takes the same option (default `sentence`).

For timings, both sides run the same way:

- the engine in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), so the model runs in the driver's
  process;
- that process pinned to one socket's cores and memory (`numactl -C ... -m ...`), its OpenMP threads one
  per core (`KMP_AFFINITY` proclist, `OMP_NUM_THREADS`, `VLLM_CPU_OMP_THREADS_BIND`);
- TCMalloc and one OpenMP runtime (LLVM's `libomp`) preloaded (`LD_PRELOAD`), for torch, vLLM's ops and
  our kernels alike.

The plugin also does some things on both sides of a comparison, with or without our kernels: it releases
TCMalloc's free memory after the model is loaded and warmed up (`hmd_vllm/tcmalloc.py`,
`HMD_VLLM_TCMALLOC_RELEASE=0` turns it off), and it installs the op counter and the per-family timers
(`HMD_VLLM_FAMTIME=1`), whose wrappers are the same for vLLM's ops and ours.

## What "unmodified vLLM" means here

vLLM's own code, plus one call that the harness makes before it creates the model: a threaded `sin()` and
`cos()` (`ropetable.warm_up`). Without it, torch's first threaded `cos()` in a process can return wrong
values, and vLLM builds its RoPE table with such a call. So our runs give vLLM a correct table, which a
vLLM process started without this harness may not have. `HMD_ROPE_WARMUP=0` turns the call off.

The cause inside torch is only inferred. So every run also checks its table (`ropetable.check`) and writes
the number of wrong entries to its JSON file, with the tables it could not check. A run with wrong entries,
or with no table checked, doesn't count when tokens, logprobs or bits are compared; its timings do.

## Decoder layers as one op (`HMD_VLLM_OPS=all,layer`)

The family `layer` runs each decoder layer of Llama and Qwen3 (`hmd_vllm/layer.py`) and of Gemma 4
(`hmd_vllm/gemma4.py`) as one op of ours. A layer or block it can't take keeps the per-op path (a Gemma 4
layer: vLLM's own forward), counted with its reason.

Gemma 4's layers with a mixture of experts next to the MLP (e.g. gemma-4-26B-A4B) run as one op each
(`hmd_vllm/gemma4_moe.py`). Their experts are the MoE family's (below)
where it packed them. Without the MoE family, the layer op packs copies of vLLM's weights taken at load
and frees vLLM's own packed ones then (`HMD_VLLM_KEEP_VLLM_EXPERTS=1` keeps them; only on this path). A
layer whose experts the MoE family refused (e.g. expert parallelism) has no copy and keeps vLLM's
forward.

The MoE family `moe` (in `all`) takes vLLM's softmax top-k router and every bf16 MoE of vLLM's x86
AMX CPU experts class: they run on our kernels, packed at load in place of vLLM's own packing, whose
weights are dropped then (reloading weights afterwards isn't supported). In a layer op of Qwen3's MoE
models (e.g. Qwen3-30B-A3B), the MLP block is the gate, the router's top-k and the experts.

With the stack, Gemma 4's layers (dense or MoE) and Qwen3's MoE layers run on the stack that every
layer kind can join (`hmd_vllm/stack.py`; the MoE wiring in `hmd_vllm/moe_calls.py`): with the sequence,
the router writes the routing into kept buffers and the experts' kernels read it from there. Llama's
and Qwen3's dense layers keep their bound calls unless `HMD_VLLM_LAYER_GENERIC=1`.

| variable | |
|---|---|
| `HMD_VLLM_LAYER_ATTN`, `HMD_VLLM_LAYER_MLP` | Llama, Qwen3: the blocks, `separate` (default), `prepared` or `fused` |
| `HMD_VLLM_LAYER_STACK=1` | all layers of the model as one op |
| `HMD_VLLM_LAYER_SEQUENCE=1` | with the stack (and, for Llama and Qwen3, the fused attention block and a fused MLP or MoE block): a step's kernel calls as one native sequence |
| `HMD_VLLM_LAYER_GENERIC=1` | opt-in, off by default: Llama's and Qwen3's dense layers on the stack that every layer kind can join (`hmd_vllm/stack.py`) instead of their bound calls |
| `HMD_VLLM_LAYER_KEPT_ROWS` | token counts up to which the tensors between the blocks are kept (Llama, Qwen3: default 256, 0 keeps none; Gemma 4: default the scheduler's limit); the shared stack's sequence takes at most the rows its layers' kernels have forms for |
| `HMD_VLLM_LAYER_KEPT_SETS` | the shared stack's sequence: sets of the kept tensors between calls that the layers take in turn (default 3) |

## Checks

- `layercheck.py --out DIR [--cases ...] [--max-num-seqs N]`: tokens, logprobs and KV caches of chosen
  cases; `--compare A B` compares two runs bit for bit (only on the same RoPE table).
- `gemma4check.py --out DIR --model M`: the same for Gemma 4, with cases for its sliding window and
  the K and V of every layer; `--compare A B`.
- `gsm8k.py --out DIR --eval-dir DIR --data DIR [--chat]`: vLLM's own GSM8K evaluation (its prompts, stop
  strings, answer extraction and score), greedy, in one process; `--chat` takes its chat mode (for instruct
  models such as gemma-4-26B-A4B-it); `--compare A B` counts the answers that differ.
- Op counts: with the op counter loaded (`hmd_vllm/opcount.py`, the plugin loads it), `bench.py` counts
  after its timed reps the calls on our kernels and every fallback to vLLM's or torch's own code, per
  family; torch ops outside ours that compute on the model's values count as fallbacks too
  (`HMD_OC_COLD=1` also counts the first, compiling run).
