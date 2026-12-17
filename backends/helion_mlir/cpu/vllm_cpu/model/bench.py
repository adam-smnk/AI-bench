"""Development-grade timing of one model in vLLM (ours or unmodified, by
HMD_VLLM_OPS), prefill and decode separately, compiles excluded.

  bench.py --out DIR [--model M] [--mode time|share] [--reps 5]
           [--decode-cases 1:16,4:16,16:16] [--decode-tokens 64]
           [--prefill-lens 128,512,960] [--max-model-len 1024]
           [--max-num-batched-tokens T] [--prompts vllm-random|sentence]
           [--prompt-seed 0]

One LLM (greedy, ignore_eos, prefix caching off, chunked prefill off,
max_num_seqs = the largest decode batch). Prompts are not split, but the
scheduler adds waiting prompts to the running requests' decode tokens up to
the batch token limit, so prompts that don't fit one step together give mixed
steps. Cases:
  decode B:P (case decode_bB_pP): B distinct prompts of P tokens, run once with
             1 and once with N = --decode-tokens output tokens. Every engine step
             is timed (LLMEngine.step, wall) and classed from the scheduler's
             requests as vLLM's profiler names it: prefill (prompt chunks only),
             decode (decode tokens only) or mixed (both). Per case:
             decode_ms_per_step: mean decode-only step with all B requests
             (full batch) of the N-token run; decode_all_ms_per_step: all
             decode-only steps, including the tail where requests whose prompt
             ran in an earlier step have finished (mixed cases);
             mixed_ms_per_step / prefill_ms_per_step and step counts: the same
             for the other kinds of the N-token run;
             old_ms_per_step = (t(N tokens) - t(1 token)) / (N - 1): equals the
             decode-only step time plus the share of mixed steps when prompts
             don't fit one step together.
  prefill L: one prompt of L tokens, 1 output token; TTFT = its wall time.
Prompts (--prompts): vllm-random (default) takes them from vLLM's own random
dataset, as its CPU serving benchmarks do, with --prompt-seed: exact lengths,
distinct requests. For an MoE model the content sets the expert routing.
sentence repeats one sentence (the earlier prompts). bench.json records
the mode and seed.
--decode-batches B,.. is the old spelling of --decode-cases B:16,..
Every case runs once as warm-up (all compiles happen there; the stats hooks record
compile times with timestamps, so DIR/stats shows whether any fell in a timed
window), then --reps timed reps; medians and all values go to DIR/bench.json.
After the timed reps every case runs once more under the profiler to count, per
step kind and family, the calls on our kernels and those that fell back to
vLLM's or torch's implementation (bench.json op_counts, hmd_vllm/opcount.py;
HMD_VLLM_OPCOUNT=0: off).
--mode share: after warm-up, one torch-profiled rep per case (traces in
DIR/trace-<case>/, read with share.py); set HMD_VLLM_PROFILE=1 (ours) and
TORCHINDUCTOR_CPP_ENABLE_KERNEL_PROFILE=1 (both) for named ranges. Not for timing."""

import argparse
import json
import os
from pathlib import Path
import resource
import statistics
import sys
import time

import ropetable

MODEL = "unsloth/Llama-3.2-1B-Instruct"


def prompt_ids(tok, n: int, seed: int) -> list[int]:
    """n token ids of plain text, distinct per seed (no BOS games: ids only)."""
    words = (
        "the quick brown fox jumps over a lazy dog while seven bright stars "
        "shine above quiet hills and rivers run to the distant sea"
    ).split()
    text = " ".join(words[(seed * 7 + i) % len(words)] for i in range(4 * n))
    ids = tok.encode(text, add_special_tokens=False)
    return ids[:n]


PROMPTS = ("vllm-random", "sentence")


def vllm_random_prompts(tok, n: int, num: int, seed: int) -> list[list[int]]:
    """``num`` distinct prompts of ``n`` token ids each from vLLM's ``random``
    dataset, the one its CPU serving benchmarks use: consecutive vocabulary ids
    from a random offset per request, special tokens excluded, decoded and
    re-encoded to the exact length. Exact lengths, no prefix; the text is
    encoded as vLLM's server encodes a completion prompt (with the tokenizer's
    special tokens, which the dataset leaves room for)."""
    from vllm.benchmarks.datasets import RandomDataset

    reqs = RandomDataset(random_seed=seed).sample(
        tokenizer=tok,
        num_requests=num,
        prefix_len=0,
        range_ratio=0.0,
        input_len=n,
        output_len=1,
    )
    ids = [tok.encode(r.prompt) for r in reqs]
    bad = [len(x) for x in ids if len(x) != n]
    assert not bad, f"vllm-random: prompts of {bad} tokens, not {n}"
    return ids


def case_prompts(tok, mode: str, n: int, num: int, seed: int) -> list[list[int]]:
    """``num`` distinct prompts of ``n`` tokens: vLLM's random dataset with
    ``seed`` (``vllm-random``), or the sentence of ``prompt_ids`` with seeds
    ``seed``, ``seed + 1``, .. (``sentence``)."""
    if mode == "vllm-random":
        return vllm_random_prompts(tok, n, num, seed)
    ps = [prompt_ids(tok, n, seed + s) for s in range(num)]
    assert all(len(x) == n for x in ps), f"prompt text too short for {n} tokens"
    return ps


def rss_gb() -> float:
    with open("/proc/self/status") as f:
        return next(int(x.split()[1]) for x in f if x.startswith("VmRSS:")) / 1e6


def tlb_ipis() -> int:
    """TLB-shootdown interrupts so far on the node's CPUs (by any process)."""
    for line in open("/proc/interrupts"):
        head, _, rest = line.partition(":")
        if head.strip() == "TLB":
            return sum(int(x) for x in rest.split() if x.isdigit())
    return 0


def bound_threads() -> dict:
    """How many of this process's threads may run on one core only, and on how
    many cores those are: OMP_NUM_THREADS of both, if libomp bound its team."""
    cores = []
    for tid in os.listdir("/proc/self/task"):
        try:
            cpus = os.sched_getaffinity(int(tid))
        except OSError:  # gone
            continue
        if len(cpus) == 1:
            cores += cpus
    return {"threads": len(cores), "cores": len(set(cores))}


class Turns:
    """--turns DIR:I:N: N bench processes of one node take turns. Their loads and
    warm-ups (minutes of single-threaded compiles) overlap, the main thread of
    process I on core HMD_TURNS_CORE + I meanwhile; the timed reps then run one
    process at a time, the others asleep."""

    def __init__(self, spec: str) -> None:
        import threading

        d, i, n = spec.rsplit(":", 2)
        self.dir, self.i, self.n = Path(d), int(i), int(n)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tid = threading.main_thread().native_id
        self.home = {min(os.sched_getaffinity(0))}
        self.away = {int(os.environ.get("HMD_TURNS_CORE", "64")) + self.i}
        self.warm = threading.Event()
        omp_threads = int(os.environ["OMP_NUM_THREADS"])

        def keep_away() -> None:
            # Not before libomp has its threads: it takes the cores it may bind them
            # to from the main thread's mask then (and pins that thread).
            while len(os.listdir("/proc/self/task")) < omp_threads:
                if self.warm.wait(0.1):
                    return
            while not self.warm.wait(0.5):
                os.sched_setaffinity(self.tid, self.away)

        self.keeper = threading.Thread(target=keep_away, daemon=True)
        self.keeper.start()

    def _wait(self, ready, what: str) -> None:
        end = time.time() + 900
        while not ready():
            if time.time() > end:
                raise TimeoutError(f"turns: {what}")
            time.sleep(0.05)

    def start(self) -> None:
        """After the warm-up: back on the home core, and everyone ready."""
        self.warm.set()
        self.keeper.join()
        os.sched_setaffinity(self.tid, self.home)
        (self.dir / f"ready-{self.i}").touch()
        every = [self.dir / f"ready-{j}" for j in range(self.n)]
        self._wait(lambda: all(f.exists() for f in every), "ready")

    def take(self, k: int) -> None:
        """Waits for this process's ``k``-th turn; the last one's threads stop
        spinning (libomp's block time is 200 ms)."""
        last = k * self.n + self.i - 1
        if last >= 0:
            self._wait((self.dir / f"done-{last}").exists, f"turn {k}")
        time.sleep(0.5)

    def give(self, k: int) -> None:
        (self.dir / f"done-{k * self.n + self.i}").touch()


def main():
    from vllm import LLM
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--mode", choices=("time", "share"), default="time")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--decode-batches", default="1,4,16")
    ap.add_argument(
        "--decode-cases",
        default="",
        help="B:P,.. (batch:prompt tokens); replaces --decode-batches",
    )
    ap.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=0,
        help="scheduler's token limit per step (0: max(longest prefill, 16 x largest batch, max model len))",
    )
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--prefill-lens", default="128,512,960")
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument(
        "--share-reps",
        type=int,
        default=1,
        help="profiled reps per prefill case (share mode)",
    )
    ap.add_argument("--turns", default="", help="DIR:I:N, see Turns")
    ap.add_argument(
        "--prompts",
        choices=PROMPTS,
        default="vllm-random",
        help="vllm-random: vLLM's random dataset (its CPU serving benchmarks'); "
        "sentence: one repeated sentence (the earlier prompts)",
    )
    ap.add_argument(
        "--prompt-seed",
        type=int,
        default=0,
        help="vllm-random's seed (vLLM's default 0); every case starts from it",
    )
    a = ap.parse_args()
    turns = Turns(a.turns) if a.turns else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["HMD_VLLM_STATS"] = str(out / "stats")
    ops = os.environ.get("HMD_VLLM_OPS", "")
    if a.decode_cases:
        dcases = [
            tuple(int(y) for y in x.split(":")) for x in a.decode_cases.split(",") if x
        ]
    else:
        dcases = [(int(x), 16) for x in a.decode_batches.split(",") if x]
    batches = [b for b, _ in dcases]
    lens = [int(x) for x in a.prefill_lens.split(",") if x]

    fams = {f for f in ops.split(",") if f}
    kernel_config = {"enable_jit_warmup": False}
    if fams & {"all", "norm"}:
        kernel_config["ir_op_priority"] = {
            "rms_norm": ["hmd"],
            "fused_add_rms_norm": ["hmd"],
        }
    extra = {}
    if a.mode == "share":
        extra["profiler_config"] = {
            "profiler": "torch",
            "torch_profiler_dir": str(out / "traces"),
            "torch_profiler_with_stack": os.environ.get("HMD_PROFILE_STACK") == "1",
            "torch_profiler_use_gzip": True,
        }
    t0 = time.time()
    ropetable.warm_up()
    llm = LLM(
        model=a.model,
        tokenizer=a.model,
        seed=0,
        max_model_len=a.max_model_len,
        dtype="auto",
        disable_log_stats=True,
        tensor_parallel_size=1,
        block_size=128,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        max_num_seqs=max(batches),
        max_num_batched_tokens=a.max_num_batched_tokens
        or max(max(lens, default=0), 16 * max(batches), a.max_model_len),
        compilation_config={"cudagraph_capture_sizes": [1, 2]},
        kernel_config=kernel_config,
        **extra,
        # HMD_LLM_EXTRA: JSON of further LLM() arguments, e.g.
        # {"language_model_only": true} for a multimodal model's text part
        **json.loads(os.environ.get("HMD_LLM_EXTRA", "{}")),
    )
    rope_tables, rope_unchecked = ropetable.check(llm)
    load = time.time() - t0
    tok = llm.get_tokenizer()

    # Per-step timing. LLM._run_engine is replaced by the same loop (an instance
    # attribute, so the model runs at the same Python call depth: an extra frame
    # can move attention's call across a CPython stack-chunk boundary, whose
    # mapping and unmapping then cost every call). Steps are classed from the scheduler's requests
    # before and after each step (no wrapper in the step): a request whose
    # computed tokens grew is scheduled; it is a context request while its
    # computed tokens were below its prompt (vLLM's compute_iteration_details).
    engine = llm.llm_engine
    sched = engine.engine_core.engine_core.scheduler
    steps = []  # (kind, context tokens, decode tokens, seconds) of the current run
    # HMD_VLLM_FAMTIME=1: the plugin's symmetric per-family timers (hmd_vllm/famtimer.py);
    # their totals are read before and after every step (outside the step's timing).
    ft = sys.modules.get("hmd_vllm.famtimer")
    ft = ft if ft is not None and ft.ENABLED else None
    ft_ns, ft_calls = (ft.NS, ft.CALLS) if ft else (None, None)
    faults = []  # per step: the process's minor page faults
    bykernel = []  # per step: {kernel: (ns, calls)} of the native calls
    famsteps = []  # per step: (ns per family, calls per family, sub-log range)
    opcount = sys.modules.get("hmd_vllm.opcount")
    opcount = opcount if opcount is not None and opcount.enabled() else None
    counting = [False]  # the rep that counts ours and fallback calls (opcount.py)

    def run_engine(output_type, *, use_tqdm=True):
        outputs = []
        reqs = sched.requests
        while engine.has_unfinished_requests():
            before = {
                r: (q.num_computed_tokens, q.num_prompt_tokens) for r, q in reqs.items()
            }
            f0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
            if ft_ns is not None:
                b0 = {k: tuple(v) for k, v in ft.BY_KERNEL.items()}
                n0, k0 = ft_ns[:], ft_calls[:]
                s0 = len(ft.SUBLOG) // 3
            if counting[0]:
                with opcount.step(len(steps)):
                    step_outputs = engine.step()
                dt = 0.0
            else:
                t = time.perf_counter()
                step_outputs = engine.step()
                dt = time.perf_counter() - t
            if ft_ns is not None:
                famsteps.append(
                    (
                        [x - y for x, y in zip(ft_ns, n0)],
                        [x - y for x, y in zip(ft_calls, k0)],
                        (s0, len(ft.SUBLOG) // 3),
                    )
                )
                bykernel.append(
                    {
                        k: (v[0] - b0.get(k, (0, 0))[0], v[1] - b0.get(k, (0, 0))[1])
                        for k, v in ft.BY_KERNEL.items()
                    }
                )
            faults.append(resource.getrusage(resource.RUSAGE_SELF).ru_minflt - f0)
            ctx = gen = 0
            for r, (c0, p) in before.items():
                q = reqs.get(r)
                # a request that finished in this step is gone: its last chunk
                # (1-token runs) or its last decode token
                k = (
                    q.num_computed_tokens - c0
                    if q is not None
                    else (p - c0 if c0 < p else 1)
                )
                if c0 < p:
                    ctx += k
                else:
                    gen += k
            kind = (
                "empty"
                if not ctx and not gen
                else ("decode" if not ctx else ("prefill" if not gen else "mixed"))
            )
            steps.append((kind, ctx, gen, dt))
            for output in step_outputs:
                assert isinstance(output, output_type)
                if output.finished:
                    outputs.append(output)
        return sorted(outputs, key=lambda x: int(x.request_id))

    llm._run_engine = run_engine

    def run(prompts, n):
        sp = SamplingParams(
            temperature=0.0, max_tokens=n, min_tokens=n, ignore_eos=True
        )
        steps.clear()
        famsteps.clear()
        faults.clear()
        bykernel.clear()
        t = time.time()
        res = llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False
        )
        dt = time.time() - t
        assert all(len(r.outputs[0].token_ids) == n for r in res)
        return dt, (t, t + dt)

    def step_summary(st, nreq):
        out = {}
        for kind in ("prefill", "mixed", "decode", "decode_full"):
            if kind == "decode_full":
                ts = [x[3] for x in st if x[0] == "decode" and x[2] == nreq]
            else:
                ts = [x[3] for x in st if x[0] == kind]
            out[kind] = {
                "steps": len(ts),
                "mean_ms": round(1e3 * statistics.mean(ts), 3) if ts else None,
                "median_ms": round(1e3 * statistics.median(ts), 3) if ts else None,
                "tokens": sum(x[1] + x[2] for x in st if x[0] == kind.split("_")[0]),
            }
        return out

    cases = []
    for b, p in dcases:
        seed = a.prompt_seed if a.prompts == "vllm-random" else 0
        ps = case_prompts(tok, a.prompts, p, b, seed)
        cases.append((f"decode_b{b}_p{p}_n1", ps, 1))
        cases.append((f"decode_b{b}_p{p}_n{a.decode_tokens}", ps, a.decode_tokens))
    for L in lens:
        seed = a.prompt_seed if a.prompts == "vllm-random" else 100 + L
        cases.append((f"prefill_l{L}", case_prompts(tok, a.prompts, L, 1, seed), 1))

    info = {
        "rope_table_bad_entries": rope_tables,
        "rope_tables_not_checked": rope_unchecked,
        "model": a.model,
        "ops": ops,
        "mode": a.mode,
        "prompts": {
            "mode": a.prompts,
            "seed": a.prompt_seed if a.prompts == "vllm-random" else None,
        },
        "load_seconds": round(load, 2),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "bind": os.environ.get("VLLM_CPU_OMP_THREADS_BIND"),
        "cases": {},
        "windows": {},
        "steps": {},
        "scheduler": {
            "max_num_batched_tokens": engine.vllm_config.scheduler_config.max_num_batched_tokens,
            "chunked_prefill": engine.vllm_config.scheduler_config.enable_chunked_prefill,
            "max_num_seqs": engine.vllm_config.scheduler_config.max_num_seqs,
            "max_model_len": engine.vllm_config.model_config.max_model_len,
        },
        "kv_cache": {
            "VLLM_CPU_KVCACHE_SPACE_GiB": os.environ.get("VLLM_CPU_KVCACHE_SPACE"),
            "num_blocks": engine.vllm_config.cache_config.num_gpu_blocks,
            "block_size": engine.vllm_config.cache_config.block_size,
        },
    }
    tw = time.time()
    # HMD_OC_COLD=1: the warm-up's first run of each counted case under the op
    # counter, compiles included (a cold count next to the usual warm one).
    cold = os.environ.get("HMD_OC_COLD") == "1" and opcount is not None
    if cold:
        counting[0] = True
        info["op_counts_cold"] = {
            name: opcount.count(lambda ps=ps, n=n: run(ps, n), steps)
            for name, ps, n in cases
            if not name.endswith("_n1")
        }
        counting[0] = False
        print("COLD PASS")
        print(opcount.table(info["op_counts_cold"]))
        print("cold " + opcount.verdict({"op_counts": info["op_counts_cold"]}))
    for name, ps, n in cases:  # warm-up: every shape once, compiles happen here
        if not (cold and name in info["op_counts_cold"]):
            run(ps, n)
    info["warmup_seconds"] = round(time.time() - tw, 2)
    # HMD_BENCH_WARM_S=S: after the compile warm-up, every case runs again,
    # untimed, until S seconds of it have passed (at least once).
    warm_s = float(os.environ.get("HMD_BENCH_WARM_S", "0"))
    if warm_s > 0:
        info["warm_s"] = warm_s
        info["warm_runs"] = {}
        for name, ps, n in cases:
            tc, k = time.time(), 0
            while k == 0 or time.time() - tc < warm_s:
                run(ps, n)
                k += 1
            info["warm_runs"][name] = k
    (out / "warmup_done").write_text(
        f"{time.time()}\n"
    )  # for tools that attach after warm-up
    if ft is not None:
        info["famtimer"] = {"families": list(ft.FAMILIES), "wrapped": ft.install_ops()}
        if ft.NATIVE:
            ft.install_parts(engine)
    info["warmup_window"] = (tw, time.time())
    calllog = ft is not None and ft.CALLLOG
    if turns:
        turns.start()
    info["bound"] = bound_threads()
    print("bound", info["bound"], flush=True)
    if calllog:
        (out / "calllog").mkdir(exist_ok=True)
    if a.mode == "time":
        for r in range(a.reps):  # interleaved so drift hits all cases alike
            if turns:
                turns.take(r)
                run(*cases[0][1:])  # (untimed: the caches and threads are cold)
            for name, ps, n in cases:
                if calllog:
                    ft.LOG.clear()
                ipis = tlb_ipis()
                dt, win = run(ps, n)
                info["cases"].setdefault(name, []).append(round(dt, 5))
                info["windows"].setdefault(name, []).append(win)
                info["steps"].setdefault(name, []).append(
                    {
                        "summary": step_summary(steps, len(ps)),
                        "steps": [(k, c, g, round(1e3 * t, 3)) for k, c, g, t in steps],
                    }
                )
                info["steps"][name][-1]["minflt"] = list(faults)
                info["rss_gb"] = round(rss_gb(), 2)
                if famsteps:
                    info["steps"][name][-1]["fam_us"] = [
                        [round(x / 1e3, 1) for x in ns_] for ns_, _, _ in famsteps
                    ]
                    info["steps"][name][-1]["by_kernel"] = list(bykernel)
                    info["steps"][name][-1]["tlb_ipis"] = tlb_ipis() - ipis
                    info["steps"][name][-1]["fam_calls"] = [c for _, c, _ in famsteps]
                    if ft.SUBLOG_ON:
                        info["steps"][name][-1]["sub_range"] = [r for *_, r in famsteps]
                if calllog:
                    (out / "calllog" / f"{name}-r{r}.json").write_text(
                        json.dumps(
                            {
                                "families": list(ft.FAMILIES),
                                "window": win,
                                "log": ft.LOG,
                            }
                        )
                    )
            if turns:
                turns.give(r)
        med = {k: statistics.median(v) for k, v in info["cases"].items()}

        def med_of(name, kind, key):
            v = [r["summary"][kind][key] for r in info["steps"][name]]
            return statistics.median(v) if None not in v else None

        summary = {}
        for b, p in dcases:
            d, nn = f"decode_b{b}_p{p}", f"decode_b{b}_p{p}_n{a.decode_tokens}"
            t1, tn = med[f"{d}_n1"], med[nn]
            summary[f"{d}_old_ms_per_step"] = round(
                1e3 * (tn - t1) / (a.decode_tokens - 1), 3
            )
            summary[f"{d}_decode_ms_per_step"] = med_of(nn, "decode_full", "mean_ms")
            summary[f"{d}_decode_all_ms_per_step"] = med_of(nn, "decode", "mean_ms")
            summary[f"{d}_decode_tok_per_s"] = (
                round(1e3 * b / summary[f"{d}_decode_ms_per_step"], 2)
                if summary[f"{d}_decode_ms_per_step"]
                else None
            )
            for kind in ("decode_full", "decode", "mixed", "prefill"):
                summary[f"{d}_{kind}_steps"] = info["steps"][nn][0]["summary"][kind][
                    "steps"
                ]
            summary[f"{d}_mixed_ms_per_step"] = med_of(nn, "mixed", "mean_ms")
            summary[f"{d}_prefill_ms_per_step"] = med_of(nn, "prefill", "mean_ms")
        for L in lens:
            summary[f"prefill_l{L}_ttft_ms"] = round(1e3 * med[f"prefill_l{L}"], 2)
        info["summary"] = summary
        print(json.dumps(summary, indent=1))
        if ft is not None and ft.SUBLOG_ON:  # (code, start ns, ns) per sub-call
            (out / "sublog.bin").write_bytes(ft.SUBLOG.tobytes())
            (out / "sublog.json").write_text(
                json.dumps({"codes": ft.SUBCODES, "count": len(ft.SUBLOG) // 3})
            )
        (out / "bench.json").write_text(json.dumps(info, indent=1))
        if turns:
            turns.take(a.reps)
        if opcount is not None:  # after all timing: one more rep per case, counted
            counting[0] = True
            info["op_counts"] = {
                name: opcount.count(lambda ps=ps, n=n: run(ps, n), steps)
                for name, ps, n in cases
                if not name.endswith("_n1")
            }
            counting[0] = False
            print(opcount.table(info["op_counts"]))
            print(opcount.verdict(info))
        if turns:
            turns.give(a.reps)
    else:
        for name, ps, n in cases:
            llm.start_profile(profile_prefix=name)
            for _ in range(a.share_reps if name.startswith("prefill") else 1):
                dt, win = run(ps, n)
                info["cases"].setdefault(name, []).append(round(dt, 5))
                info["windows"].setdefault(name, []).append(win)
            llm.stop_profile()
    (out / "bench.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
