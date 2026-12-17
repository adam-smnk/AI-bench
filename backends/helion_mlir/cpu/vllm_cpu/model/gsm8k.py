"""vLLM's own GSM8K evaluation (v0.34.0 ``tests/evals/gsm8k/gsm8k_eval.py``: its
5-shot prompts, stop strings, answer extraction and score) on this plugin or on
unmodified vLLM (``HMD_VLLM_OPS=``), in process, greedy.

  gsm8k.py --out DIR --eval-dir DIR_OF_gsm8k_eval.py [--questions 1319]
           [--max-num-seqs 16] [--max-tokens 256] [--data DIR] [--chat]
  gsm8k.py --compare DIR_A DIR_B

The script's ``evaluate_gsm8k_offline`` runs as it is; only the requests' outputs
are kept on the way. ``--data`` holds its ``train.jsonl`` and ``test.jsonl``.

The model's RoPE table is checked (``ropetable.py``): with a wrong one the run stops
before the evaluation and has to be repeated (``rope_wrong`` in DIR/result.json); with
none checked it stops too (``rope_not_checked``)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import ropetable


def rope_refusal(tables: dict[str, int], unchecked: list[str]) -> str | None:
    """Why the evaluation doesn't run after the RoPE check (``ropetable.check``'s
    results), or None: a wrong table, or none checked at all."""
    if not tables:
        return (
            f"no RoPE table checked (not checked: {unchecked}): nothing shows it right"
        )
    if sum(tables.values()):
        return "the RoPE table is wrong: repeat the run"
    return None


def keep_outputs(llm) -> list[dict]:
    """The outputs of ``llm``'s requests from now on, as the evaluation makes
    them through ``generate`` (completions) or ``chat`` (``--chat``): each
    request once, also where one calls the other."""
    kept, depth = [], [0]

    def keeping(run):
        def call(*args, **kwargs):
            depth[0] += 1
            try:
                done = run(*args, **kwargs)
            finally:
                depth[0] -= 1
            if depth[0] == 0:
                kept.extend(
                    {
                        "prompt_tokens": len(r.prompt_token_ids),
                        "ids": list(r.outputs[0].token_ids),
                        "text": r.outputs[0].text,
                        "finish": r.outputs[0].finish_reason,
                    }
                    for r in done
                )
            return done

        return call

    llm.generate, llm.chat = keeping(llm.generate), keeping(llm.chat)
    return kept


def compare(a: str, b: str) -> None:
    for d in (a, b):
        n = len(json.loads((Path(d) / "result.json").read_text())["labels"])
        outputs = Path(d) / "outputs.json"
        if not outputs.exists():
            sys.exit(f"{d}: no outputs.json (a run that stopped early): can't compare")
        kept = len(json.loads(outputs.read_text()))
        if kept != n:
            sys.exit(f"{d}: {kept} outputs kept for {n} questions: can't compare")
    sys.path.insert(0, json.loads((Path(a) / "result.json").read_text())["eval_dir"])
    from gsm8k_eval import INVALID
    from gsm8k_eval import get_answer_value

    runs = [json.loads((Path(d) / "result.json").read_text()) for d in (a, b)]
    outs = [json.loads((Path(d) / "outputs.json").read_text()) for d in (a, b)]
    for d, r in zip((a, b), runs):
        s = r["scores"]
        print(
            f"{d}: accuracy {s['accuracy']:.4f} ({round(s['accuracy'] * s['num_questions'])}"
            f" of {s['num_questions']}), invalid {s['invalid_rate']:.4f}, RoPE entries"
            f" wrong {r['rope_wrong']}, {r.get('verdict', '')}"
        )
    x, y = outs
    assert [o["prompt_tokens"] for o in x] == [o["prompt_tokens"] for o in y]
    labels = runs[0]["labels"]
    assert labels == runs[1]["labels"]
    pa, pb = ([get_answer_value(o["text"]) for o in out] for out in outs)
    right = [(p == t, q == t) for p, q, t in zip(pa, pb, labels)]
    print(
        f"identical outputs (token ids): {sum(o['ids'] == p['ids'] for o, p in zip(x, y))}"
    )
    print(f"different answers: {sum(p != q for p, q in zip(pa, pb))}")
    print(f"right only in the first: {right.count((True, False))}, only in the second:")
    print(
        f"  {right.count((False, True))}; no number found: {pa.count(INVALID)}, {pb.count(INVALID)}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out")
    ap.add_argument("--model")
    ap.add_argument("--eval-dir")
    ap.add_argument("--data")
    ap.add_argument("--questions", type=int, default=1319)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--compare", nargs=2)
    # vLLM's chat mode of the evaluation (its setting for instruct models whose
    # chat template the plain few-shot prompt doesn't follow)
    ap.add_argument("--chat", action="store_true")
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
        return

    if a.data:  # the script takes its files from the temporary directory, if there
        tempfile.tempdir = a.data
    sys.path.insert(0, a.eval_dir)
    import gsm8k_eval
    from vllm import LLM

    prompts, labels = gsm8k_eval._build_gsm8k_prompts(a.questions)
    tempfile.tempdir = None
    gsm8k_eval._build_gsm8k_prompts = lambda *_: (prompts, labels)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ropetable.warm_up()
    ours = {"all", "norm"} & set(os.environ.get("HMD_VLLM_OPS", "").split(","))
    t0 = time.time()
    llm = LLM(
        model=a.model,
        seed=42,
        max_model_len=4096,
        max_num_seqs=a.max_num_seqs,
        max_num_batched_tokens=4096,
        block_size=128,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        compilation_config={"cudagraph_capture_sizes": [1, 2]},
        kernel_config={
            "enable_jit_warmup": False,
            "ir_op_priority": {"rms_norm": ["hmd"], "fused_add_rms_norm": ["hmd"]}
            if ours
            else {},
        },
        # HMD_LLM_EXTRA: JSON of further LLM() arguments, e.g.
        # {"language_model_only": true} for a multimodal model's text part
        **json.loads(os.environ.get("HMD_LLM_EXTRA", "{}")),
    )
    core = llm.llm_engine.engine_core.engine_core
    tables, unchecked = ropetable.check(llm)
    result = {
        "ops": os.environ.get("HMD_VLLM_OPS", ""),
        "eval_dir": a.eval_dir,
        "max_num_seqs": a.max_num_seqs,
        "chat": a.chat,
        "load_seconds": round(time.time() - t0, 1),
        "rope_wrong": sum(tables.values()) if tables else None,
        "rope_not_checked": unchecked,
        "labels": labels,
    }
    print(
        "RoPE entries that differ from one thread's:", result["rope_wrong"], flush=True
    )
    why = rope_refusal(tables, unchecked)
    if why is not None:
        (out / "result.json").write_text(json.dumps(result))
        sys.exit(why)

    generate = llm.generate  # (the op count below keeps nothing)
    kept = keep_outputs(llm)
    scores = gsm8k_eval.evaluate_gsm8k_offline(
        llm,
        num_questions=a.questions,
        max_tokens=a.max_tokens,
        **({"use_chat_completions": True} if a.chat else {}),
    )
    result["scores"] = {k: float(v) for k, v in scores.items()}
    (out / "outputs.json").write_text(json.dumps(kept))
    (out / "result.json").write_text(json.dumps(result, indent=1))

    # What ran on our kernels: blocks not taken and native calls refused in the whole
    # run, then 16 of the prompts under the op counter (as completion prompts,
    # in --chat mode too: no chat template).
    if layer := sys.modules.get("hmd_vllm.layer"):
        result["not_taken"] = dict(layer.NOT_TAKEN)
        (out / "result.json").write_text(json.dumps(result, indent=1))
        print("blocks not taken, native calls refused in the run:", result["not_taken"])
    opcount = sys.modules.get("hmd_vllm.opcount")
    if ours and opcount is not None and opcount.enabled():
        from vllm import SamplingParams

        steps, schedule, engine_step = [], core.scheduler.schedule, llm.llm_engine.step

        def scheduled(*args, **kwargs):
            s = schedule(*args, **kwargs)
            if n := sorted(s.num_scheduled_tokens.values()):
                kind = "prefill" if n[0] > 1 else "decode" if n[-1] == 1 else "mixed"
                steps[-1] = (kind,)
            return s

        def counted():
            steps.append(("empty",))
            with opcount.step(len(steps) - 1):
                return engine_step()

        core.scheduler.schedule, llm.llm_engine.step = scheduled, counted
        params = SamplingParams(temperature=0.0, max_tokens=8)
        try:
            counts = opcount.count(lambda: generate(prompts[:16], params), steps)
            result["op_counts"] = {"gsm8k": counts}
            result["verdict"] = opcount.verdict(result)
        except Exception as e:  # (after the evaluation: its result stands)
            result["verdict"] = f"op count failed: {type(e).__name__}"
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print({k: v for k, v in result.items() if k not in ("labels", "op_counts")})


if __name__ == "__main__":
    main()
