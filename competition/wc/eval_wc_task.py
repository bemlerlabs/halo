#!/usr/bin/env python
"""Key-less eval of OUR OWN WC task (competition/wc/task_gen.py splits).

Evaluates base vs WC adapter on the wc-heldout split (200 synthetic problems,
never trained on; no GSM8K anywhere). Metrics per model and seed:
  ops_acc      = exact match of the parsed "Operations:" line vs ground-truth ops
  answer_acc   = last \\boxed{} == ground-truth answer
Greedy decoding (temperature 0.0) -> deterministic rerun for judges.

--tuned may be a peft adapter checkpoint dir (adapter_config.json present): it is
merged into a full model at --merged first. Key-less: no API keys anywhere.

Usage (inside Modal vllm image, or locally with a GPU):
  python eval_wc_task.py --heldout /mnt/halo/wc/data/wc_heldout.json \
      --base Qwen/Qwen3-4B-Instruct-2507 --tuned /mnt/halo/wc/checkpoints/wc-adapter \
      --merged /mnt/halo/wc/checkpoints/wc-merged --out-dir /mnt/halo/wc/eval \
      --max-items 200 --seeds 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import task_gen  # noqa: E402


def resolve_checkpoint(path: str) -> str:
    """A halo output_dir holds checkpoint-* subdirs (full or peft — peft ones carry
    adapter_config.json, sometimes no config.json); resolve to the newest."""
    if os.path.isdir(path):
        cands = sorted(
            (os.path.join(path, d) for d in os.listdir(path)
             if d.startswith("checkpoint-")
             and (os.path.isfile(os.path.join(path, d, "config.json"))
                  or os.path.isfile(os.path.join(path, d, "adapter_config.json")))),
            key=lambda p: int(p.rsplit("checkpoint-", 1)[1]),
        )
        if cands:
            return cands[-1]
    return path


def merge_adapter(base: str, adapter: str, merged_out: str) -> str:
    """Merge a peft adapter checkpoint into a full model dir (idempotent)."""
    if os.path.isfile(os.path.join(merged_out, "config.json")):
        return merged_out
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt = resolve_checkpoint(adapter)
    tok = AutoTokenizer.from_pretrained(base)
    mdl = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    mdl = PeftModel.from_pretrained(mdl, ckpt)
    mdl = mdl.merge_and_unload()
    os.makedirs(merged_out, exist_ok=True)
    mdl.save_pretrained(merged_out)
    tok.save_pretrained(merged_out)
    return merged_out


def eval_model(name: str, model: str, rows: list[dict], seeds: list[int], args) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model)
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in rows]
    per_seed = {}
    completions_out = []
    for seed in seeds:
        llm = LLM(model=model, gpu_memory_utilization=args.gpu_memory_utilization,
                  max_model_len=args.max_model_len, seed=seed)
        sp = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=args.max_tokens, seed=seed)
        outs = llm.generate(prompts, sp)
        texts = [o.outputs[0].text for o in outs]
        if seed == seeds[0]:
            completions_out = texts
        ops_ok = ans_ok = 0
        for r, t in zip(rows, texts):
            s = task_gen.score_completion(t, r)
            ops_ok += int(s["ops_correct"])
            ans_ok += int(s["answer_correct"])
        per_seed[str(seed)] = {
            "n": len(rows), "ops_acc": round(ops_ok / len(rows), 4), "answer_acc": round(ans_ok / len(rows), 4),
        }
        del llm
    n = len(rows)
    agg = {
        "model": name,
        "resolved": model,
        "n": n,
        "per_seed": per_seed,
        "ops_acc": round(sum(v["ops_acc"] for v in per_seed.values()) / len(per_seed), 4),
        "answer_acc": round(sum(v["answer_acc"] for v in per_seed.values()) / len(per_seed), 4),
    }
    if completions_out:
        with open(os.path.join(args.out_dir, f"heldout_completions.{name}.jsonl"), "w") as f:
            for r, t in zip(rows, completions_out):
                f.write(json.dumps({"id": r["id"], "prompt": r["prompt"],
                                    "completion": t, "answer": r["answer"], "ops": r["ops"]}) + "\n")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--tuned", default="", help="adapter ckpt dir or HF repo or merged dir")
    ap.add_argument("--merged", default="/tmp/wc-merged")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-items", type=int, default=200)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = json.load(open(args.heldout))[: args.max_items]
    seeds = [int(s) for s in args.seeds.split(",")]

    baseline = eval_model("baseline", args.base, rows, seeds, args)
    with open(os.path.join(args.out_dir, "result.baseline.json"), "w") as f:
        json.dump(baseline, f, indent=1)
    print(f"[eval] baseline: {json.dumps({k: baseline[k] for k in ('ops_acc', 'answer_acc')})}", flush=True)

    adapter = None
    if args.tuned:
        tuned = args.tuned
        if os.path.isdir(tuned) and os.path.isfile(os.path.join(resolve_checkpoint(tuned), "adapter_config.json")):
            tuned = merge_adapter(args.base, tuned, args.merged)
            print(f"[eval] merged peft adapter -> {tuned}", flush=True)
        adapter = eval_model("adapter", tuned, rows, seeds, args)
        with open(os.path.join(args.out_dir, "result.adapter.json"), "w") as f:
            json.dump(adapter, f, indent=1)
        print(f"[eval] adapter: {json.dumps({k: adapter[k] for k in ('ops_acc', 'answer_acc')})}", flush=True)

    summary = {"heldout": os.path.basename(args.heldout), "n": len(rows), "seeds": seeds,
               "baseline": {k: baseline[k] for k in ("ops_acc", "answer_acc")},
               "adapter": ({k: adapter[k] for k in ("ops_acc", "answer_acc")} if adapter else None),
               "delta_ops_acc": round((adapter or baseline)["ops_acc"] - baseline["ops_acc"], 4),
               "delta_answer_acc": round((adapter or baseline)["answer_acc"] - baseline["answer_acc"], 4)}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("[eval] summary: " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
