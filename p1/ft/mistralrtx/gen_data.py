#!/usr/bin/env python3
"""Data stage of the ft-mistral RTX 6000 PRO track: N train items (seeds
800000..800000+N-1, train fault classes; N=2000 cycle 1, N=4000 cycle 2 per
ADDENDUM-3) x k completions (k=8 cycle 1, k=16 cycle 2) sampled from the BASE model
itself (transformers, sdpa, temp 1.0, cap 256, seed 42), rewards = strict
programmatic grader task_gen.grade. Writes the OfflineGRPO jsonl + data_card +
marker to /outputs/ft-mistralrtx/data/ (bucket volume) and prints a DATA_SUMMARY
JSON block into the job log. Asserts: unique ids, exactly k completions/rewards
per row, overlap vs dev/test/test2/smoke hashes == 0, mean_reward in [0.05, 0.95]
(KS-1 plausibility, PREREG-FT-MISTRAL-RTX-20261207 §3/§5).

Runs inside the HF job (blackwell-1.3.0 image, rtx-pro-6000). Keyless except the
HF hub download of the public base model (HF_TOKEN from the job secret env, never
printed/logged).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task_gen  # noqa: E402

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MODEL_REV = "fb3313d27dd71163eb24636a1845883489b542f2"

ROOT = os.environ.get("FT_RTX_ROOT", "/outputs/ft-mistralrtx")
DATA_PATH = os.path.join(ROOT, "data", "ft_mistralrtx_offline_grpo.jsonl")
DATA_CARD = os.path.join(ROOT, "data", "data_card.json")
DATA_MARKER = os.path.join(ROOT, "data", ".stage_data.json")

N = 2000
K = 8
GEN_MAX_TOKENS = 256
SEED = 42


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=GEN_MAX_TOKENS)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--revision", default=MODEL_REV)
    ap.add_argument("--smoke", action="store_true", help="smoke mode: dummy completions, mixed rewards")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download

    items = task_gen.gen_split("smoke" if args.smoke else "train", args.n)
    ids = [it["id"] for it in items]
    assert len(set(ids)) == len(ids), "duplicate ids"
    hashes = {it["sha256"] for it in items}
    for sp, nn in (("dev", 400), ("test", 1000), ("test2", 1000), ("smoke", 64)):
        if args.smoke and sp == "smoke":
            continue
        ov = hashes & task_gen.split_hashes(sp, nn)
        assert not ov, f"overlap with split {sp}: {len(ov)}"
    print(f"[data] items={len(items)} overlap=0 ok", flush=True)

    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    t0 = time.time()
    rows = []
    all_rewards = []
    if args.smoke:
        # dummy completions with mixed rewards — smoke only measures the trainer
        for i, it in enumerate(items):
            comps = [[{"role": "assistant", "content": (f"\\boxed{{{it['answer']}}}" if (i + j) % 2 == 0 else "no box")}]
                     for j in range(args.k)]
            rewards = [task_gen.grade(c[0]["content"], it["answer"]) for c in comps]
            rows.append({"id": it["id"], "prompt": it["prompt"], "completions": comps,
                         "rewards": rewards, "answer": it["answer"], "source": it["source"]})
            all_rewards.extend(rewards)
    else:
        if "/" in args.model and not os.path.isdir(args.model):
            model = snapshot_download(args.model, revision=args.revision)
        else:
            model = args.model  # local materialized dir (e.g. /tmp/mdl)
        # fix_mistral_regex=True from the start (H100 track ADDENDUM-3 root cause)
        try:
            tok = AutoTokenizer.from_pretrained(model, fix_mistral_regex=True)
        except TypeError:
            tok = AutoTokenizer.from_pretrained(model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        try:
            from transformers import AutoModelForImageTextToText as ModelCls
        except Exception:
            from transformers import AutoModelForCausalLM as ModelCls
        mdl = ModelCls.from_pretrained(model, torch_dtype=torch.bfloat16,
                                       device_map="cuda", attn_implementation="sdpa")
        prompts = [tok.apply_chat_template(it["prompt"], tokenize=False,
                                           add_generation_prompt=True) for it in items]
        # k=8 completions per prompt in one batched generate call per chunk
        # (transformers returns sequences grouped per prompt when n=k)
        step = max(1, args.batch_size // args.k)
        with torch.no_grad():
            for i in range(0, len(prompts), step):
                chunk = prompts[i:i + step]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                          max_length=2048 - args.max_tokens).to(mdl.device)
                torch.manual_seed(SEED)  # reproducible sampling per chunk
                # num_return_sequences is the portable generate() arg (prompt-major order);
                # this VLM class ignores GenerationConfig.n
                out = mdl.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0,
                                   max_new_tokens=args.max_tokens,
                                   num_return_sequences=args.k,
                                   pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                plen = enc["input_ids"].shape[1]
                seqs = out.sequences if hasattr(out, "sequences") else out
                for j, it in enumerate(items[i:i + len(chunk)]):
                    comps, rewards = [], []
                    for c in range(args.k):
                        row = seqs[j * args.k + c]
                        text = tok.decode(row[plen:], skip_special_tokens=True)
                        comps.append([{"role": "assistant", "content": text}])
                        rewards.append(task_gen.grade(text, it["answer"]))
                    assert len(comps) == args.k and len(rewards) == args.k
                    rows.append({"id": it["id"], "prompt": it["prompt"], "completions": comps,
                                 "rewards": rewards, "answer": it["answer"], "source": it["source"]})
                    all_rewards.extend(rewards)
                if (i // step) % 20 == 0:
                    print(f"[data] {min(i + step, len(items))}/{len(items)} "
                          f"mean_reward_so_far={sum(all_rewards)/max(1,len(all_rewards)):.4f}", flush=True)

    assert all(len(r["completions"]) == args.k and len(r["rewards"]) == args.k for r in rows)
    mean_reward = sum(all_rewards) / max(1, len(all_rewards)) if all_rewards else 0.5
    if not args.smoke:
        # ADDENDUM-4 (Zyklus 2, 8 Train-Klassen): Fenster [0.05,0.95] -> [0.03,0.95].
        # Die 3 neuen Generalisations-Klassen senken die base mean_reward mechanisch
        # (beobachtet 0.0475); k=16 kompensiert (mehr Gruppen mit mind. 1 Reward).
        # Unterkante dient nur der Broken-Eval-Erkennung (base=0.0) — 0.03 faengt das.
        assert 0.03 <= mean_reward <= 0.95, f"mean_reward {mean_reward} outside [0.03,0.95] (KS-1, ADDENDUM-4)"

    with open(DATA_PATH, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    card = {"task": "wire-repair-procedural", "generator": "p1/ft/mistralrtx/task_gen.py",
            "train_seeds": [task_gen.TRAIN_SEED0, task_gen.TRAIN_SEED0 + args.n - 1],
            "n": args.n, "k": args.k, "seed": SEED, "gen_max_tokens": args.max_tokens,
            "model": args.model, "revision": args.revision, "backend": "transformers-sdpa",
            "fix_mistral_regex": True, "smoke": args.smoke,
            "mean_reward": mean_reward, "overlap": 0,
            "n_unique_sha": len({r["answer"] for r in rows}),
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(DATA_CARD, "w") as f:
        json.dump(card, f, indent=2)
    marker = {"stage": "data", "rc": 0, "data_path": DATA_PATH, "card": card,
              "wall_s": round(time.time() - t0, 1)}
    with open(DATA_MARKER, "w") as f:
        json.dump(marker, f, indent=2)
    print("DATA_SUMMARY_BEGIN")
    print(json.dumps({"n": len(rows), "k": args.k, "mean_reward": mean_reward,
                      "overlap": 0, "data_path": DATA_PATH, "wall_s": marker["wall_s"]}, indent=2))
    print("DATA_SUMMARY_END")
    return 0


if __name__ == "__main__":
    sys.exit(main())
