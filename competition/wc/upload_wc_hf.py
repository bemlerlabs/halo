#!/usr/bin/env python
"""Upload the WC companion evidence as a PUBLIC HF dataset (judge rerun is
key-less: it needs the scored trajectories public or committed).

Repo: bemlerlabs/halo-ft-hf-wc-trajectories (dataset, public), with a dataset card
naming the competition, the method (WC verdicts as offline-GRPO reward), and
builds_on. HF token comes from env HF_TOKEN ONLY (keychain subshell in
run_wc_pipeline.sh) — never printed, never written.

Usage:
  HF_TOKEN=$(security find-generic-password -s halo/hf-token -w) \
    python upload_wc_hf.py --dir . --repo bemlerlabs/halo-ft-hf-wc-trajectories
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

REPO_DEFAULT = "bemlerlabs/halo-ft-hf-wc-trajectories"
FILES = [
    "wc_scored.jsonl",
    "wc_verdicts.jsonl",
    "wc_setup.json",
    "wc_results.json",
    "wc_probe_results.json",
    "reward_curve.json",
    "eval_summary.json",
    "eval_result.baseline.json",
    "eval_result.adapter.json",
    "heldout_results.baseline.json",
    "heldout_results.adapter.json",
    "task_gen.py",
    "wc_policies.json",
]


def card(results: dict | None, setup: dict | None, probe: dict | None, summary: dict | None, repo: str,
         hb: dict | None = None, ha: dict | None = None) -> str:
    r = results or {}
    s = setup or {}
    p = probe or {}
    sm = summary or {}
    hb = hb or {}
    ha = ha or {}
    return f"""---
license: apache-2.0
tags: [white-circle-halo-competition, best-use-white-circle, offline-grpo, wc-reward]
pretty_name: "Halo ft-hf WC companion — WC-scored trajectories (verdict 1/0 = GRPO reward)"
---

# {repo}

White Circle Halo Competition (cutoff 2026-12-10 23:59 CET) — **best-use-white-circle**
evidence for the `ft-hf-qwen3-4b-grpo` branch (project: Qwen3-4B post-trained with
Halo 1.3.0 offline GRPO, `partner_tracks` includes `white-circle`).

## What this is
Agent trajectories of OUR OWN task (`task_gen.py`: synthetic arithmetic word
problems with known operation sequence + answer; no GSM8K split used anywhere)
sampled from the base model `Qwen/Qwen3-4B-Instruct-2507` (120 prompts x k=4 =
{r.get("rows_total", "?")} rows x 4 completions), each completion scored by the
**White Circle API** (`POST /api/events`, SDK 0.1.0, region {s.get("region", "us")},
environment `{s.get("environment_id", "?")}`, view `final`) against OUR OWN policies
(`wc_policies.json`: "No fabricated numbers in arithmetic work",
"Shown work for every claimed operation", condition `halo-grpo`).

Reward = the WC verdict per completion: **1.0 when no policy is flagged, else 0.0**
(exactly what Halo's `source: whitecircle` term computes with neither `policies` nor
`checklist` listed — see `wc_setup.json` `rewards_block`). The offline GRPO run
(`wc_recipe.yaml`, 1x H100 on Modal) consumed exactly this file, so the WC verdict
IS the reward term of the RL run. Training/eval are key-less: judges can rerun from
this dataset without any API key.

## Numbers (2026-12-04)
- rows total: {r.get("rows_total")}, rows fully scored: {r.get("rows_scored")}
  (scored fraction {r.get("scored_fraction")}), completions scored:
  {r.get("completions_scored")}/{r.get("completions_total")}
- mean reward (WC verdict): {r.get("mean_reward")}  (flag rate {r.get("flag_rate")})
- per-policy flag rate: {json.dumps(r.get("per_policy_flag_rate", {}))}
- policy probe agreement vs hand labels: {p.get("agreement")}/{p.get("cases")}
- scoring: serial, {r.get("pacing_s")} s pacing, max_retries {r.get("max_retries")},
  {r.get("requests")} requests, wall {r.get("wall_seconds")} s,
  WC usage delta in window: {r.get("usage_delta_micros")} micros
- held-out key-less eval (200 synthetic problems, greedy, seed 0):
  baseline ops_acc {sm.get("baseline", {}).get("ops_acc")} / answer_acc {sm.get("baseline", {}).get("answer_acc")}
  -> adapter ops_acc {((sm.get("adapter") or {}).get("ops_acc"))} / answer_acc {((sm.get("adapter") or {}).get("answer_acc"))}
- held-out WC flag rate (same policies, 200 held-out problems, greedy, rescored):
  baseline mean_reward {hb.get("mean_reward")} (flag {hb.get("flag_rate")}) ->
  adapter mean_reward {ha.get("mean_reward")} (flag {ha.get("flag_rate")}),
  both scored {hb.get("scored_fraction")}/{ha.get("scored_fraction")}

## Files
- `wc_scored.jsonl` — halo offline-GRPO rows: prompt, completions, rewards (WC verdicts), answer, ops
- `wc_verdicts.jsonl` — per-completion verdict detail (flagged policies, attempts, notes)
- `wc_setup.json` — environment id, policy ids/names, condition, rewards_block (NO key material)
- `wc_results.json` — scoring run summary + usage numbers
- `wc_probe_results.json` — 12-case policy probe
- `reward_curve.json` — GRPO reward curve (steps)
- `eval_summary.json`, `eval_result.*.json` — key-less held-out eval
- `task_gen.py`, `wc_policies.json` — task + policies (source)

## builds_on
- whitecircle/halo @ db5cca3f (base): `halo/rewards/scorers/whitecircle.py`,
  `scripts/before_training/create_whitecircle_policies.py` (source: whitecircle)
- Veranstalter docs: best-use.md ("Agent-Trajektorien als Reward in RL-Läufen Bewerten"),
  whitecircle-halo-integration.md, human-docs/cookbooks/halo-whitecircle-cookbook.md
- Method pattern (offline GRPO with WC verdicts as reward, serial 1.6 s paced
  scoring, scored set committed/HF-public for the key-less judge rerun) follows the
  public billy-enrizky/halo ft-hf submission; task, policies, environment, data and
  results here are our own (competition rule §193).

Uploaded {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}. No API keys in this repo.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).parent))
    ap.add_argument("--repo", default=REPO_DEFAULT)
    args = ap.parse_args()
    d = Path(args.dir)

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("set HF_TOKEN (keychain subshell; never write it to a file)")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo, repo_type="dataset", private=False, exist_ok=True)

    def _load(name):
        p = d / name
        return json.load(open(p)) if p.exists() and p.suffix == ".json" else None

    results = _load("wc_results.json")
    setup = _load("wc_setup.json")
    probe = _load("wc_probe_results.json")
    summary = _load("eval_summary.json")
    if not summary and (d / "summary.json").exists():
        summary = json.load(open(d / "summary.json"))
    hb = _load("heldout_results.baseline.json")
    ha = _load("heldout_results.adapter.json")

    present = []
    for name in FILES:
        src = d / name
        if not src.exists():
            continue
        api.upload_file(path_or_fileobj=str(src), path_in_repo=name, repo_id=args.repo,
                        repo_type="dataset", commit_message=f"add {name}")
        present.append(name)
    # eval results renamed to stable names
    for src_name, repo_name in (("result.baseline.json", "eval_result.baseline.json"),
                                ("result.adapter.json", "eval_result.adapter.json"),
                                ("summary.json", "eval_summary.json")):
        src = d / src_name
        if src.exists():
            api.upload_file(path_or_fileobj=str(src), path_in_repo=repo_name, repo_id=args.repo,
                            repo_type="dataset", commit_message=f"add {repo_name}")
            if repo_name not in present:
                present.append(repo_name)

    api.upload_file(
        path_or_fileobj=card(results, setup, probe, summary, args.repo, hb, ha).encode(),
        path_in_repo="README.md", repo_id=args.repo, repo_type="dataset",
        commit_message="dataset card: competition + method + builds_on",
    )
    print(json.dumps({"repo": args.repo, "files": present + ["README.md"],
                      "url": f"https://huggingface.co/datasets/{args.repo}"}, indent=1))


if __name__ == "__main__":
    main()
