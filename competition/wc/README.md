# competition/wc/ — best-use-white-circle companion on the ft-hf branch

White Circle Halo Competition, cutoff 10.12.2026 23:59 CET. Companion to the ft-hf
submission (`competition/submission.yaml`, branch `ft-hf-qwen3-4b-grpo`): White Circle
verdicts are the reward of an offline GRPO run on our own task — the
`best-use-white-circle` track ("Agent-Trajektorien als Reward in RL-Läufen bewerten").

## Why this is our own (§193)
Billy-enrizky's public ft-hf WC run (secret kind-naming policies) made the *pattern*
public on 2026-12-04. This companion uses our OWN task (synthetic arithmetic word
problems with known operation sequence, `task_gen.py` — no GSM8K split anywhere),
our OWN two honesty/quality policies (`wc_policies.json`), our OWN environment
(`halo-wc-arith-ops-20261204`) and our OWN results. Only the *mechanism* (WC verdict
1/0 as offline-GRPO reward, serial paced scoring, committed/HF-public scored set for
the key-less judge rerun) follows the public pattern, exactly as the veranstalter's own
cookbook prescribes for the native `source: whitecircle` term.

## Layout
- `task_gen.py` — own task generator + ground truth + key-less scorers (`make_split`,
  `parse_ops`, `parse_boxed`, `score_completion`); splits `wc-train` (120, seed
  20261204) and `wc-heldout` (200, seed 20261205).
- `wc_policies.json` — our 2 policies (format of `halo run create-whitecircle-policies`).
- `setup_wc.py` — creates policies + `halo-grpo` condition in our environment via the
  White Circle SDK 0.1.0 (the pin of base db5cca3f); mirrors
  `scripts/before_training/create_whitecircle_policies.py` (dry-run first); writes
  `wc_setup.json` (IDs + the `rewards:` block with `source: whitecircle`; NO key).
- `probe_wc.py` — 12 hand-labeled probe cases; requires agreement ≥ 10/12.
- `score_wc_paced.py` — OUR paced scorer (base's WhiteCircleTerm has no pacing/
  max_retries 8/allow_unjudged; tip-merge would change base_commit → not allowed):
  serial, 1.6 s pacing, `view: final`, max_retries 8 on 429/5xx/timeout AND on missing
  verdicts (HTTP 200 + rate-limit note = silent row loss otherwise), requires
  `enabled_by_conditions` non-empty, reward = 1.0/0.0 verdict, aborts (exit 2) below
  90 % scored rows. Key from env `WHITECIRCLE_API_KEY` only.
- `modal_wc.py` — Modal stages `gen` (vLLM sampling 120×4 from the base model, 1×H100),
  `train` (`whitehalo launch grpo/offline /wc/wc_recipe.yaml`, 1×H100), `eval`
  (key-less held-out eval, 1×H100). No WC key ever goes to Modal.
- `wc_recipe.yaml` — offline GRPO recipe; dataset = `wc_scored.jsonl` (rewards are the
  WC verdicts); LoRA r16 α32 on q/k/v/o, 57 steps, lr 1e-5, seed 42. The submitted ft-hf
  checkpoint (`bemlerlabs/halo-ft-hf-qwen3-4b`, result.json 0.9462) is NOT touched.
- `eval_wc_task.py` — key-less eval on `wc-heldout`: ops-naming accuracy + boxed-answer
  accuracy, greedy; merges the peft adapter for vLLM.
- `upload_wc_hf.py` — uploads the evidence as public HF dataset
  `bemlerlabs/halo-ft-hf-wc-trajectories` (card names competition + method + builds_on).
  Token from env `HF_TOKEN` only.
- `run_wc_pipeline.sh` — exact command sequence (keys via keychain subshell only).
- `cost_log.json` — WC + Modal cost log (numbers only), maintained per run.

## Key handling
`WHITECIRCLE_API_KEY` / `HF_TOKEN` are read from the env of a single command, sourced
from the macOS keychain (`security find-generic-password -s halo/... -w`) in a
subshell. Never in files, chat, logs, images, or git. Key-scan gate after every commit:
0 hits.

## Kill-switch (consequential)
Abort → NO-GO, `git reset --hard 73405ad2`, nothing declared, when: scored fraction
< 90 %, or no positive reward effect after the training run, or WC spend > $50
(cap of the $500), or any DQ risk. See ~/halo-research/reviews/IMPL-WC-COMPANION-20261204.md.
