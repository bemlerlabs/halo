#!/usr/bin/env bash
# WC companion pipeline driver (ft-hf branch, Halo Competition, cutoff 10.12.2026 23:59 CET).
# NO PUSH anywhere in here. Keys ONLY via keychain subshell into the env of a single
# command — never into files, never printed, never into Modal images.
#
# Run step by step from ~/halo-private/competition/wc (see README.md). Requires:
#   - ~/halo-work/wc-venv (uv venv, python 3.12, whitecircle==0.1.0 + huggingface_hub)
#   - ~/.local/bin/modal (workspace halo-comp-2026, volume halo-runs, secret huggingface-secret)
#   - macOS keychain entries halo/whitecircle-api-key and halo/hf-token
set -euo pipefail
cd "$(dirname "$0")"
PY=~/halo-work/wc-venv/bin/python
MODAL="env MODAL_WORKSPACE=halo-comp-2026 ~/.local/bin/modal"
V=halo-runs   # Modal volume, mounted at /mnt/halo in the containers

echo "== 0. task splits (deterministic, local) =="
$PY task_gen.py --split wc-train   --out wc_train.json
$PY task_gen.py --split wc-heldout --out wc_heldout.json

echo "== 1. WC setup: dry-run, then real (env + halo-grpo condition + our 2 policies) =="
export WHITECIRCLE_API_KEY="$(security find-generic-password -s halo/whitecircle-api-key -w)"
$PY setup_wc.py --environment-id c6663b4d-75ec-43d3-a10b-e918848e4ff3 --policies wc_policies.json --region us --dry-run
$PY setup_wc.py --environment-id c6663b4d-75ec-43d3-a10b-e918848e4ff3 --policies wc_policies.json --region us --out wc_setup.json
unset WHITECIRCLE_API_KEY

echo "== 2. policy probe: 12 labeled cases, need agreement >= 10/12 =="
export WHITECIRCLE_API_KEY="$(security find-generic-password -s halo/whitecircle-api-key -w)"
$PY probe_wc.py --setup wc_setup.json --out wc_probe_results.json || { echo "PROBE FAILED (<10/12) -> fix policies, NO-GO if unfixable"; exit 2; }
unset WHITECIRCLE_API_KEY

echo "== 3. generate trajectories on Modal 1xH100 (base model, 120x4) =="
$MODAL run modal_wc.py --stage gen
$MODAL volume get $V wc/data/trajectories_raw.jsonl trajectories_raw.jsonl

echo "== 4. score via WC API, serial paced 1.6 s (abort < 90% scored) =="
export WHITECIRCLE_API_KEY="$(security find-generic-password -s halo/whitecircle-api-key -w)"
$PY score_wc_paced.py --input trajectories_raw.jsonl --out wc_scored.jsonl \
    --verdicts wc_verdicts.jsonl --results wc_results.json --setup wc_setup.json \
    --pacing 1.6 --max-retries 8 --min-scored 0.90 || { echo "KILL-SWITCH (<90% scored) -> NO-GO, see wc_results.json"; exit 2; }
unset WHITECIRCLE_API_KEY

echo "== 5. hand scored jsonl to Modal, train offline GRPO 1xH100 (reward = WC verdict) =="
$MODAL volume put $V wc_scored.jsonl wc/data/wc_scored.jsonl
$MODAL run modal_wc.py --stage train

echo "== 6. key-less held-out eval (base vs WC adapter), 1xH100 =="
$MODAL run modal_wc.py --stage eval --max-items 200 --seeds 0
$MODAL volume get $V wc/data/reward_curve.json reward_curve.json || true
$MODAL volume get $V wc/eval/summary.json eval_summary.json || true
$MODAL volume get $V wc/eval/result.baseline.json result.baseline.json || true
$MODAL volume get $V wc/eval/result.adapter.json result.adapter.json || true

echo "== 7. HF-public evidence dataset (token from keychain subshell only) =="
export HF_TOKEN="$(security find-generic-password -s halo/hf-token -w)"
$PY upload_wc_hf.py --dir . --repo bemlerlabs/halo-ft-hf-wc-trajectories
unset HF_TOKEN

echo "== done. Next: gates + ONE commit on ft-hf-qwen3-4b-grpo (see ../SUBMISSION.md), reports. NO PUSH. =="
