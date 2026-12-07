#!/usr/bin/env bash
# stage_job.sh <stage> — runs INSIDE the HF job container (blackwell-1.3.0 image,
# /workspace = published Halo 1.3.0, /ft = this track's pipeline decoded from the
# embedded base64 tarball, /outputs = bucket volume, HF_HOME=/outputs/hf).
# No secrets are handled here beyond the HF_TOKEN env provided by the job's
# --secrets wiring (never printed, never written; NO `set -x`).
# Stages: prefetch fixsnap base_dev smoke data train merge sweep eval dryupload
set -euo pipefail
STAGE="${1:?stage}"
ROOT=/outputs/ft-mistralrtx
BASE_MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16
BASE_REV=fb3313d27dd71163eb24636a1845883489b542f2
mkdir -p "$ROOT"/{data,checkpoints,merged,eval,logs}
export PYTHONPATH=/workspace
export HALO_IN_CONTAINER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WH="uvx whitehalo==1.3.0"

echo "=== stage_job start stage=$STAGE $(date -u +%FT%TZ) gpu=$(nvidia-smi -L 2>/dev/null | head -1 || echo none)"

case "$STAGE" in
  prefetch)
    # cache the BF16 snapshot (17.8 GB) into the bucket-mounted HF_HOME (persists across jobs)
    hf download "$BASE_MODEL" --revision "$BASE_REV"
    echo "PREFETCH OK $(du -sh /outputs/hf 2>/dev/null || true)"
    ;;
  fixsnap)
    # ADDENDUM-3 root cause, applied from the start on this track: transformers 5.x
    # needs fix_mistral_regex=true for the mistral3/tekken tokenizer, else [/INST]
    # tokenizes as id 1093 (not 4) and the base answers </s> immediately.
    # halo loads the tokenizer itself without kwargs, so patch the CACHED snapshot's
    # tokenizer_config.json (hub repo + kit untouched; .bak kept).
    SNAP=$(ls -d /outputs/hf/hub/models--mistralai--Ministral-3-8B-Instruct-2512-BF16/snapshots/*/ | head -1)
    TC="$SNAP/tokenizer_config.json"
    cp "$TC" "$TC.bak-pre-fixregex"
    python3 - "$TC" <<'PY'
import json, sys
p = sys.argv[1]
cfg = json.load(open(p))
cfg["fix_mistral_regex"] = True
json.dump(cfg, open(p, "w"), indent=2)
print("patched", p, "fix_mistral_regex=", cfg["fix_mistral_regex"])
PY
    ;;
  base_dev)
    # BASE dev n=400 seed 0 greedy BEVOR data gen (PREREG §3: base dev Ziel 0.3-0.6;
    # KS-1 gate [0.2, 0.75]; >0.7 -> Task härter machen vor data gen)
    python3 /ft/eval_task.py --base "$BASE_MODEL" --revision "$BASE_REV" --seeds 1 \
      --split dev --n 400 --out-dir "$ROOT/eval/base_dev"
    cat "$ROOT/eval/base_dev/result.baseline.json"
    ;;
  smoke)
    python3 /ft/gen_data.py --smoke --n 64 --k 8
    $WH launch grpo/offline /ft/recipe_mistralrtx_lora.yaml -n 1 -- \
      --max_steps 5 --save_strategy no --output_dir "$ROOT/checkpoints/smoke" \
      --dataset "$ROOT/data/ft_mistralrtx_offline_grpo.jsonl"
    echo "SMOKE_RC=0"
    ;;
  data)
    python3 /ft/gen_data.py --n 2000 --k 8
    ;;
  train)
    $WH launch grpo/offline /ft/recipe_mistralrtx_lora.yaml -n 1
    echo "TRAIN_RC=0"
    ;;
  merge)
    for ck in "$ROOT"/checkpoints/ft-mistralrtx-ministral8b-lora/checkpoint-*; do
      [ -d "$ck" ] || continue
      n=$(basename "$ck")
      python3 /workspace/scripts/after_training/merge_peft_adapters.py \
        --adapter_dir "$ck" --output_dir "$ROOT/merged/$n" --device_map cpu
    done
    echo "MERGE_RC=0"
    ;;
  sweep)
    # base dev (seed 0, n=400) falls nicht schon gemessen, dann jedes merged ckpt
    python3 /ft/eval_task.py --base "$BASE_MODEL" --revision "$BASE_REV" --seeds 1 \
      --split dev --n 400 --out-dir "$ROOT/eval/sweep_base" || true
    python3 - "$ROOT" <<'PY'
import json, os, subprocess, sys
root = sys.argv[1]
base = json.load(open(f"{root}/eval/sweep_base/result.baseline.json"))["accuracy"] \
    if os.path.exists(f"{root}/eval/sweep_base/result.baseline.json") else None
rows = []
for n in sorted(os.listdir(f"{root}/merged")):
    p = f"{root}/merged/{n}"
    if not os.path.isdir(p):
        continue
    out = f"{root}/eval/sweep/{n}"
    subprocess.run(["python3", "/ft/eval_task.py", "--base", p, "--seeds", "1",
                    "--split", "dev", "--n", "400", "--out-dir", out], check=True)
    acc = json.load(open(f"{out}/result.baseline.json"))["accuracy"]
    rows.append({"ckpt": n, "dev_acc": acc})
best = max(rows, key=lambda r: r["dev_acc"]) if rows else None
summary = {"base_dev": base, "rows": rows, "best": best,
           "ks2_pass": bool(best and base is not None and best["dev_acc"] >= base + 0.03)}
json.dump(summary, open(f"{root}/eval/sweep/sweep.json", "w"), indent=2)
print("SWEEP_BEGIN"); print(json.dumps(summary, indent=2)); print("SWEEP_END")
PY
    ;;
  eval)
    BEST=$(python3 -c "import json;print(json.load(open('$ROOT/eval/sweep/sweep.json'))['best']['ckpt'])")
    echo "best ckpt: $BEST"
    python3 /ft/eval_task.py --base "$BASE_MODEL" --revision "$BASE_REV" \
      --tuned "$ROOT/merged/$BEST" --seeds 3 --split test --n 1000 \
      --out-dir "$ROOT/eval/final"
    python3 /ft/eval_task.py --base "$BASE_MODEL" --revision "$BASE_REV" \
      --tuned "$ROOT/merged/$BEST" --seeds 3 --split test2 --n 1000 \
      --out-dir "$ROOT/eval/final_test2" || true
    echo "EVAL_SUMMARY_BEGIN"; cat "$ROOT/eval/final/summary.json"; echo "EVAL_SUMMARY_END"
    ;;
  dryupload)
    # HF-Upload bleibt in dieser Session dry-run (HART-REGEL); --go macht nur die
    # Haupt-Session nach Gates + GO.
    python3 /ft/upload_hf_mistralrtx.py --dry-run
    ;;
  *)
    echo "unknown stage: $STAGE" >&2; exit 2;;
esac
echo "=== stage_job end stage=$STAGE rc=0 $(date -u +%FT%TZ)"
