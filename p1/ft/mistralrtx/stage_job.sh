#!/usr/bin/env bash
# stage_job.sh <stage> — runs INSIDE the HF job container (blackwell-1.3.0 image,
# /workspace = published Halo 1.3.0, /ft = this track's pipeline decoded from the
# embedded base64 tarball, /outputs = bucket volume, HF_HOME=/outputs/hf).
# No secrets are handled here beyond the HF_TOKEN env provided by the job's
# --secrets wiring (never printed, never written; NO `set -x`).
#
# Model materialization: HF bucket volumes persist only blobs/trees (no snapshots/
# dir), so the ADDENDUM-3 tokenizer fix cannot live in the bucket cache. Every stage
# that loads the base instead materializes a LOCAL copy at /tmp/mdl
# (`hf download --local-dir`, container disk 475 GB) and patches its
# tokenizer_config.json to fix_mistral_regex=true (ADDENDUM-3 root cause of the H100
# track, applied from the start here; .bak kept; hub repo and kit untouched). The
# train/smoke stages sed a RUNTIME copy of the recipe with model_name_or_path=/tmp/mdl
# (same path in every job, so merge finds the base the adapter names); the committed
# recipe keeps the hub id + revision for the manifest.
#
# Stages: prefetch fixsnap base_dev smoke data train merge sweep eval dryupload
# Zyklus 2 (ADDENDUM-3) parameterisiert ueber CYCLE_* Env (vom Runner per -e):
#   CYCLE_N=4000 CYCLE_K=16 CYCLE_STEPS=500 CYCLE_SAVE=50 [CYCLE_LR=2e-6]
#   CYCLE_OUT=ft-mistralrtx-ministral8b-lora-c2v1 CYCLE_RECIPE=recipe_mistralrtx_lora_v2.yaml
# Defaults = Zyklus 1 (N=2000, k=8, 250 steps, save 25, v1 recipe/out).
set -euo pipefail
STAGE="${1:?stage}"
ROOT=/outputs/ft-mistralrtx
BASE_MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16
BASE_REV=fb3313d27dd71163eb24636a1845883489b542f2
FT_MODEL_DIR=/tmp/mdl
CYCLE_N="${CYCLE_N:-2000}"
CYCLE_K="${CYCLE_K:-8}"
CYCLE_STEPS="${CYCLE_STEPS:-250}"
CYCLE_SAVE="${CYCLE_SAVE:-25}"
CYCLE_LR="${CYCLE_LR:-}"
CYCLE_OUT="${CYCLE_OUT:-ft-mistralrtx-ministral8b-lora}"
CYCLE_RECIPE="${CYCLE_RECIPE:-recipe_mistralrtx_lora.yaml}"
echo "CYCLE params: N=$CYCLE_N K=$CYCLE_K STEPS=$CYCLE_STEPS SAVE=$CYCLE_SAVE LR=${CYCLE_LR:-<recipe>} OUT=$CYCLE_OUT RECIPE=$CYCLE_RECIPE"
mkdir -p "$ROOT"/{data,checkpoints,merged,eval,logs}
export PYTHONPATH=/workspace
export HALO_IN_CONTAINER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WH="uvx whitehalo==1.3.0"

materialize_model() {
  if [ ! -f "$FT_MODEL_DIR/config.json" ]; then
    hf download "$BASE_MODEL" --revision "$BASE_REV" --local-dir "$FT_MODEL_DIR"
  fi
  TC="$FT_MODEL_DIR/tokenizer_config.json"
  if [ -f "$TC" ] && [ ! -f "$TC.bak-pre-fixregex" ]; then
    cp "$TC" "$TC.bak-pre-fixregex"
  fi
  python3 - "$TC" <<'PY'
import json, os, sys
p = sys.argv[1]
if os.path.exists(p):
    cfg = json.load(open(p))
    if cfg.get("fix_mistral_regex") is not True:
        cfg["fix_mistral_regex"] = True
        json.dump(cfg, open(p, "w"), indent=2)
        print("patched", p)
    else:
        print("already patched", p)
PY
}

runtime_recipe() {  # $1 = out path, $2 = recipe name — committed recipe + local patched base
  local REC="${2:-recipe_mistralrtx_lora.yaml}"
  sed -e "s|^model_name_or_path:.*|model_name_or_path: $FT_MODEL_DIR|" \
      -e "/^model_revision:/d" "/ft/$REC" > "$1"
  echo "runtime recipe: $1 (from $REC)"; grep -E "^model_name_or_path|^model_revision" "$1" || true
}

echo "=== stage_job start stage=$STAGE $(date -u +%FT%TZ) gpu=$(nvidia-smi -L 2>/dev/null | head -1 || echo none)"

case "$STAGE" in
  prefetch)
    # warm the bucket HF cache (blobs/trees) — GPU stages still materialize /tmp/mdl
    hf download "$BASE_MODEL" --revision "$BASE_REV"
    echo "PREFETCH OK $(du -sh /outputs/hf 2>/dev/null || true)"
    ;;
  fixsnap)
    # verify the tokenizer fix: special ids must be [/INST]=4, [INST]=3, </s>=2
    materialize_model
    python3 - "$FT_MODEL_DIR" <<'PY'
import sys
from transformers import AutoTokenizer
d = sys.argv[1]
tok_fix = AutoTokenizer.from_pretrained(d, fix_mistral_regex=True)
tok_plain = AutoTokenizer.from_pretrained(d)  # patched tokenizer_config carries the flag
print("with flag   : [/INST]=%d [INST]=%d </s>=%d" % (
    tok_fix.convert_tokens_to_ids("[/INST]"), tok_fix.convert_tokens_to_ids("[INST]"),
    tok_fix.convert_tokens_to_ids("</s>")))
print("patched cfg : [/INST]=%d [INST]=%d </s>=%d" % (
    tok_plain.convert_tokens_to_ids("[/INST]"), tok_plain.convert_tokens_to_ids("[INST]"),
    tok_plain.convert_tokens_to_ids("</s>")))
assert tok_fix.convert_tokens_to_ids("[/INST]") == 4
assert tok_plain.convert_tokens_to_ids("[/INST]") == 4
print("FIXSNAP OK")
PY
    ;;
  base_dev)
    # BASE dev n=400 seed 0 greedy BEVOR data gen (PREREG §3: base dev Ziel 0.3-0.6;
    # KS-1 gate [0.2, 0.75]; >0.7 -> Task härter machen vor data gen)
    materialize_model
    python3 /ft/eval_task.py --base "$FT_MODEL_DIR" --seeds 1 \
      --split dev --n 400 --out-dir "$ROOT/eval/base_dev"
    cat "$ROOT/eval/base_dev/result.baseline.json"
    ;;
  smoke)
    materialize_model
    python3 /ft/gen_data.py --smoke --n 64 --k "$CYCLE_K" --model "$FT_MODEL_DIR"
    runtime_recipe /tmp/recipe_smoke.yaml "$CYCLE_RECIPE"
    OVERRIDE=(--max_steps 5 --save_strategy no --output_dir "$ROOT/checkpoints/smoke")
    [ -n "$CYCLE_LR" ] && OVERRIDE+=(--learning_rate "$CYCLE_LR")
    $WH launch grpo/offline /tmp/recipe_smoke.yaml -n 1 -- ${OVERRIDE[@]+"${OVERRIDE[@]}"}
    echo "SMOKE_RC=0"
    ;;
  data)
    materialize_model
    python3 /ft/gen_data.py --n "$CYCLE_N" --k "$CYCLE_K" --model "$FT_MODEL_DIR"
    ;;
  train)
    materialize_model
    # Guard: Datenkarte muss zu diesem Zyklus passen (nie auf stale Daten trainieren)
    python3 - "$ROOT/data/data_card.json" "$CYCLE_N" "$CYCLE_K" <<'PY'
import json, sys
card = json.load(open(sys.argv[1]))
n, k = int(sys.argv[2]), int(sys.argv[3])
assert not card.get("smoke"), "data card is a SMOKE card"
assert card["n"] == n and card["k"] == k, \
    f"data card mismatch: card n={card['n']} k={card['k']} vs cycle N={n} k={k}"
print(f"DATA CARD OK n={n} k={k} mean_reward={card['mean_reward']}")
PY
    runtime_recipe /tmp/recipe_train.yaml "$CYCLE_RECIPE"
    OVERRIDE=(--max_steps "$CYCLE_STEPS" --save_steps "$CYCLE_SAVE"
              --output_dir "$ROOT/checkpoints/$CYCLE_OUT")
    [ -n "$CYCLE_LR" ] && OVERRIDE+=(--learning_rate "$CYCLE_LR")
    $WH launch grpo/offline /tmp/recipe_train.yaml -n 1 -- ${OVERRIDE[@]+"${OVERRIDE[@]}"}
    echo "TRAIN_RC=0"
    ;;
  posttrain)
    # merge + sweep + eval in ONE job on LOCAL disk: the bucket FUSE mount drops
    # large/small file writes (EIO / vanished shards), so merged models never go
    # through it. Train ckpts are READ from the bucket (reads verified reliable),
    # merged locally to /tmp/merged, swept and evaluated there; only small JSON
    # artifacts are written back to the bucket (with retries) and printed to logs.
    materialize_model   # /tmp/mdl — same path the adapter names as base
    mkdir -p /tmp/ckpts /tmp/merged /tmp/eval
    # CKPT_SRC default: bucket; trainpost uebergibt /tmp/c2train (lokale Disk —
    # Bucket-FUSE verlor die c2v2-ckpt-Writes komplett, ADDENDUM-5)
    CKPT_SRC="${CKPT_SRC:-$ROOT/checkpoints/$CYCLE_OUT}"
    echo "ckpt source: $CKPT_SRC"
    for ck in "$CKPT_SRC"/checkpoint-*; do
      [ -d "$ck" ] || continue
      n=$(basename "$ck")
      for a in 1 2 3; do
        rm -rf "/tmp/ckpts/$n"
        cp -r "$ck" "/tmp/ckpts/$n" 2>/dev/null
        [ -f "/tmp/ckpts/$n/adapter_config.json" ] && break
        sleep 3
      done
      [ -f "/tmp/ckpts/$n/adapter_config.json" ] || { echo "ckpt copy failed: $n"; exit 1; }
    done
    echo "ckpts: $(ls /tmp/ckpts | tr '\n' ' ')"
    for n in $(ls /tmp/ckpts); do
      python3 /workspace/scripts/after_training/merge_peft_adapters.py \
        --adapter_dir "/tmp/ckpts/$n" --output_dir "/tmp/merged/$n" --device_map cpu
      echo "merged $n"
    done
    echo "MERGE_RC=0"
    # --- sweep: base dev + every merged ckpt, dev n=400 seed 0 greedy ---
    python3 /ft/eval_task.py --base "$FT_MODEL_DIR" --seeds 1 --train-n "$CYCLE_N" \
      --split dev --n 400 --out-dir /tmp/eval/sweep_base
    python3 - "$CYCLE_N" <<'PY'
import json, os, subprocess, sys
train_n = sys.argv[1]
base = json.load(open("/tmp/eval/sweep_base/result.baseline.json"))["accuracy"]
rows = []
for n in sorted(os.listdir("/tmp/merged")):
    p = f"/tmp/merged/{n}"
    if not os.path.isdir(p):
        continue
    out = f"/tmp/eval/sweep/{n}"
    subprocess.run(["python3", "/ft/eval_task.py", "--base", p, "--seeds", "1",
                    "--train-n", train_n,
                    "--split", "dev", "--n", "400", "--out-dir", out], check=True)
    acc = json.load(open(f"{out}/result.baseline.json"))["accuracy"]
    rows.append({"ckpt": n, "dev_acc": acc})
    print(f"[sweep] {n}: dev_acc={acc:.4f} (base {base:.4f})", flush=True)
best = max(rows, key=lambda r: r["dev_acc"]) if rows else None
summary = {"base_dev": base, "rows": rows, "best": best,
           "ks2_pass": bool(best and best["dev_acc"] >= base + 0.03)}
os.makedirs("/tmp/eval/sweep", exist_ok=True)
json.dump(summary, open("/tmp/eval/sweep/sweep.json", "w"), indent=2)
print("SWEEP_BEGIN"); print(json.dumps(summary, indent=2)); print("SWEEP_END")
PY
    # --- ship eval: best ckpt on held-out test n=1000, 3 seeds, greedy, keyless ---
    BEST=$(python3 -c "import json;print(json.load(open('/tmp/eval/sweep/sweep.json'))['best']['ckpt'])")
    echo "best ckpt: $BEST"
    python3 /ft/eval_task.py --base "$FT_MODEL_DIR" --train-n "$CYCLE_N" \
      --tuned "/tmp/merged/$BEST" --seeds 3 --split test --n 1000 \
      --out-dir /tmp/eval/final
    python3 /ft/eval_task.py --base "$FT_MODEL_DIR" --train-n "$CYCLE_N" \
      --tuned "/tmp/merged/$BEST" --seeds 3 --split test2 --n 1000 \
      --out-dir /tmp/eval/final_test2 || true
    echo "EVAL_SUMMARY_BEGIN"; cat /tmp/eval/final/summary.json; echo "EVAL_SUMMARY_END"
    # ADDENDUM-6 (Haupt-Session, User-GO Fakt 224): best merged ckpt -> HF public
    export ALLOW_UPLOAD_GO=1 BEST_CKPT="$BEST" CKPT_GLOB="/tmp/merged/checkpoint-*"
    python3 /ft/upload_hf_mistralrtx.py --go || echo "UPLOAD_RC=$?"
    # persist small artifacts to the bucket with retries (logs are authoritative)
    for a in 1 2 3 4 5; do
      rm -rf "$ROOT/eval"; mkdir -p "$ROOT/eval"
      if cp -r /tmp/eval "$ROOT/eval" 2>/dev/null && [ -f "$ROOT/eval/final/summary.json" ]; then break; fi
      sleep 5
    done
    echo "POSTTRAIN_RC=0"
    ;;
  trainpost)
    # Zyklus 2 (ADDENDUM-5): train + merge/sweep/eval in ONE Job, ckpts auf
    # lokaler Disk (/tmp/c2train) — die Bucket-FUSE hat die c2v2-ckpt-Writes
    # zwischen Jobs komplett verloren (posttrain sah 0 ckpts, 2 ERROR-Jobs).
    materialize_model
    python3 - "$ROOT/data/data_card.json" "$CYCLE_N" "$CYCLE_K" <<'PY'
import json, sys
card = json.load(open(sys.argv[1]))
n, k = int(sys.argv[2]), int(sys.argv[3])
assert not card.get("smoke"), "data card is a SMOKE card"
assert card["n"] == n and card["k"] == k, \
    f"data card mismatch: card n={card['n']} k={card['k']} vs cycle N={n} k={k}"
print(f"DATA CARD OK n={n} k={k} mean_reward={card['mean_reward']}")
PY
    runtime_recipe /tmp/recipe_train.yaml "$CYCLE_RECIPE"
    OVERRIDE=(--max_steps "$CYCLE_STEPS" --save_steps "$CYCLE_SAVE"
              --output_dir /tmp/c2train)
    [ -n "$CYCLE_LR" ] && OVERRIDE+=(--learning_rate "$CYCLE_LR")
    $WH launch grpo/offline /tmp/recipe_train.yaml -n 1 -- ${OVERRIDE[@]+"${OVERRIDE[@]}"}
    echo "TRAIN_RC=0"
    CKPT_SRC=/tmp/c2train bash /ft/stage_job.sh posttrain
    echo "TRAINPOST_RC=0"
    ;;
  eval)
    # ADDENDUM-7 (PREREG-FT-MISTRAL-RTX-20261212-ADDENDUM-7): evidence-only
    # Robustness-Eval des gepushten Ship-Werts — KEIN Push, keine Aenderung an
    # result.json/submission.yaml/SUBMISSION.md, eval_command im Manifest bleibt
    # byte-identisch (dieser Stage nutzt nur andere --seeds/--n/--split-Werte).
    # HF_HOME auf lokale Disk: snapshot_download schreibt sonst snapshots/ auf die
    # Bucket-FUSE (EIO). --train-n 4000 = voller Zyklus-2-Train-Seedbereich
    # (overlap-assert 0 gegen 800000..803999 + dev/test2). --dump-items ist
    # additiv in eval_task.py (Default aus) und schreibt nur Per-Item-Grades.
    export HF_HOME=/tmp/hf
    mkdir -p /tmp/hf
    TUNED_REPO=bemlerlabs/halo-ft-mistralrtx-ministral8b
    ROB_SEEDS="${ROB_SEEDS:-5}"; ROB_N="${ROB_N:-2000}"
    echo "robustness eval: seeds=$ROB_SEEDS n=$ROB_N split=test (+ test2 seeds=3 n=1000)"
    python3 /ft/eval_task.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 \
      --tuned "$TUNED_REPO" --train-n 4000 \
      --seeds "$ROB_SEEDS" --split test --n "$ROB_N" \
      --dump-items /tmp/eval-results-robust-test/items.json \
      --out-dir /tmp/eval-results-robust-test
    python3 /ft/eval_task.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 \
      --tuned "$TUNED_REPO" --train-n 4000 \
      --seeds 3 --split test2 --n 1000 \
      --dump-items /tmp/eval-results-robust-test2/items.json \
      --out-dir /tmp/eval-results-robust-test2
    echo "ROBUST_TEST_SUMMARY_BEGIN"; cat /tmp/eval-results-robust-test/summary.json; echo "ROBUST_TEST_SUMMARY_END"
    echo "ROBUST_TEST2_SUMMARY_BEGIN"; cat /tmp/eval-results-robust-test2/summary.json; echo "ROBUST_TEST2_SUMMARY_END"
    # kleine JSON-Artefakte in den Bucket (Retries) + HF evidence-pack Upload
    # (erlaubt bis 12.12. 22:30 CET, ADDENDUM-7 §4; keyless HTTP 200 danach verifizieren)
    for a in 1 2 3 4 5; do
      rm -rf "$ROOT/eval/robustness-20261212"; mkdir -p "$ROOT/eval/robustness-20261212"
      if cp -r /tmp/eval-results-robust-test /tmp/eval-results-robust-test2 \
           "$ROOT/eval/robustness-20261212/" 2>/dev/null; then break; fi
      sleep 5
    done
    hf upload bemlerlabs/halo-ft-hf-evidence-pack \
      /tmp/eval-results-robust-test robustness-20261212/eval-results-robust-test \
      --repo-type dataset || echo "UPLOAD_TEST_RC=$?"
    hf upload bemlerlabs/halo-ft-hf-evidence-pack \
      /tmp/eval-results-robust-test2 robustness-20261212/eval-results-robust-test2 \
      --repo-type dataset || echo "UPLOAD_TEST2_RC=$?"
    echo "EVAL_STAGE_RC=0"
    ;;
  dryupload)
    # HF-Upload bleibt dry-run (HART-REGEL); --go macht nur die Haupt-Session nach GO.
    python3 /ft/upload_hf_mistralrtx.py --dry-run
    ;;
  *)
    echo "unknown stage: $STAGE" >&2; exit 2;;
esac
echo "=== stage_job end stage=$STAGE rc=0 $(date -u +%FT%TZ)"
