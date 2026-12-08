#!/usr/bin/env bash
# drive_stage.sh <stage> [max_wait_s] — submit one HF-Jobs stage detached, poll to
# terminal state, fetch logs, log real cost via inspect. Run-Session only.
# HF_TOKEN nur via Keychain-Subshell in die Env (nie gedruckt). Exit 0 bei SUCCEEDED.
set -uo pipefail
cd "$(dirname "$0")"
STAGE="${1:?stage}"
MAXW="${2:-28800}"
HF=~/.local/bin/hf

# Token nur in Env dieses Prozesses (nie printen)
v="$(security find-generic-password -s "halo/hf-token" -w 2>/dev/null)"
if [ -n "$v" ]; then export HF_TOKEN="$v"; fi
unset v
if [ -z "${HF_TOKEN:-}" ]; then echo "DRIVE_FAIL: no HF_TOKEN"; exit 2; fi

# Zyklus-2-Parameter (CYCLE_*) als -e Env an den Runner durchreichen
ENV_ARGS=()
for v in CYCLE_N CYCLE_K CYCLE_STEPS CYCLE_SAVE CYCLE_LR CYCLE_OUT CYCLE_RECIPE; do
  if [ -n "${!v:-}" ]; then ENV_ARGS+=(--env "$v=${!v}"); fi
done
JOB_NAME="ft-mistralrtx-${STAGE}-20261207"
if [ -n "${CYCLE_OUT:-}" ]; then JOB_NAME="ft-mistralrtx-c2-${STAGE}-20261208"; fi
OUT=$(python3 hf_jobs_runner.py --stage "$STAGE" --submit --name "$JOB_NAME" \
      ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} 2>&1 | tee /tmp/drive_${STAGE}_submit.log | tail -5)
echo "$OUT"
JOB_ID=$(echo "$OUT" | grep -oE 'JOB_ID=[0-9a-f]+' | head -1 | cut -d= -f2)
if [ -z "$JOB_ID" ]; then
  JOB_ID=$(grep -oE '\b[0-9a-f]{24}\b' /tmp/drive_${STAGE}_submit.log | head -1)
fi
echo "DRIVE_STAGE=$STAGE JOB_ID=$JOB_ID"
if [ -z "$JOB_ID" ]; then echo "DRIVE_FAIL: no job id parsed"; exit 2; fi

T0=$(date +%s)
LAST=""
while :; do
  sleep 45
  INFO=$($HF jobs inspect "$JOB_ID" --format json 2>/dev/null || echo '{}')
  ST=$(echo "$INFO" | python3 -c "
import json,sys
d=json.load(sys.stdin)
j=d[0] if isinstance(d,list) else d
st=j.get('status',{})
print(st.get('stage','?') if isinstance(st,dict) else st)" 2>/dev/null || echo '?')
  [ "$ST" != "$LAST" ] && { echo "$(date -u +%FT%TZ) status=$ST"; LAST="$ST"; }
  case "$ST" in
    COMPLETED|FAILED|CANCELLED|TIMEOUT|ERROR) break;;
  esac
  NOW=$(date +%s); [ $((NOW-T0)) -ge "$MAXW" ] && { echo "DRIVE_TIMEOUT after ${MAXW}s (status=$ST)"; break; }
done

echo "TERMINAL status=$ST"
$HF jobs logs "$JOB_ID" > "hfjob-${STAGE}-${JOB_ID}.log" 2>/dev/null || true
echo "--- markers:"
grep -aE "SUMMARY_BEGIN|SWEEP_BEGIN|EVAL_SUMMARY_BEGIN|SMOKE_RC|TRAIN_RC|MERGE_RC|PREFETCH OK|DRIVE|RUNNER_RC|accuracy|mean_reward|overlap|ship_go|GAIN|Error|error|Traceback|exit" "hfjob-${STAGE}-${JOB_ID}.log" 2>/dev/null | tail -40
python3 hf_jobs_runner.py --stage "$STAGE" --inspect "$JOB_ID" 2>&1 | tail -8
case "$ST" in
  COMPLETED) echo "DRIVE_OK stage=$STAGE job=$JOB_ID"; exit 0;;
  *) echo "DRIVE_FAIL stage=$STAGE job=$JOB_ID status=$ST"; exit 1;;
esac
