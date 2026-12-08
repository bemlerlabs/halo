#!/usr/bin/env python3
"""Append one HF-Jobs entry to cost_log.jsonl (track ft-mistral-rtx).
Usage: python3 log_cost.py <stage> <job_id> <wall_or_total_s> [extra_json]
Cost model: total_secs * $2.75/3600 for rtx-pro-6000 jobs, $1.00/3600 for cpu-xl
(per-second billing, `hf jobs inspect` durations.total_secs; flavor prices from
`hf jobs hardware` 2026-12-07). Budget cap for this track: $15.00, pre-stage
guard $24.00 (hf_jobs_runner.py; User-GO 08.12.2026 Zyklus 2, Cap $25.00 gesamt).
"""
import json, sys, time

stage, job_id, secs = sys.argv[1], sys.argv[2], float(sys.argv[3])
extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
flavor = extra.get("flavor", "rtx-pro-6000" if stage not in
                   ("prefetch", "fixsnap", "merge", "ensure_bucket", "dryupload", "inspect") else "cpu")
USD_PER_S = 2.75 / 3600.0 if "rtx" in flavor else 1.00 / 3600.0
path = "cost_log.jsonl"
entries = []
try:
    with open(path) as f:
        entries = [json.loads(l) for l in f if l.strip()]
except FileNotFoundError:
    pass
cum = sum(e.get("est_usd", 0.0) for e in entries)
est = round(secs * USD_PER_S, 4)
entry = {
    "ts": time.time(),
    "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "track": "ft-mistral-rtx",
    "stage": stage,
    "job_id": job_id,
    "total_secs": round(secs, 1),
    "flavor": flavor,
    "est_usd": est,
    "cum_usd": round(cum + est, 4),
    "cap_usd": 25.0,
    "guard_usd": 24.0,
    **extra,
}
entries.append(entry)
with open(path, "w") as f:
    for e in entries:
        f.write(json.dumps(e) + "\n")
print(json.dumps(entry))
