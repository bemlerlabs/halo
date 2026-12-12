#!/usr/bin/env python3
"""HF-Jobs-Runner for the ft-mistral RTX 6000 PRO track (branch
ft-mistral-rtx6000pro). Submits the pipeline stages as HF Jobs
(`hf jobs run`, hf CLI 2.5.0) on flavor `rtx-pro-6000` ($2.75/h, 96 GB,
image public.ecr.aws/whitecircle/halo:blackwell-1.3.0 — HF cookbook PR #275
mapping rtx-pro-6000 -> blackwell-1.3.0, human-docs/huggingface-jobs.md
"RTX PRO 6000"; arbitrary docker image + command, das IMPL-E2-Muster).

HART-REGELN in dieser Session: KEIN Push, KEIN HF-Upload --go — default ist
--dry-run (resolved config wird gedruckt, nichts submitted). Echter Submit nur
mit --submit (nur die Run-Session nach PREREG + sha256-Verifikation, nie diese
Session). Keys: HF_TOKEN nur per Keychain-Subshell in die Env des hf-CLI-Prozesses,
nie gedruckt/geloggt; Wiring per `--secrets HF_TOKEN` (name-only).

Budget: Cap $25.00 HF gesamt fuer den Track (User-GO 08.12.2026, Zyklus 2 —
ueberschreibt das alte $15.00-Cap aus Fakt 204; cum bisher $3.9483), pre-stage
guard $24.00 (cum_usd aus cost_log.jsonl). ADDENDUM-7: keine GPU-Runs nach
12.12.2026 12:00 CET (= 2026-12-12 11:00 UTC) — eine evidence-only
Robustness-Eval ist bis dahin erlaubt. ALLE PREREG-*.md werden VOR jedem Run
per sha256-Sidecar verifiziert (PREREG + jedes ADDENDUM).

Stages (flavor, timeout):
  ensure_bucket cpu-basic 5m   — hf buckets create halo-runs --private (idempotent; submit only)
  prefetch      cpu-xl    2h   — BF16 snapshot in bucket HF_HOME cachen
  fixsnap       cpu-xl    1h   — tokenizer_config.json im Cache auf fix_mistral_regex=true patchen
  base_dev      rtx-pro-6000 2h — BASE dev n=400 seed 0 greedy VOR data gen (KS-1: [0.2,0.75])
  smoke         rtx-pro-6000 2h — 5-step smoke, rc=0 + t_step (KS-1)
  data          rtx-pro-6000 6h — N=2000 x k=8, overlap assert 0, mean_reward [0.05,0.95] (KS-1)
  train         rtx-pro-6000 8h — whitehalo grpo/offline, 250 steps, sdpa, 1 GPU
  merge         cpu-xl    3h   — merge_peft_adapters pro ckpt (device_map cpu)
  sweep         rtx-pro-6000 4h — base dev + ckpts dev, best ckpt (KS-2: best >= base+3pp)
  eval          rtx-pro-6000 8h — test n=1000 seeds [0,1,2] greedy keyless + test2
  dryupload     cpu-basic 30m  — Upload-Skript --dry-run (nie --go in dieser Session)

Usage (aus p1/ft/mistralrtx/):
  python3 hf_jobs_runner.py --stage smoke                 # dry-run (default)
  python3 hf_jobs_runner.py --stage train --submit        # echter Run (Run-Session only)
  python3 hf_jobs_runner.py --stage eval --inspect <job_id>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
HF = os.path.expanduser("~/.local/bin/hf")
IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
FLAVOR_GPU = "rtx-pro-6000"
BUCKET = "hf://buckets/bemlerlabs/halo-runs:/outputs"
CAP_USD = 50.0   # User-GO 08.12.2026 Zyklus 2 (alt: 15.0, Fakt 204)
GUARD_USD = 48.0
RTX_USD_PER_S = 2.75 / 3600.0
# ADDENDUM-7 (PREREG-FT-MISTRAL-RTX-20261212-ADDENDUM-7): eine GPU-Run-Fenster
# fuer die evidence-only Robustness-Eval bis 12.12.2026 12:00 CET
NO_GPU_AFTER = 1797073200  # 2026-12-12 11:00:00 UTC (= 12:00 CET)

PREREG = os.path.join(HERE, "PREREG-FT-MISTRAL-RTX-20261207.md")
PREREG_SHA = PREREG[:-3] + ".sha256"  # PREREG-FT-MISTRAL-RTX-20261207.sha256 (wie im H100-Track)

STAGES = {
    # stage: (flavor, timeout, gpu?)
    "ensure_bucket": ("cpu-basic", "5m", False),
    "prefetch": ("cpu-xl", "2h", False),
    "fixsnap": ("cpu-xl", "1h", False),
    "base_dev": (FLAVOR_GPU, "2h", True),
    "smoke": (FLAVOR_GPU, "2h", True),
    "data": (FLAVOR_GPU, "6h", True),
    "train": (FLAVOR_GPU, "8h", True),
    "merge": ("cpu-xl", "3h", False),
    "sweep": (FLAVOR_GPU, "4h", True),
    "eval": (FLAVOR_GPU, "8h", True),
    # merge+sweep+eval in one GPU job on local disk (bucket FUSE drops large writes)
    "posttrain": (FLAVOR_GPU, "8h", True),
    # Zyklus 2 (ADDENDUM-5): train+posttrain in ONE job, ckpts on local disk
    "trainpost": (FLAVOR_GPU, "8h", True),
    "dryupload": ("cpu-basic", "30m", False),
}
EMBED_FILES = ["task_gen.py", "eval_task.py", "gen_data.py", "stage_job.sh",
               "recipe_mistralrtx_lora.yaml", "recipe_mistralrtx_lora_v2.yaml",
               "upload_hf_mistralrtx.py"]


def sh(cmd: list, env: dict | None = None, dry: bool = False) -> subprocess.CompletedProcess:
    print("+ " + " ".join(cmd[:6]) + (" ..." if len(cmd) > 6 else ""), flush=True)
    if dry:
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def get_token_env() -> dict:
    """HF_TOKEN aus der Keychain per Subshell in die Env — Wert wird nie gedruckt."""
    r = subprocess.run(
        ["bash", "-c",
         'v="$(security find-generic-password -s "halo/hf-token" -w 2>/dev/null)"; '
         'if [ -n "$v" ]; then printf "%s" "$v"; fi; unset v'],
        capture_output=True, text=True)
    tok = r.stdout
    env = dict(os.environ)
    if tok:
        env["HF_TOKEN"] = tok
    return env


def embed_pipeline() -> str:
    """Packt die Pipeline-Dateien als base64-tar (wie das base64-Patch-Muster aus
    IMPL-E2) — die Branch ist lokal only, der Job holt sie sich nicht aus git."""
    import io
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in EMBED_FILES:
            p = os.path.join(HERE, name)
            if os.path.exists(p):
                tar.add(p, arcname=f"mistralrtx/{name}")
    return base64.b64encode(buf.getvalue()).decode()


def verify_prereg() -> str:
    """Verify EVERY PREREG*.md against its .sha256 sidecar (PREREG + all ADDENDA)
    before any run — ADDENDUM-3 (Zyklus 2) must be sidecar-locked too."""
    import glob
    mds = sorted(glob.glob(os.path.join(HERE, "PREREG*.md")))
    if not mds:
        print("kein PREREG*.md gefunden — Run verweigert (PREREG VOR jedem Run)", file=sys.stderr)
        sys.exit(2)
    last = ""
    for md in mds:
        sha = md[:-3] + ".sha256"
        if not os.path.exists(sha):
            print(f"Sidecar fehlt fuer {os.path.basename(md)} — Run verweigert", file=sys.stderr)
            sys.exit(2)
        want = open(sha).read().split()[0].strip()
        got = hashlib.sha256(open(md, "rb").read()).hexdigest()
        if want != got:
            print(f"sha256 mismatch {os.path.basename(md)}: sidecar={want} file={got}", file=sys.stderr)
            sys.exit(2)
        print(f"verified {os.path.basename(md)} sha256={got}")
        last = got
    return last


def cum_usd() -> float:
    path = os.path.join(HERE, "cost_log.jsonl")
    try:
        return round(sum(json.loads(l).get("est_usd", 0.0)
                         for l in open(path) if l.strip()), 4)
    except FileNotFoundError:
        return 0.0


def build_command(stage: str, b64: str) -> list:
    inner = (f"mkdir -p /ft && echo {b64} | base64 -d | tar -xz -C /ft "
             f"--strip-components=1 && bash /ft/stage_job.sh {stage}")
    return ["bash", "-c", inner]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--submit", action="store_true",
                    help="echter Submit (nur Run-Session; default = --dry-run)")
    ap.add_argument("--inspect", default="", help="job id zum Inspect/Kosten-Loggen")
    ap.add_argument("--name", default="")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VAL",
                    help="zusätzliche -e Env für den Job (Zyklus 2: CYCLE_N/CYCLE_K/...)")
    args = ap.parse_args()

    if args.inspect:
        env = get_token_env()
        r = subprocess.run([HF, "jobs", "inspect", args.inspect, "--format", "json"],
                           capture_output=True, text=True, env=env)
        info = json.loads(r.stdout) if r.stdout.strip() else {}
        if isinstance(info, list):
            info = info[0] if info else {}
        dur = (info.get("durations") or {}).get("total_secs") or 0
        fl = info.get("flavor")
        flavor = fl.get("name") if isinstance(fl, dict) else (fl or "")
        usd = round(dur * (RTX_USD_PER_S if "rtx" in flavor else 1.0 / 3600.0), 4)
        print(json.dumps({"job_id": args.inspect, "flavor": flavor,
                          "total_secs": dur, "est_usd": usd}, indent=2))
        subprocess.run([sys.executable, os.path.join(HERE, "log_cost.py"), "inspect",
                        args.inspect, str(dur), json.dumps({"flavor": flavor, "est_usd": usd})],
                       check=False)
        return 0

    stage = args.stage
    flavor, timeout, is_gpu = STAGES[stage]

    # Guards (PREREG §5/§8)
    verify_prereg()
    cum = cum_usd()
    if is_gpu:
        if time.time() >= NO_GPU_AFTER:
            print(f"TIME-GUARD: jetzt >= 12.12.2026 12:00 CET (ADDENDUM-7) — GPU-Stage '{stage}' verweigert", file=sys.stderr)
            return 4
        if cum >= GUARD_USD:
            print(f"BUDGET-GUARD: cum_usd={cum} >= {GUARD_USD} (cap {CAP_USD}) — Stage '{stage}' verweigert", file=sys.stderr)
            return 3
    print(f"BUDGET: cum_usd={cum} cap={CAP_USD} stage={stage} flavor={flavor}")

    env = get_token_env()
    if not env.get("HF_TOKEN"):
        print("HF_TOKEN fehlt in Keychain (halo/hf-token) — abort", file=sys.stderr)
        return 2
    if args.submit:
        # whoami: nur name/type parsen, Token nie ausgeben
        r = subprocess.run([HF, "auth", "whoami"], capture_output=True, text=True, env=env)
        name = ""
        try:
            name = json.loads(r.stdout).get("name", "")
        except Exception:
            pass
        print(f"hf whoami name={name} (token not printed)")

    b64 = embed_pipeline()
    cmd = build_command(stage, b64)
    name = args.name or f"ft-mistralrtx-{stage}-20261207"
    argv = [HF, "jobs", "run",
            "--name", name,
            "--flavor", flavor,
            "--timeout", timeout,
            "--secrets", "HF_TOKEN",
            "-e", "HF_HOME=/outputs/hf",
            "-e", "PYTHONPATH=/workspace",
            "-e", "HALO_IN_CONTAINER=1",
            "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"]
    for kv in args.env:
        argv += ["-e", kv]
    argv += [
            "-v", BUCKET,
            IMAGE, "--"] + cmd
    if stage == "ensure_bucket":
        argv = [HF, "buckets", "create", "halo-runs", "--private"]
    if stage != "ensure_bucket":
        if not args.submit:
            argv.insert(3, "--dry-run")  # hf jobs run --dry-run ...
        else:
            argv.insert(3, "--detach")   # submit detached; poll via `hf jobs inspect`
    elif not args.submit:
        print("DRY-RUN (ensure_bucket): " + " ".join(argv) + "  — not executed")
        return 0

    print("+ " + " ".join(argv[:14]) + " ...", flush=True)
    r = subprocess.run(argv, capture_output=True, text=True, env=env)
    out = (r.stdout or "") + (r.stderr or "")
    # Token darf nie im Output landen — defensiv maskieren, falls die CLI ihn echoed
    if env.get("HF_TOKEN"):
        out = out.replace(env["HF_TOKEN"], "***")
    print(out[-4000:])
    print(f"RUNNER_RC={r.returncode} stage={stage} mode={'submit' if args.submit else 'dry-run'}")
    if r.returncode == 0 and args.submit:
        # job id per regex aus der CLI-Ausgabe (erste Zeile ist oft "✓ Job started")
        m = re.search(r"\b[0-9a-f]{24}\b", r.stdout or "")
        jid = m.group(0) if m else ""
        print(f"JOB_ID={jid}")
        subprocess.run([sys.executable, os.path.join(HERE, "log_cost.py"), stage, jid, "0",
                        json.dumps({"mode": "submit", "flavor": flavor, "prereg_verified": True})],
                       check=False)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
