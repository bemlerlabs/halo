#!/usr/bin/env python3
"""HF-Upload-Skript fuer den ft-mistral-rtx Track — in dieser Session NUR
--dry-run (HART-REGEL: KEIN HF-Upload --go). --go existiert nur fuer die
Haupt-Session nach Gates + Ship-GO.

  python3 upload_hf_mistralrtx.py --dry-run          # druckt den Plan, laedt nichts hoch
  python3 upload_hf_mistralrtx.py --go               # nur Haupt-Session nach GO

Upload-Ziele (HF hub, bemlerlabs): merged best ckpt -> bemlerlabs/halo-ft-mistralrtx-ministral8b,
train dataset jsonl -> bemlerlabs/halo-ft-mistralrtx-data. Token nur aus Env
(HF_TOKEN via job secret / keychain subshell), nie gedruckt/geloggt.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_GLOB = "/outputs/ft-mistralrtx/merged/checkpoint-*"
DATA = "/outputs/ft-mistralrtx/data/ft_mistralrtx_offline_grpo.jsonl"
MODEL_REPO = "bemlerlabs/halo-ft-mistralrtx-ministral8b"
DATA_REPO = "bemlerlabs/halo-ft-mistralrtx-data"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--go", action="store_true")
    args = ap.parse_args()
    if args.go and args.dry_run:
        print("--dry-run und --go widerspruechlich", file=sys.stderr)
        return 2
    if not args.go and not args.dry_run:
        args.dry_run = True  # default in dieser Session: dry-run only
    plan = {
        "mode": "dry-run" if args.dry_run else "GO (nur Haupt-Session nach Ship-GO)",
        "model_repo": MODEL_REPO,
        "data_repo": DATA_REPO,
        "ckpt_glob": CKPT_GLOB,
        "data": DATA,
        "token_source": "env HF_TOKEN (job secret / keychain subshell) — wird nie gedruckt",
        "steps_if_go": [
            f"hf upload {MODEL_REPO} <best merged ckpt> --repo-type model",
            f"hf upload {DATA_REPO} {DATA} ft_mistralrtx_offline_grpo.jsonl --repo-type dataset",
        ],
    }
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        print("DRY-RUN: nichts hochgeladen (HART-REGEL dieser Session).")
        return 0
    # --go: nur nach explizitem Ship-GO der Haupt-Session
    if not os.environ.get("HF_TOKEN"):
        print("HF_TOKEN fehlt — Upload abgebrochen", file=sys.stderr)
        return 2
    print("GO-Modus ist der Haupt-Session vorbehalten — hier verweigert.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
