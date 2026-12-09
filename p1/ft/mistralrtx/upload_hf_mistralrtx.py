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
CKPT_GLOB = os.environ.get("CKPT_GLOB", "/outputs/ft-mistralrtx/merged/checkpoint-*")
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
    if os.environ.get("ALLOW_UPLOAD_GO") != "1":
        print("GO-Modus nur Haupt-Session (ALLOW_UPLOAD_GO=1) — verweigert.", file=sys.stderr)
        return 2
    import glob as _glob
    from huggingface_hub import HfApi
    best = os.environ.get("BEST_CKPT")
    if not best:
        sw = json.load(open("/tmp/eval/sweep/sweep.json"))
        best = sw["best"]["ckpt"]
    src = f"/tmp/merged/{best}"
    print(f"UPLOAD best ckpt {best} from {src}")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=MODEL_REPO, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(folder_path=src, repo_id=MODEL_REPO, repo_type="model",
                      commit_message=f"ft-mistral-rtx ship ckpt {best} (repro trainpost, ADDENDUM-6)")
    api.create_repo(repo_id=DATA_REPO, repo_type="dataset", private=False, exist_ok=True)
    api.upload_file(path_or_fileobj=DATA, path_in_repo="ft_mistralrtx_offline_grpo.jsonl",
                    repo_id=DATA_REPO, repo_type="dataset", commit_message="train data")
    print("UPLOAD_DONE", MODEL_REPO, DATA_REPO)
    return 0


if __name__ == "__main__":
    sys.exit(main())
