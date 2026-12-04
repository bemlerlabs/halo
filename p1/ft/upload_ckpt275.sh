#!/usr/bin/env bash
# upload_ckpt275.sh — Hugging Face upload of the ft-hf freeze checkpoint (checkpoint-275)
# from the Modal volume into the public model repo bemlerlabs/halo-ft-hf-qwen3-4b.
#
# NUR AUSFUEHREN BEI FREEZE (09.12.) + EXPLIZITEM USER-GO, und nur VOR Cutoff
# (10.12. 23:59 CET). HF-Aenderungen nach dem Cutoff sind verboten.
#
# Usage:
#   ./p1/ft/upload_ckpt275.sh --dry-run     # nur Plan + Datei-Liste ausgeben, kein Upload
#   ./p1/ft/upload_ckpt275.sh               # echter Upload (erfordert User-GO)
#
# Token kommt NUR aus dem macOS Keychain (Subshell; der Wert wird nie geprintet,
# geloggt oder in eine Datei geschrieben):
#   security find-generic-password -s halo/hf-token -w
# Alternativ kann HF_TOKEN bereits im Env stehen (z. B. aus halo-secrets.sh get hf-token).
set -euo pipefail

SRC="/mnt/halo/ft/checkpoints/ft-hf-qwen3-4b-v3/checkpoint-275"
REPO="bemlerlabs/halo-ft-hf-qwen3-4b"
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

echo "== upload_ckpt275.sh (dry_run=$DRY_RUN)"
echo "   Quelle : $SRC"
echo "   Ziel   : https://huggingface.co/$REPO (repo_type=model, public)"

if [ ! -d "$SRC" ]; then
  echo "FEHLER: Checkpoint-Verzeichnis nicht gefunden: $SRC" >&2
  echo "(Modal-Volume halo-runs muss gemountet sein: modal volume mount halo-runs /mnt/halo)" >&2
  exit 1
fi

echo "-- Dateien im Checkpoint:"
ls -la "$SRC" | sed 's/^/   /'
TOTAL=$(du -sh "$SRC" | cut -f1)
echo "   Gesamtgroesse: $TOTAL"

if [ "$DRY_RUN" = "1" ]; then
  echo "== DRY-RUN: kein Token abgefragt, kein Upload. Ausfuehrung nur bei Freeze + User-GO vor Cutoff."
  exit 0
fi

# Token NUR aus dem Keychain, Wert nie ausgeben:
if [ -z "${HF_TOKEN:-}" ]; then
  HF_TOKEN="$(security find-generic-password -s halo/hf-token -w 2>/dev/null || true)"
fi
if [ -z "${HF_TOKEN:-}" ]; then
  echo "FEHLER: kein HF_TOKEN im Env und keiner im Keychain (halo/hf-token). Abbruch." >&2
  exit 1
fi
export HF_TOKEN
unset HF_TOKEN_DISPLAY 2>/dev/null || true

python3 - "$SRC" "$REPO" <<'PYEOF'
import os, sys, json, time
from huggingface_hub import HfApi

src, repo = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"].strip())

# alten Repo-SHA notieren (vor dem Upload), dann Checkpoint hochladen:
info = api.repo_info(repo, repo_type="model")
old_sha = info.sha
api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
api.upload_folder(folder_path=src, repo_id=repo, repo_type="model", path_in_repo="")
new_sha = api.repo_info(repo, repo_type="model").sha
print(json.dumps({
    "repo": f"https://huggingface.co/{repo}",
    "old_sha": old_sha,
    "new_sha": new_sha,
    "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "token_used": True,
}, indent=2))
PYEOF
