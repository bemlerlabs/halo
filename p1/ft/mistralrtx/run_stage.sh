#!/usr/bin/env bash
# run_stage.sh <stage> [--submit] — HF-Jobs-Runner dieses Tracks.
# Default: DRY-RUN (resolved config, nichts submitted) — HART-REGEL dieser Session:
# KEIN Push, KEIN HF-Upload --go. --submit nur in der Run-Session nach PREREG-
# Verifikation (macht hf_jobs_runner.py selbst) und nie nach 11.12. 12:00 CET fuer
# GPU-Stages; Budget-Guard $14.50 / Cap $15.00 greift im Runner.
set -u
cd "$(dirname "$0")"
exec python3 hf_jobs_runner.py --stage "$@"
