# PREREG-FT-MISTRAL-RTX-20261212-ADDENDUM-8 — Retry #1 der Robustness-Eval nach 1x ERROR (RevisionNotFound am tuned hub repo)

**Status:** FINAL, geschrieben 2026-12-12 ~10:58 CET, VOR dem Retry-Submit. **ADDENDUM-7 (sha256 e0ce59d1…) bleibt byte-identisch** — dieses ADDENDUM-8 ist das fuer den Retry noetige neue ADDENDUM (ADDENDUM-7 §5: kein Retry ohne neues ADDENDUM).

## 1. Was passierte (ERROR #1, job 6b1d16df83f78225c4a0c566, 742s, $0.5668, cum $33.226)

Stage `eval` lief korrekt an: `[eval] split=test n=2000 overlap_with_train_other_splits=0` (overlap-assert 0 gegen train 800000..803999 + dev + test2 gruen), baseline n=2000 5 Seeds fertig: **acc=0.043, per_seed=[0.043 x5] (greedy deterministisch), 729.2s**, per-item dump geschrieben. Dann Crash beim Laden des TUNED-Modells: `eval_task.py` reichte `--revision` (default = BASE-Pin `fb3313d27dd71163eb24636a1845883489b542f2`) an `snapshot_download` fuer `bemlerlabs/halo-ft-mistralrtx-ministral8b` weiter -> `RevisionNotFoundError 404`. Der Ship-Eval (posttrain) nutzte lokale ckpt-Dirs (kein snapshot_download), daher fiel der Bug dort nicht auf.

## 2. Fix (minimal, additiv; eval_command im Manifest BLEIBT byte-identisch)

`eval_task.py`: `eval_model(..., use_base_rev=True)`; baseline laedt weiterhin den gepinnten BASE-Rev, das tuned hub repo wird von seiner default branch geladen (`revision=None`). Lokale Dir-args sind unveraendert. Damit ist auch der Judges-Rerun von `finetune.eval_command` (hub-id --tuned) wieder bugfrei. Keine Aenderung an Grading, Splits, Seeds, Manifest.

## 3. Retry (identisch zu ADDENDUM-7 §1, nur mit Fix)

1x HF Jobs rtx-pro-6000, image halo:blackwell-1.3.0, Stage `eval` (Runner), keyless, `--seeds 5 --split test --n 2000` (+ `--train-n 4000` overlap-assert) und `--seeds 3 --split test2 --n 1000`, out-dirs -> Bucket + HF evidence-pack `robustness-20261212/` (erlaubt bis 12.12. 22:30 CET). Submit VOR 12.12. 12:00 CET (NO_GPU_AFTER=1797073200, ADDENDUM-7 §3.1); GPU-Lauf darf darueber hinauslaufen (Guard ist Submit-time).

## 4. Aborts (unveraendert aus ADDENDUM-7 §5)

- 2. ERROR im Retry-Job -> ABORT, Kosten geloggt, kein weiterer Retry ohne ADDENDUM-9.
- Runner exit 3 (cum >= Guard $48) oder TIME-GUARD -> kein Submit.
- Key-Scan nach dem Run ueber alle neuen Artefakte: counts only, 0 erwartet.

## 5. Auswertung (unveraendert)

Ergebnis-JSONs + per-item dumps -> evidence-pack `robustness-20261212/` + Report `~/halo-research/reviews/C-ROBUSTNESS-DOCFIX-20261212.md`. Kein git push fuer die Eval allein. Ship-Wert 0.547 (n=1000, 3 Seeds, eval_command) bleibt unangetastet.

---
*ADDENDUM-8, 2026-12-12 ~10:58 CET, Exec-Agent C-Robust-DocFix. sha256 siehe Sidecar. Key-Scan: 0 Treffer (Counts only).*
