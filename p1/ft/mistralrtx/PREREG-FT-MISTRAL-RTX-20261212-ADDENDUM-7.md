# PREREG-FT-MISTRAL-RTX-20261212-ROBUSTNESS-EVAL-DRAFT — Robustness-Eval 12.12. vormittag (ENTWURF, evidence-only)

**Status:** ENTWURF, geschrieben 2026-12-11 ~20:30 CET (Session "Agent Trajectories-Supplement 11.12."). **Diese Session startet KEINEN HF-Job, KEINEN Push, KEINEN Upload** — nur diese Datei (+ sha256-Sidecar). Vor dem echten Run am 12.12. vormittag muss diese Datei vom Run-Session als `PREREG-FT-MISTRAL-RTX-20261212-ADDENDUM-7.md` + `.sha256`-Sidecar nach `p1/ft/mistralrtx/` kopiert werden (der Runner verifiziert ALLE `PREREG*.md` in `p1/ft/mistralrtx/` per Glob gegen ihre Sidecars — ein File nur in `~/halo-research/reviews/` wird NICHT gegriffen).
**Stand:** Worktree `~/halo-work/wt-mistral-rtx`, public Branch `ft-mistral-rtx6000pro` @ **`61657596`** (Ship-SHA, last-commit-wins): base 0.046 → tuned **0.547** (+50.1 pp, 11.8913×), held-out test n=1000 (seeds 820000..820999), 3 Seeds greedy keyless, overlap 0, ship_go=true, final_review=true. cum **$32.6592** (`p1/ft/mistralrtx/cost_log.jsonl`), Guard $48 / Cap $50 (`hf_jobs_runner.py:60-61`).
**Ziel dieses Runs:** Robustness-Evidence für den gepushten Ship-Wert — **evidence-only**. Kein Push, keine Änderung an `result.json` / `competition/submission.yaml` / `SUBMISSION.md`. **`finetune.eval_command` bleibt BYTE-IDENTISCH UNVERÄNDERT** (Judges rerunnen genau diesen Befehl; Swap-Regel greift hier nicht, es gibt keinen Swap).

---

## 1. Exakter Run (pre-registered)

1× HF Jobs `rtx-pro-6000` ($2.75/h), Image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, sdpa, 1 GPU, Stage `eval` (Runner `:80`), keyless:

1. `python p1/ft/mistralrtx/eval_task.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 --tuned bemlerlabs/halo-ft-mistralrtx-ministral8b --seeds 5 --split test --n 2000 --out-dir eval-results-robust-test`
   - CLI-Argumente: `eval_task.py:152-166` (`--seeds` default 3, `--n` 0=full, `--split test|test2|dev`); Split-Logik: `task_gen.py:287` — test = `seeds range(820000, 820000+n)` → bei `--n 2000`: **820000..821999** = 1000 bekannte Items (820000..820999, exakt das SHIP-Set) + **1000 FRISCHE Items 821000..821999** (held-out v1 Fault-Klassen, nie im SHIP-Eval, nie in train 800000..803999 / dev 810000.. / test2 830000.. → overlap 0 by construction; sha256-Overlap-Assert im eval bleibt grün).
   - 5 Seeds, greedy temp 0.0, keyless, transformers+sdpa, batch 24, max_tokens 512 — identische Eval-Mechanik wie `eval_command`.
2. `python p1/ft/mistralrtx/eval_task.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 --tuned bemlerlabs/halo-ft-mistralrtx-ministral8b --seeds 3 --split test2 --n 1000 --out-dir eval-results-robust-test2`
   - test2 = seeds 830000..830999 (held-out v2, `task_gen.py:288-289`), 3 Seeds greedy keyless.

**Manifest-Referenz (UNVERÄNDERT, byte-identisch):** `finetune.eval_command` = `python p1/ft/mistralrtx/eval_task.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 --tuned bemlerlabs/halo-ft-mistralrtx-ministral8b --seeds 3 --split test --n 1000 --out-dir eval-results` (`competition/submission.yaml` §5; `run.command` analog). Der Robustness-Run nutzt nur andere `--seeds/--n/--split`-Werte, das Kommando-Template bleibt.

## 2. Kosten / Zeit (pre-stated)

- `minutes: 10` im Manifest ≈ $0.45 pro base+tuned-Paar bei 3 Seeds n=1000 → 5 Seeds n=2000 ≈ 2,5× Items ≈ ~$1,0–1,2 + test2 3 Seeds n=1000 ≈ ~$0,45 → **gesamt ≈ $1–1,5**, GPU-Zeit **~20–30 min**.
- cum $32.6592 + ~$1,5 ≈ **$34,2 < Guard $48 < Cap $50** — Budget-Guard feuert nicht.

## 3. Preconditions (alle müssen erfüllt sein, sonst NO-GO)

1. **ADDENDUM-7 signed:** GPU-Guard 11.12. 17:00 CET → **12.12. 12:00 CET**; Runner-Konstante `NO_GPU_AFTER` (`hf_jobs_runner.py:64`, aktuell 1796986800 = 11.12. 12:00 CET) lokal auf 12.12. 12:00 CET (= 11:00 UTC = 1797063600) patchen — Commit erst beim Korrektur-Push.
2. Diese Datei als `PREREG-FT-MISTRAL-RTX-20261212-ADDENDUM-7.md` + `.sha256` nach `p1/ft/mistralrtx/` kopieren; `sha256sum`-Verify aller PREREG-Sidecars grün.
3. rtx-pro-6000-Queue bei Submit ≤ 15 min Wartezeit.
4. Pre-Run-Gates grün: Kit-Gate rc=0 (`~/halo-work/kit_gate.sh`), Key-Scan 0 (Counts only), Manifest parst + Key-Set == Template, `p1/ft/mistralrtx/result.json == manifest result`, HF-Repos public HTTP 200.
5. Push-Stop 12.12. 22:30 CET und harter Cutoff 14.12. 07:59 CET unverändert — dieser Run braucht keinen Push.

## 4. Auswertung / Evidence-only-Verbleib (pre-stated)

- Ergebnis-JSONs (`eval-results-robust-test*/summary.json` + per-seed) werden **nicht** in den Manifest gespiegelt. Ablage: (a) **HF evidence-pack** `bemlerlabs/halo-ft-hf-evidence-pack` unter `robustness-20261212/` (HF-Upload erlaubt bis 12.12. 22:30 CET, keyless HTTP 200 verifizieren), (b) **Lovable-Writeup page-side** (`https://screenshot-to-scene-3931.lovable.app`, keyless edit, kein Push), (c) Report `reviews/C-EVAL-ROBUSTNESS-2026-12-12.md`.
- **Kein git push für diesen Run.** Ein Korrektur-Push (12.12., nur mit GO, ≤ 22:30 CET) servirert nur Doku (Guard-Text-Patch `patches/2026-12-12-korrektur-push/0001-submission-yaml-115-guardtext.patch`, sha256 3cf2a7d9…) + ggf. Report/Trajectories-URL — nie eine eval_command-Änderung.
- Annahme-Kriterien: mean(tuned) über 5 Seeds n=2000 konsistent mit 0.547 (±Seed-Rauschen); per-seed-Werte werden berichtet. **Falls die frischen Items 821000..821999 deutlich abweichen (Overfit-Signal), wird das ehrlich im Writeup + Report disclosed** — der Ship-Wert 0.547 (n=1000, 3 Seeds, eval_command) bleibt davon unberührt, weil Judges genau jenen Befehl rerunnen.
- Overlap-Assert: train 800000..803999 ∩ test 820000..821999 = ∅; eval loggt `overlap_with_train: 0`.

## 5. Aborts

- Runner exit 3 (cum ≥ Guard) oder TIME-GUARD → kein Submit, Run entfällt.
- 2× ERROR im Job → ABORT, Kosten geloggt (cost_log.jsonl), kein Retry ohne neues ADDENDUM.
- Key-Scan nach dem Run über alle neuen Artefakte: counts only, 0 erwartet.

## 6. Key-Scan (diese Datei)

Pattern-Set wie `gate_checks.py` / `key_scan_staged.sh` über diese Datei: **pattern_hits 0, value_hits 0** (Counts only; Keychain-Werte nur Subshell, nie geprintet). 40-hex-Strings in dieser Datei sind ausschließlich Commit-SHAs (61657596, db5cca3f…) und Runner-Konstanten.

---

*Entwurf 2026-12-11 ~20:30 CET, Session "Agent Trajectories-Supplement 11.12." (f28e20e3). Report-only: kein HF-Job, kein Push, kein Upload. Vor dem Run 12.12. vormittag: Kopie als `PREREG-FT-MISTRAL-RTX-20261212-ADDENDUM-7.md` + Sidecar nach `p1/ft/mistralrtx/`, `NO_GPU_AFTER` patchen, Gates grün. sha256 siehe Sidecar `PREREG-FT-MISTRAL-RTX-20261212-ROBUSTNESS-EVAL-DRAFT.sha256`. Key-Scan: 0 Treffer (Counts only).*
