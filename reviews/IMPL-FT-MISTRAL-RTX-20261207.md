# IMPL-FT-MISTRAL-RTX-20261207 — Plan C: ft-mistral Track auf RTX 6000 PRO (HF Jobs rtx-pro-6000) — 2026-12-07 (M0)

**Auftrag:** User-GO 07.12.2026 ~21:30 CET, Fakt 204 (Plan C) — ft-mistral 8B @ RTX 6000 PRO via HF Jobs, Cap ~$15 HF, weak-base Task-Design, PREREG+sha256 vor jedem Run, KS-1 08.12. 12:00 / KS-2 10.12. 12:00, keine GPU-Runs nach 11.12. 12:00 CET, Ship nur bei +1.0 pp UND gain ≥ 1.50× UND overlap 0 UND Gates grün, Push ≤ 12.12. 22:30 nur durch Haupt-Session.
**Rolle:** ft-Trainer. **Session-Scope (HART-REGELN): KEIN Push, KEIN HF-Upload --go (nur dry-run), Keys nie gedruckt (Keychain-Subshell `halo/hf-token`), Kit-Gate rc=0, Key-Scan vor jedem Commit.**

## 0. Ship-Entscheidung (M0)

- **Ship: NEIN (pre-eval).** M0 = PREREG + Setup + Gates. Noch kein GPU-Run (nur `hf jobs run --dry-run`, nichts submitted) → SHIP-Regel (PREREG §6) nicht erprüfbar → default NO-GO, `final_review: false`, Branch bleibt lokal, KEIN Push. Push-Entscheidung fällt allein auf dieser Branch (`ft-mistral-rtx6000pro`), 1 Branch / 1 Track; die H100-Branch `ft-mistral-ministral8b-grpo @ a8824eb3` bleibt lokal und unberührt.
- **Claim:** Offline GRPO (LoRA r64/a128, language_model q/k/v/o, lr 1e-6, 250 steps, N=2000×k=8, seed 42) auf `mistralai/Ministral-3-8B-Instruct-2512-BF16` hebt die held-out Accuracy des procedural hidden-test "wire-repair" (test n=1000, seeds 820000..820999, held-out v1) um ≥ +1.0 pp UND ≥ 1.50× (keyless, greedy, 3 Seeds) auf 1× RTX 6000 PRO — weak-base Design (base dev Ziel 0.3–0.6, gemessen VOR data gen).
- **SHA:** Branch `ft-mistral-rtx6000pro`, finaler lokaler Commit dieser Session: HEAD dieser Session = Commit mit Message `ft-mistral-rtx: M0 …` (siehe `git log -2`; base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`) (base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`). PREREG sha256: `eca39f72649ae26303b60a116aa159c73c58f94e75d239ec57b8a2d1fd5fe8ed` (Sidecar `p1/ft/mistralrtx/PREREG-FT-MISTRAL-RTX-20261207.sha256`).
- **Kosten:** **$0.00** (M0: nur dry-runs; `cost_log.jsonl` Eintrag `m0-dryrun` est_usd 0). Cap $15.00, Guard $14.50. HF-Gesamtbudget $150 + 150 Cr unberührt.
- **P(win vs Anandb71-Bar, RTX-6000-PRO-Bucket):** Anandb71: 0 → 0.9583 absolut (base-0). Wie Judges cross-task vergleichen, ist unklar (Fakt 204 §3). ehrliche Schätzung: **~15–25 %**. Begründung: bei absolutem Vergleich verlieren wir gegen 0.9583, solange tuned < 0.9583 (plausibel bei base 0.3–0.6 und +1.5–2× gain → tuned ~0.5–0.9); bei Ratio-Vergleich gewinnen wir mit ≥1.5× gegen deren undefinierte (base-0) Ratio. Unser pre-stated Ziel bleibt gain ≥ 1.5× via weak base.

## 1. Setup & Isolation (alles verifiziert)

- Worktree `~/halo-work/wt-mistral-rtx`, Branch `ft-mistral-rtx6000pro` ab `db5cca3f` (`git worktree add … -b … db5cca3f…`). Haupt-Checkout `~/halo-private` unberührt (weiterhin `ft-hf-qwen3-4b-grpo @ 8068ec03`); `ft-mistral-ministral8b-grpo @ a8824eb3` in `~/halo-work/wt-mistral` unberührt; alle anderen Branches unberührt. `git worktree list` verifiziert.
- Eigene Dateien nur: `p1/ft/mistralrtx/**`, `competition/submission.yaml`, `competition/SUBMISSION.md`, `reviews/IMPL-FT-MISTRAL-RTX-20261207.md`. Root `result.json` existiert auf db5cca3f nicht und bleibt unberührt; Track-Result liegt in `p1/ft/mistralrtx/result.json` (Gate 4 vergleicht diese == manifest.result; Spiegelung nach root `result.json` macht die Haupt-Session beim Push).
- `hf` CLI 2.5.0 (`~/.local/bin/hf`); `hf jobs hardware` verifiziert: **`rtx-pro-6000` = 1× RTX PRO 6000, 96 GB, 23 vCPU, 256 GB RAM, 475 GB, $0.0458/min = $2.75/h**. Keychain `halo/hf-token` vorhanden (nur Existenz/Länge geprüft, Wert nie gedruckt); `hf buckets list` = leer (Bucket `halo-runs` wird von Stage `ensure_bucket` im Submit-Modus angelegt).

## 2. PREREG (M0, vor jedem Run)

`p1/ft/mistralrtx/PREREG-FT-MISTRAL-RTX-20261207.md` + `.sha256` (`eca39f72…fe8ed`), geschrieben 2026-12-07 ~20:45 CET VOR jeglichem Run. Der Runner verifiziert den Sidecar vor jedem Submit (`verify_prereg`, exit 2 bei Mismatch) — dry-run heute: `PREREG verified sha256=eca39f72…`.

## 3. Pipeline (Port von p1/ft/mistral/, H100-Track — mit ADDENDUM-3-Rootcause von Anfang an)

| Datei | Inhalt |
|---|---|
| `task_gen.py` | NEUER procedural hidden-test "wire-repair" (eigene Domain/Seed-Familien 8xxxxx/9xxxxx, nicht die 5/6/7xxxxx des H100-Tracks): kanonischer 5-Feld-Wire-Record als EXAKTER no-space zero-gepaddeter Pipe-String; 5 train / 5 held-out-v1 (SHIP) / 3 held-out-v2 Fault-Klassen; sha256 je Item; `selftest` lokal grün (13 Klassen, disjointe Splits, strenger Grader, Determinismus) |
| `eval_task.py` | keyless eval_command (judge-rerunnable): test n=1000 seeds 820000..820999, 3 Seeds, greedy, transformers+**sdpa**, **fix_mistral_regex=True from the start**, overlap-assert 0, SHIP-Regel +1.0 pp / ≥1.50× |
| `gen_data.py` | data stage: N=2000 × k=8 vom BASE (transformers+sdpa, temp 1.0, cap 256, seed 42), Rewards = task_gen.grade, overlap-assert 0, mean_reward ∈ [0.05,0.95] |
| `recipe_mistralrtx_lora.yaml` | Port von recipe_mistral_lora_c2.yaml: **attn sdpa** (rules-gpu), 1 GPU, LoRA r64/a128 regex language_model q/k/v/o, lr 1e-6, max_steps 250, save_steps 25, N=2000, report_to [] |
| `stage_job.sh` | in-job stages: prefetch/fixsnap (Snapshot-Tokenizer-Patch fix_mistral_regex — ADDENDUM-3-Rootcause)/base_dev/smoke/data/train/merge/sweep/eval/dryupload |
| `hf_jobs_runner.py` | HF-Jobs-Runner (IMPL-E2-Muster): `hf jobs run`, flavor rtx-pro-6000, image `halo:blackwell-1.3.0` (cookbook PR #275), `--secrets HF_TOKEN` name-only, bucket volume `/outputs`, Pipeline als base64-tar im Command (Branch lokal only); **default --dry-run**, Guards: PREREG-sha256, Budget $14.50/$15.00, keine GPU-Stages nach 2026-12-11 11:00 UTC |
| `run_stage.sh`, `log_cost.py`, `cost_log.jsonl` | Stage-Wrapper + Kosten-Log (total_secs × $2.75/3600 GPU) |
| `upload_hf_mistralrtx.py` | Upload-Skript — in dieser Session nur `--dry-run` (HART-REGEL); `--go` verweigert |
| `gate_checks.py` | Gates: Kit rc=0, Key-Scan (Pattern + Keychain-Werte via Subshell, counts only), YAML parse + key-set == template + types + no quoted numbers + base_commit + partner_tracks==[] + hardware=="RTX 6000 PRO" + result.json==manifest + <10 MB |
| `result.json` | Track-Result (pre-eval: baseline/value null, ship_go false, prereg_sha256) == manifest.result |

## 4. HF-Jobs-Validierung (dry-run only, rc=0, nichts submitted)

Alle 10 Stages per `python3 hf_jobs_runner.py --stage <s>` (default dry-run) resolved grün: `base_dev`/`smoke`/`data`(6h)/`train`(8h)/`sweep`(4h)/`eval`(8h) auf **rtx-pro-6000**, `prefetch`/`fixsnap`/`merge` auf cpu-xl, `dryupload` auf cpu-basic; überall `--secrets HF_TOKEN` (im dry-run-Output maskiert `***`), `-v hf://buckets/bemlerlabs/halo-runs:/outputs`, env `HF_HOME=/outputs/hf`, `PYTHONPATH=/workspace`, `HALO_IN_CONTAINER=1`; "(dry run) Job not submitted." — RUNNER_RC=0 für alle. **Keine GPU-Runs in dieser Session** (M0; Runs nach KS-Plan ab 08.12.).

## 5. Constraints & Offenlegungen

- rules-gpu (supported-matrix.md:29): RTX PRO 6000 = cc 12.x → blackwell image, **sdpa only**, **kein EP**, **1 GPU**; upstream **"not validated"** — dokumentiert, unsere Messung ist die Evidenz.
- **partner_tracks: []** — HF Jobs ist reine Compute-Nutzung (nicht in der 7er-Allowlist, deklarationslos, Terms §3.2/Fakt 123); Offenlegung hier und im Writeup (Stages, Flavors, Kosten in cost_log.jsonl; heute nur dry-run).
- fix_mistral_regex=True von Anfang an kodifiziert (eval/gen + gepatchter Snapshot-Tokenizer fürs Training) — Rootcause ADDENDUM-3 des H100-Tracks.
- vLLM 0.32 hängt auf der mistral3-VLM-Arch (ADDENDUM-1 dort) → gen/eval via transformers+sdpa.
- Base-dev-first (Fakt 204 §3): Stage `base_dev` misst base dev n=400 seed 0 greedy VOR data gen; Ziel 0.3–0.6; KS-1-Gate [0.2, 0.75]; base > 0.7 → Task härter vor data gen.

## 6. Gates (lokal, heute)

- Kit-Gate: `bash ~/halo-work/kit_gate.sh ~/halo-work/wt-mistral-rtx` → siehe §8; `git diff --quiet db5cca3f -- scripts/benchmarks/reference/ tests/common/` rc=0.
- Key-Scan vor jedem Commit (Pattern-Set + Keychain-Exact-Values via Subshell, counts only): **0 Treffer** (§8).
- `python3 p1/ft/mistralrtx/gate_checks.py HEAD` → GATE_VERDICT GREEN (§8): Manifest key-set == template, hardware "RTX 6000 PRO" exakt, partner_tracks [], result.json == manifest, alle geänderten Dateien < 10 MB.
- `python3 p1/ft/mistralrtx/task_gen.py selftest` → OK.

## 7. Kill-Switches & Meilensteine (pre-stated, PREREG §5)

KS-1 08.12. 12:00 CET (smoke rc=0 auf rtx-pro-6000, data mean_reward plausibel, base dev ∈ [0.2,0.75], overlap 0) sonst ABORT · KS-2 10.12. 12:00 CET (dev best ≥ base +3 pp) sonst ABORT · keine GPU-Runs nach 11.12. 12:00 CET · M0 heute (PREREG) · M1 ≤ 08.12. 12:00 · M2 ≤ 09.12. 18:00 · M3 ≤ 10.12. 12:00 (KS-2) · M4 ≤ 11.12. 18:00 · M5 Push ≤ 12.12. 22:30 (Haupt-Session, Gates+GO).

## 8. Gate-Logs (2026-12-07 ~21:00 CET)

- `kit_gate.sh ~/halo-work/wt-mistral-rtx`: PASS 1–5, GATE GRÜN (base db5cca3f) — Details im Commit.
- Key-Scan (staged + `git show HEAD`, pattern + value): VALUE_HITS=0, pattern 0 → CLEAN.
- `gate_checks.py HEAD`: 1 Kit-Gate PASS · 2 Key-Scan PASS · 3a keys PASS · 3b types PASS · 3c quoted numbers PASS · 3d base_commit PASS · 3e partner_tracks [] PASS · 3f hardware "RTX 6000 PRO" PASS · 4 result.json==manifest PASS · 5 sizes PASS → **GATE_VERDICT: GREEN**.

## 9. Guardrails eingehalten

Kein Push (`git ls-remote` unberührt; Branch lokal), kein HF-Upload (nur --dry-run; Upload-Skript --go verweigert), keine Keys in Dateien/Chat/Logs (Subshell-only, Scan 0), Kit-Dateien unberührt, eigene Dateien nur in den erlaubten Pfaden, Haupt-Checkout + alle anderen Branches unberührt, kein Cherry-Picking (cost_log enthält auch den $0 dry-run-Eintrag), PREREG+sha256 vor jedem Run (Runner erzwingt), Budget-Cap $15/Guard $14.50 im Runner kodifiziert, Time-Guard 11.12. 12:00 CET kodifiziert. Nichts nach Cutoff 14.12. 07:59 CET.

## 10. Artefakte

- Branch `ft-mistral-rtx6000pro` (lokal): `p1/ft/mistralrtx/**`, `competition/submission.yaml`, `competition/SUBMISSION.md`, `reviews/IMPL-FT-MISTRAL-RTX-20261207.md`.
- Spiegel: `~/halo-research/p1/ft/mistralrtx/` (PREREG+sha256, cost_log.jsonl, Report, Pipeline-Dateien).
- cost_log.jsonl: 1 Eintrag (`m0-dryrun`, est_usd 0.0, cum 0.0, cap 15.0).

---
*Erstellt 2026-12-07 ~21:00 CET, ft-Trainer. Ship NEIN (pre-eval, M0). Keine Secrets in dieser Datei (Key-Scan §8: 0 Treffer).*
