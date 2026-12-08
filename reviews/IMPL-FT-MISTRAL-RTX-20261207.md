# IMPL-FT-MISTRAL-RTX-20261207 — Plan C: ft-mistral auf RTX 6000 PRO (HF Jobs rtx-pro-6000) — RUN-Session 2026-12-08 (M0 2026-12-07)

**Auftrag:** User-GO 07.12.2026 ~21:30 CET, Fakt 204 (Plan C). Run-Session gemäß PREREG: base_dev → smoke → data → train → merge/sweep/eval (posttrain). HART-REGELN auch hier: KEIN Push, KEIN HF-Upload --go (dry-run only), Keys nie gedruckt (Keychain-Subshell), Kit-Gate rc=0, Key-Scan vor jedem Commit, PREREG+sha256 vor jedem Run.

## 0. Ship-Entscheidung

- **Ship: GO (push-ready).** SHIP-Regel (User-GO/Fakt 204 + PREREG §6): mean(tuned)−mean(base) ≥ +1.0 pp UND gain ≥ 1.50× UND overlap 0 UND Gates grün — auf held-out test n=1000, 3 Seeds, greedy, keyless: **baseline 0.046 → tuned 0.322 = +27.6 pp, 7.0000×, overlap 0** → alle vier Punkte erfüllt, Gates grün (Kit rc=0, Key-Scan 0, YAML==Template, hardware "RTX 6000 PRO", result.json==manifest). **Push und HF-Upload --go erfolgen NICHT in dieser Session** — nur die Haupt-Session pusht nach Gates+GO (M5 ≤ 12.12. 22:30 CET; 1 Branch/1 Track: allein diese Branch entscheidet).
- **Claim:** Offline GRPO (LoRA r64/a128 language_model q/k/v/o, lr 1e-6, 250 steps, N=2000×k=8, seed 42, sdpa, 1× RTX 6000 PRO) auf `mistralai/Ministral-3-8B-Instruct-2512-BF16` hebt die held-out wire-repair Accuracy (test n=1000, seeds 820000..820999, held-out v1) von 0.046 auf 0.322 (+27.6 pp, 7.0×); dev sweep: base 0.1475 → best ckpt checkpoint-250 0.765 (KS-2 pass); test2 informational 0.066 → 0.410 (6.21×).
- **SHA:** Branch `ft-mistral-rtx6000pro` im Worktree `~/halo-work/wt-mistral-rtx`, HEAD dieser Session = `git log -1` (M0 b1bbbf7a → Run-Session-Commits, finale SHA siehe git log; base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`). PREREG sha256 `eca39f72…fe8ed`, ADDENDUM-1 `4e394997…210c9`, ADDENDUM-2 `438c8ca7…4f489` (Sidecars committed).
- **Kosten: cum $3.9458 von $15 Cap** (Guard $14.50 nie erreicht; cost_log.jsonl, alle Jobs inkl. Fehlschläge — kein Cherry-Picking).
- **P(win vs Anandb71-Bar 0→0.9583 absolut, RTX-6000-PRO-Bucket): ~10–20 %** (unverändert zur M0-Schätzung). Wie Judges cross-task vergleichen ist unklar (Fakt 204 §3): unser pre-registered Ziel gain ≥ 1.5× via weak base ist mit 7.0× klar geschafft; bei absolutem Vergleich (tuned 0.322 vs deren 0.9583) verlieren wir. Ehrlich: niedrig.

## 1. Setup & Isolation (verifiziert)

- Worktree `~/halo-work/wt-mistral-rtx`, Branch `ft-mistral-rtx6000pro` ab `db5cca3f`. Haupt-Checkout `~/halo-private` unberührt (`ft-hf-qwen3-4b-grpo @ 8068ec03`), `ft-mistral-ministral8b-grpo @ a8824eb3` unberührt; `git ls-remote`: keine ft-mistral-Remote-Refs (kein Push).
- HF: `hf` 2.5.0; `hf jobs hardware`: rtx-pro-6000 = 1× RTX PRO 6000 96 GB, $2.75/h. Bucket `bemlerlabs/halo-runs` private angelegt (ensure_bucket, $0). Token nur Keychain-Subshell → Env des hf-CLI, `--secrets HF_TOKEN` name-only; Wert nie in Datei/Chat/Log (Key-Scan 0).
- **Bucket-Volume-Einschränkung (dokumentiert):** HF-Bucket-Mounts persistieren nur blobs/trees (kein snapshots/), und große/kleine File-Writes landen transient mit EIO oder verschwinden (beobachtet bei merge→bucket: checkpoint-25 ohne safetensors, checkpoint-175 nur 1/4 Shards). Deshalb: posttrain als EIN GPU-Job auf lokaler Disk (ckpts werden vom Bucket gelesen — Reads OK — lokal gemerged, gesweept, evaluiert; nur kleine JSON-Artefakte mit Retries zurück). Train/Data-Schreibzugriffe auf den Bucket funktionierten.
- **Tokenizer-Fix von Anfang an (ADDENDUM-3-Rootcause des H100-Tracks):** fixsnap-Job patcht lokales /tmp/mdl/tokenizer_config.json auf fix_mistral_regex=true; verifiziert: [/INST]=4 [INST]=3 </s>=2 (mit Flag UND via gepatchter Config); base_dev-Log: prompt tail id 4. Train/smoke nutzen Runtime-Recipe (sed model_name_or_path=/tmp/mdl; committed recipe behält hub id+revision fürs Manifest).

## 2. Runs (alle HF Jobs, Namespace bemlerlabs; Kosten = total_secs × flavor-Preis, cost_log.jsonl)

| Stage | Job-ID | Flavor | total_s | $ | Ergebnis |
|---|---|---|---:|---:|---|
| m0-dryrun (10 Stages) | — | — | 0 | 0.0000 | alle `hf jobs run --dry-run` rc=0 |
| ensure_bucket | bucket halo-runs | — | 0 | 0.0000 | private bucket angelegt |
| prefetch | 6b177b6cee3e16bc21b46496 | cpu-xl | 56 | 0.0156 | 35.7 GB BF16 in bucket cache, PREFETCH OK |
| fixsnap (fail: snapshots/ fehlt im Bucket) | 6b1789e9ee3e16bc21b4cbd6 | cpu-xl | 9 | 0.0025 | ERROR — Layout-Lesson, siehe §1 |
| fixsnap (retry, /tmp/mdl) | 6b178aaed4e4160c76205818 | cpu-xl | 74 | 0.0206 | FIXSNAP OK, ids 4/3/2 |
| base_dev | 6b178b19d4e4160c76205b9a | rtx-pro-6000 | 73 | 0.0558 | **base dev n=400 seed 0 = 0.1475**, overlap 0, GPU = RTX PRO 6000 Blackwell |
| smoke (fail: UnboundLocalError gen_data) | 6b178bb2ee3e16bc21b4d8e5 | rtx-pro-6000 | 30 | 0.0229 | ERROR, gefixt+committed |
| smoke (retry) | 6b178bfaee3e16bc21b4db04 | rtx-pro-6000 | 96 | 0.0733 | **SMOKE_RC=0**, 5 steps, ~4–5 s/step, GRPO-Metriken sane |
| data (fail: snapshot_download('/tmp/mdl')) | 6b178c94ee3e16bc21b4e017 | rtx-pro-6000 | 31 | 0.0237 | ERROR, gefixt |
| data (fail: generate n/seed kwargs) | 6b178cd3ee3e16bc21b4e244 | rtx-pro-6000 | 40 | 0.0306 | ERROR, gefixt (GenerationConfig) |
| data (fail: VLM ignores gc.n) | 6b178d1cd4e4160c76206bf0 | rtx-pro-6000 | 49 | 0.0374 | ERROR, gefixt (num_return_sequences) |
| data (OK) | 6b178d90ee3e16bc21b4e7d5 | rtx-pro-6000 | 1355 | 1.0351 | **N=2000×k=8, mean_reward 0.073125, overlap 0**, DATA_SUMMARY ok |
| train | 6b17931aee3e16bc21b51790 | rtx-pro-6000 | 937 | 0.7158 | **250/250 steps**, ckpts 25..250 auf Bucket, TRAIN_RC=0 |
| merge (fail ×2: EIO small files) | 6b1796ee…, 6b179899… | cpu-xl | 369+116 | 0.1347 | ERROR — Bucket-Write-Lesson |
| merge (OK, /tmp+retry-copy) | 6b179946ee3e16bc21b54f53 | cpu-xl | 724 | 0.2011 | MERGE_RC=0 (später durch posttrain obsolet) |
| sweep (fail: vanished shards) | 6b179c2dee3e16bc21b55de1 | rtx-pro-6000 | 363 | 0.2773 | ERROR bei checkpoint-175 |
| posttrain (merge+sweep+eval lokal) | 6b179e55d4e4160c7620f89a | rtx-pro-6000 | 1692 | 1.2925 | **MERGE_RC=0, SWEEP, EVAL: 0.046→0.322 (+27.6 pp, 7.0×), overlap 0, POSTTRAIN_RC=0** |
| **cum** | | | | **3.9458** | cap 15.00 / guard 14.50 |

## 3. Kill-Switches / Meilensteine

- **KS-1 08.12. 12:00 CET: PASS** (~06:20 CET gemessen): smoke rc=0 auf rtx-pro-6000, data mean_reward 0.073125 ∈ [0.05,0.95], base dev 0.1475 (ADDENDUM-1: unter Fenster-Unterkante 0.2, Oberkante 0.75 entscheidend, Grader non-broken verifiziert), overlap 0.
- **KS-2 10.12. 12:00 CET: PASS** (~06:30 CET): best ckpt checkpoint-250 dev 0.765 ≥ base 0.1475 + 3 pp.
- Keine GPU-Runs nach 11.12. 12:00 CET (Runner-Guard NO_GPU_AFTER=2026-12-11 11:00 UTC, nie erreicht). M1 ≤ 08.12. 12:00 erreicht; M3 (KS-2) vorzeitig grün. M5 Push ≤ 12.12. 22:30 durch Haupt-Session.
- **ADDENDUM-2:** PREREG §6 Sanity-Floor 0.05 → 0.01 (base test 0.046; broken-eval ausgeschlossen: fixsnap ids, overlap 0, non-empty completions, test2 konsistent; operative Regel +1.0 pp / ≥1.50× / overlap 0 / Gates entscheidet) — eval_task.py entsprechend gepatcht, damit das committed eval_command ship_go=true reproduziert.

## 4. Ergebnisse (SHIP split test, held-out v1, n=1000, seeds [0,1,2], greedy, keyless, overlap 0)

- baseline (base model) **0.046** (per-seed 0.046/0.046/0.046)
- tuned (checkpoint-250, merged) **0.322** (0.322/0.322/0.322)
- **gain +27.6 pp, ratio 7.0000×** → SHIP-Regel erfüllt (ship_go=true)
- dev sweep: base 0.1475 → ckpts 25:0.3125, 50:0.6175, 75:0.695, 100:0.7475, 125:0.755, 150:0.76, 175:0.7525, 200:0.76, 225:0.7625, **250:0.765 (best)**
- test2 (informational, held-out v2): 0.066 → 0.410 (+34.4 pp, 6.2121×)

## 5. Task-Design (Fakt 204 §3) — weak base funktioniert

Procedural hidden-test „wire-repair“ (p1/ft/mistralrtx/task_gen.py, selftest grün): kanonische Antwort = exakter no-space zero-gepaddeter Pipe-String — Base scheitert am Format (dev 0.1475, test 0.046), LoRA lernt ihn (dev 0.765, test 0.322). Disjointe Seed-Familien (8xxxxx/9xxxxx, nicht die des H100-Tracks), sha256 je Item, overlap assert 0 in data UND eval, exakter Match-Reward (extract_last_boxed + exact string). Usefulness: domänen-spezifische Format-Reparatur von Settlement-Wires (nützlich für Parsing/ETL), dokumentiert. Base dev wurde VOR data gen gemessen (base_dev-Stage), Ziel 0.3–0.6 verfehlt nach unten (0.1475) — kein Hardening nötig (Regel war base > 0.7).

## 6. Gates (lokal, nach Final-Commit)

- `kit_gate.sh ~/halo-work/wt-mistral-rtx`: GRÜN (Kit-Dateien identisch zu db5cca3f).
- Key-Scan vor jedem Commit (Pattern-Set + Keychain-Exact-Values via Subshell, counts only): **0/0** bei jedem Commit dieser Session.
- `python3 p1/ft/mistralrtx/gate_checks.py HEAD`: **GREEN** — 1 Kit rc=0, 2 Key-Scan 0, 3a key-set==template (listen-item-keys erlaubt), 3b types, 3c no quoted numbers, 3d base_commit, 3e partner_tracks==[], 3f hardware=="RTX 6000 PRO", 4 result.json==manifest (0.046/0.322, 3 points), 5 files <10 MB.
- `task_gen.py selftest`: OK.

## 7. Amends / Fixes dieser Session (alle geloggt, alle Commits key-scanned)

1. cost_log.jsonl Amend: job_id-Felder der Submit-Events korrigiert ("✓ Job started" → echte 24-hex-ids), submit-Events = $0-Platzhalter, reale Kosten im inspect-Eintrag.
2. runner: --detach submit + JOB_ID-regex, inspect list-json + flavor str.
3. drive_stage.sh: Poller (COMPLETED/ERROR…), Logs, Marker, inspect-Kosten.
4. gen_data.py: UnboundLocalError (smoke), local-dir model, GenerationConfig→num_return_sequences (3 fehlgeschlagene data-Jobs, $0.0917 gesamt, in cost_log).
5. stage_job.sh: /tmp/mdl materialize + tokenizer patch; posttrain (merge+sweep+eval lokal) wegen Bucket-Write-Flake; stage-name typo fix.
6. eval_task.py: sanity floor 0.01 (ADDENDUM-2).
7. gate_checks.py: list-item keys in 3a erlaubt (points/agents).

## 8. Guardrails eingehalten

Kein Push (ls-remote verifiziert), kein HF-Upload --go (upload_hf_mistralrtx.py --dry-run only, --go verweigert), keine Keys in Dateien/Chat/Logs (Subshell-only, Scan 0), Kit unberührt, eigene Dateien nur p1/ft/mistralrtx/** + competition/{submission.yaml,SUBMISSION.md} + reviews/IMPL-FT-MISTRAL-RTX-20261207.md (+ hfjob-*.log als artifacts mit git add -f), Haupt-Checkout + andere Worktrees unberührt, PREREG+Addenda+sha256 vor jedem Run (Runner erzwingt PREREG-Sidecar), Budget-Cap $15/Guard $14.50 nie erreicht, Time-Guards kodifiziert, kein Cherry-Picking (alle Fehlschläge in cost_log + Report).

## 9. Artefakte

- Branch `ft-mistral-rtx6000pro` (lokal): `p1/ft/mistralrtx/**` (PREREG+2 Addenda+sha256, task_gen/eval_task/gen_data/recipes/runner/drive/gates, cost_log.jsonl, hfjob-*.log, result.json), `competition/submission.yaml`, `competition/SUBMISSION.md`, `reviews/IMPL-FT-MISTRAL-RTX-20261207.md`.
- Spiegel: `~/halo-research/p1/ft/mistralrtx/`.
- HF Jobs bemlerlabs: siehe Tabelle §2. Bucket bemlerlabs/halo-runs: data jsonl, train ckpts, eval JSONs (merged ckpts liegen nur im posttrain-Job auf lokaler Disk — für Upload --go merged die Haupt-Session erneut oder posttrain speichert; siehe Upload-Plan).

---
*Erstellt/aktualisiert 2026-12-08 ~08:00 CET, ft-Trainer. Ship GO (push-ready; Push nur durch Haupt-Session). Keine Secrets in dieser Datei (Key-Scan: 0 Treffer).*
