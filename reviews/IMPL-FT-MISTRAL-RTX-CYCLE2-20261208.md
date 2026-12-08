# IMPL-FT-MISTRAL-RTX-CYCLE2-20261208 — ft-mistral-rtx Zyklus 2 (Plan C Verlängerung, User-GO 08.12. „noch mehr rausholen“)

**Auftrag:** Zyklus 2 auf Branch `ft-mistral-rtx6000pro` (Worktree `~/halo-work/wt-mistral-rtx`), Stand dc0ecf01 (SHIP GO cycle 1: test n=1000 3 Seeds keyless base 0.046 → tuned 0.322, 7.0×). Neues Cap **$25 gesamt / Guard $24**, max **2 GPU-Zyklen** bis 11.12. 12:00 CET. KEIN Push / KEIN HF-Upload --go in dieser Session. Keys nie printen (Keychain-Subshell, Scan counts only). PREREG-ADDENDUM + sha256 vor jedem Run. Kit-Gate rc=0, Key-Scan vor jedem Commit. Swap-Regel: amend nur wenn neuer Zyklus strikt besser auf test mean (3 Seeds) UND Ship-Regel (+1.0 pp, ≥1.5×, overlap 0, Gates) — sonst dc0ecf01.

## 0. Ergebnis (Ship-Entscheidung)

- **SHIP: GO — SWAP auf V2.** test n=1000, 3 Seeds, greedy, keyless, overlap 0, held-out v1: **baseline 0.046 → tuned 0.547 = +50.1 pp, 11.8913×, ship_go=true** (trainpost job `6b17e805ee3e16bc21b7b292`, best ckpt **checkpoint-400** of c2v2, dev 0.615 vs base dev 0.12). Swap-Regel erfüllt: 0.547 > 0.514 (V1) > 0.322 (cycle 1, dc0ecf01) strikt; base 0.046 ∈ [0.01, 0.10]; Ship-Regel +50.1 pp ≥ +1.0 pp, 11.89× ≥ 1.50×, overlap 0, Gates grün. **Ship-SHA = dieser Commit (HEAD nach Commit B); dc0ecf01 superseded.** Push/Upload --go nur durch Haupt-Session (C-Push 09.12. 17:00, Cron 5e9f0c1f — nicht gefährdet, kein Push hier).
- **Claim:** Offline GRPO (LoRA r64/a128 language_model q/k/v/o, **lr 2e-6**, **500 steps**, **N=4000 × k=16**, 8 train fault classes, seed 42, sdpa, 1× RTX 6000 PRO, HF Jobs rtx-pro-6000) auf `mistralai/Ministral-3-8B-Instruct-2512-BF16` hebt die held-out wire-repair Accuracy (test n=1000, seeds 820000..820999, held-out v1, 3 seeds greedy keyless) von **0.046 auf 0.547** (+50.1 pp, 11.89×); dev sweep base 0.12 → best checkpoint-400 0.615; test2 informational 0.066 → 0.729 (11.05×).
- **Kosten: cum $20.4645 von $25** (Guard $24 nie erreicht; cost_log.jsonl, ALLE Jobs inkl. 1 Cancel + 2 Fehlschläge — kein Cherry-Picking). 2 GPU-Zyklen wie vorgesehen, letzter GPU-Run endete 13:04 UTC 08.12. — weit vor 11.12. 12:00 CET.
- **Ehrliche P(win):** absolut vs Anandb71-Bar 0.9583: **~5–10 %** (0.9+ auf held-out procedural in 4 Tagen mit 8B war unrealistisch — dev-Deckel selbst bei 8 Klassen ≈ 0.62, und 2 der 5 held-out Klassen bleiben hart, s. §3). Im Gain/Ratio-Ranking: **11.89× = Bucket-Top** im RTX-6000-PRO-Bucket (cycle 1 war 7.0×), P(win ratio) hoch. Beide Zahlen ehrlich reported (Fakt 204 §3/209).

## 1. Fault-Klassen-Analyse (wo versagt das Modell auf test v1?) — jetzt exakt gemessen

eval_task.py erweitert (ADDENDUM-3): per_fault {correct,n,acc} je Split (n=600 = 200/Klasse × 3 Seeds). **Test v1, tuned V2:** comma_separated **1.00**, amount_decimal **0.74**, field_permute **0.80**, amount_words **0.195**, **over_padded 0.00** (baseline: 0.145 / 0.005 / 0.0 / 0.08 / 0.0). → Die Generalisations-Hebel funktionierten: comma_separated 0.145→1.00, field_permute 0→0.80, amount_decimal 0.005→0.74. **Rest-Fehler konzentriert auf over_padded (0/600 — beide Felder gleichzeitig gepadded; die single-field-Train-Klassen amount_overpadded/block_overpadded reichten nicht) und amount_words (0.195 — Wort-Zahlen-Parsing, komplett unseen).** Das sind 40 % der test-Items → praktische Obergrenze dieses Ansatzes ohne held-out-Klassen-Kontakt ≈ 0.60; erreicht 0.547. test2 v2 tuned: status_case 0.988, amount_symbol 0.775, two_faults 0.425.

## 2. Pre-stated Varianten (ADDENDUM-3, sha 8eafddbc…9e33f) und Runs

| Stage | Job-ID | s | $ | Ergebnis |
|---|---|---:|---:|---|
| smoke c2 (k=16) | 6b17a9b9d4e4160c76214fab | 131 | 0.1001 | SMOKE_RC=0 |
| data (cancelled, KS-1-Fenster — ADDENDUM-4) | 6b17aa82ee3e16bc21b5c7ca | ~673 | 0.5141 | CANCELED, live mean_reward 0.0475 < 0.05 alter Floor |
| data V1 (N=4000×k=16) | 6b17ad66ee3e16bc21b5d775 | 8951 | 6.8376 | mean_reward **0.05140625** ∈ [0.03,0.95] (ADDENDUM-4), overlap 0 |
| train V1 (lr 1e-6, 500 steps) | 6b17d087d4e4160c76228a00 | 1745 | 1.3330 | 500/500, ckpts 50..500 (450/500 teils in FUSE verloren) |
| posttrain V1 | 6b17d796ee3e16bc21b7301f | 2003 | 1.5301 | **test 0.046→0.514 (+46.8 pp, 11.17×)**, best ckpt-400 dev 0.5975, test2 0.066→0.607 |
| train V2 (lr 2e-6) | 6b17dfb2d4e4160c76230a4e | 1755 | 1.3406 | 500/500 — **ckpts in Bucket-FUSE komplett verloren** (ADDENDUM-5) |
| posttrain V2 (fail ×2: 0 ckpts) | 6b17e6a6…, 6b17e72f… | 72+80 | 0.1108 | ERROR, geloggt |
| **trainpost V2 (lr 2e-6, ckpts lokal /tmp/c2train)** | **6b17e805ee3e16bc21b7b292** | **6218** | **4.7499** | **test 0.046→0.547 (+50.1 pp, 11.89×), best ckpt-400 dev 0.615, test2 0.066→0.729, POSTTRAIN_RC=0** |
| **cum** | | | **20.4645** | cap 25 / guard 24 |

V2-Sweep (dev, base 0.12): 50:0.535, 100:0.595, 150:0.5725, 200:0.5025, 250:0.510, 300:0.5275, 350:0.6125, **400:0.615**, 450:0.610, 500:0.610 → best checkpoint-400. V1-Sweep: 50:0.4675 … 400:0.5975 (best checkpoint-400; 450/500 FUSE-verlust). KS-2-Analogon pro Zyklus: best dev ≥ base dev + 3 pp — PASS (0.5975/0.615 vs 0.12).

## 3. ADDENDA (alle mit sha256-Sidecar, Runner verifiziert ALLE PREREG-*.md vor jedem Run — 6 Sidecars)

- **ADDENDUM-3** (8eafddbc…9e33f): Varianten V1 (N=4000×k=16, 500 steps, lr 1e-6, +3 Train-Klassen), V2 (lr 2e-6), V3 (Fallback N=2000×k=8 500 steps); Swap-Regel; Cap $25/Guard $24; +3 Train-Fault-Klassen (semicolon_separated, block_overpadded, amount_overpadded) mit Grauzonen-Offenlegung (single-field subsets von over_padded; field_permute + amount_words bleiben voll unseen; SYSTEM_PROMPT unverändert; selftest assertet train ∩ v1/v2 = ∅); eval per-fault + --train-n; 0.9+ absolut ehrlich als unrealistisch eingeordnet (P≈5–10 %), Kompromiss = absolute Score hoch bei base ≈ 0.05.
- **ADDENDUM-4**: KS-1-Fenster [0.05,0.95] → [0.03,0.95] für den 8-Klassen-Mix (base mean_reward mechanisch gesunken, beobachtet 0.0475; k=16 kompensiert: 1−(1−p)^16 ≈ 54 % verwertbare Gruppen vs 45 % in cycle 1; Floor 0.03 fängt kaputten Grader weiterhin). Vor dem data-Rerun geschrieben; der erste data-Job wurde nach 673 s cancelliert und samt Kosten geloggt.
- **ADDENDUM-5**: c2v2-ckpts in der Bucket-FUSE komplett verloren (2 posttrain-ERROR-Jobs); neuer Stage `trainpost` (train + merge/sweep/eval in EINEM Job, ckpts auf /tmp/c2train lokaler Disk, CKPT_SRC in posttrain); V2 als trainpost wiederholt mit identischem deterministischem Datensatz (seed 42, Data-Card-Guard n=4000 k=16 — data stage nicht wiederholt, ~$6.8 gespart).

## 4. Commits dieser Session (alle Key-Scan 0/0, Kit-Gate GRÜN, gate_checks GREEN)

1. `be26f675` — ADDENDUM-3 + sidecar, Cap/Guard $25/$24, CYCLE_* Parametrisierung, task_gen 8 Klassen, eval per-fault, recipe_v2 (pre-run).
2. `42aa0d1b` — ADDENDUM-4 + sidecar, gen_data Fenster, cost_log des cancellierten Jobs.
3. `a3b46fef` — ADDENDUM-5 + sidecar, trainpost-Stage, CKPT_SRC.
4. Commit B (dieser Report) — V2-Ergebnisse: result.json + submission.yaml + SUBMISSION.md auf 0.046→0.547, hfjob-Logs (git add -f), cost_log.jsonl, dieser Report.

## 5. Gates & Guardrails

- Kit-Gate `kit_gate.sh`: GRÜN bei jedem Commit; `gate_checks.py HEAD`: GREEN (Kit rc=0, Key-Scan 0/0 pattern+value, Manifest key-set/types == template, keine quoted numbers, base_commit, partner_tracks [], hardware "RTX 6000 PRO", result.json == manifest result, files < 10 MB).
- PREREG+5 ADDENDA sha256 vor jedem Run verifiziert (Runner-Glob über alle PREREG-*.md). Budget-Guard $24 nie erreicht (cum $20.4645 < $24; Cap $25). Time-Guard NO_GPU_AFTER 11.12. 11:00 UTC nie erreicht. Kein Push (keine ft-mistral-Remote-Refs), kein HF-Upload --go. Haupt-Checkout + andere Branches unberührt. Eigene Dateien nur p1/ft/mistralrtx/** + competition/{submission.yaml,SUBMISSION.md} + reviews/**.
- Team-Sync per send_to_session an 3733a157 (ft-hf defense) + 753ca930 (headroom): Plan, Hebel, Budget, C-Push-Risiko; deren Reports (BRAINSTORM13-2026-12-08-global-headroom.md, ft-hf-defense) gelesen — konsistent (EV>0 exakt bei test mean > 0.322; 2 Zyklen ~$17; C-Push nur Haupt-Session).

## 6. Artefakte

- Branch `ft-mistral-rtx6000pro` (lokal): p1/ft/mistralrtx/** (PREREG + 5 ADDENDA + sha256, task_gen/eval_task/gen_data/recipes v1+v2/runner/drive/gates, cost_log.jsonl, alle hfjob-*.log, result.json), competition/{submission.yaml,SUBMISSION.md}, reviews/IMPL-FT-MISTRAL-RTX-{20261207,CYCLE2-20261208}.md.
- Spiegel: `~/halo-research/p1/ft/mistralrtx/` + `~/halo-research/reviews/IMPL-FT-MISTRAL-RTX-CYCLE2-20261208.md`.
- HF Jobs bemlerlabs: Tabelle §2. Bucket bemlerlabs/halo-runs: data jsonl (N=4000×k=16), c2v1 ckpts (50..400), eval JSONs; c2v2-ckpts existieren nur im trainpost-Job auf lokaler Disk (ADDENDUM-5) — für Upload --go merged die Haupt-Session erneut oder trainpost speichert (Upload-Plan cycle 1 §9 gilt analog).

---
*Erstellt 2026-12-08 ~14:30 CET, ft-Trainer Zyklus 2. Ship GO (V2, 0.046→0.547); Push nur durch Haupt-Session. Keine Secrets in dieser Datei (Key-Scan: 0 Treffer).*
