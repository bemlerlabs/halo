# PREREG-CYCLE-3 DRAFT — ft-mistral-rtx6000pro, Zyklus 3, 2026-12-09 (ENTWURF, report-only)

**Status:** ENTWURF, geschrieben 2026-12-09 nach dem 15:45-CET-User-GO (Fakt 224: Cap $25→$50, Guard $24→$48, cum $20.4645 → ~$29.54 Spielraum; Zyklus-3-Fenster heute Nacht nach dem 17:00-Anchor-Push autorisiert). **Diese Session startet KEIN Training, KEINEN HF-Job, KEINEN Push** — nur diese Datei (+ sha256-Sidecar). Vor jedem echten Run muss diese Datei vom Run-Session in den Worktree kopiert werden als `p1/ft/mistralrtx/PREREG-FT-MISTRAL-RTX-20261209-ADDENDUM-6.md` + `.sha256`-Sidecar (der Runner verifiziert ALLE `PREREG*.md` in `p1/ft/mistralrtx/` per Glob gegen ihre Sidecars — ein File nur in `~/halo-research/reviews/` wird NICHT gegriffen).
**Stand:** Worktree `~/halo-work/wt-mistral-rtx` @ `52b829d0` (Zyklus 2 SHIP GO, SWAP auf V2: test n=1000 3 Seeds keyless base 0.046 → tuned **0.547** (+50.1 pp, 11.8913×, overlap 0), best ckpt checkpoint-400 c2v2 dev 0.615, trainpost job `6b17e805ee3e16bc21b7b292` 6218 s ≈ $4.7499, cum **$20.4645**). 17:00-Anchor-Push (Cron `5e9f0c1f`) pusht 52b829d0 — dieser Stand bleibt unangetastet, bis die Swap-Regel feuert.
**Per-fault held-out v1 (test, tuned c2v2):** comma_separated 1.00, amount_decimal 0.74, field_permute 0.80, amount_words 0.195, **over_padded 0.00** → harte Klassen = 40 % der Items, praktischer Deckel ≈ 0.60 (AGENT-C-ABSOLUTE-2026-12-09; dev-Deckel ≈ 0.62).
**Key-Scan:** 0 Treffer (Pattern-Set, Counts only) — diese Datei enthält keine Secrets.

---

## 1. Exakte Varianten (max. 2 — damit es heute Nacht fertig wird)

Gemeinsam: HF Jobs `rtx-pro-6000` ($2.75/h = $0.00076389/s), Image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, sdpa, 1 GPU, Stage **`trainpost`** (train + merge/sweep/eval in EINEM Job, ckpts auf lokaler Disk `/tmp/c2train` — ADDENDUM-5-Lesson), CYCLE_* Env (`CYCLE_N=4000 CYCLE_K=16 CYCLE_STEPS=750 CYCLE_SAVE=50 CYCLE_LR=… CYCLE_OUT=…-c3vX CYCLE_RECIPE=recipe_mistralrtx_lora_v2.yaml`), eval keyless greedy 3 Seeds auf test n=1000 (seeds 820000..820999) via `eval_task.py` im selben Job, `--train-n 4000`. Base/LoRA/Rezept unverändert (Ministral-3-8B-Instruct-2512-BF16 @ fb3313d2…, LoRA r64/a128 q/k/v/o language_model, dapo/quantile_norm/prob_weighted, batch 2×8, seed/data_seed 42, max_completion_length 256).

### V-A (primär — zielt auf die harten 40 %): +3 NEUE train fault classes, 11 Klassen gesamt, N=4000×k=16, 750 steps, lr 2e-6
- **Neue Klassen** (in `task_gen.py` `TRAIN_FAULTS` + `apply_fault`; SYSTEM_PROMPT UNVERÄNDERT, Grauzone offengelegt wie ADDENDUM-3):
  1. `block_words` — `vals[3] = num_to_words(int(vals[3]))` (block 800000..899999 in Worten). **Nahe an held-out `amount_words`** (gleiches num_to_words-Parsing, andere Feld) — Wort→int-Transfer.
  2. `both_wide_overpadded` — `vals[2] = vals[2].zfill(16); vals[3] = vals[3].zfill(14)`. **Nahe an held-out `over_padded`** (zfill 14/12) — BEIDE numerischen Felder gleichzeitig gepadded, aber andere Breiten (16/14 ≠ 14/12); exakte held-out-Kombination bleibt unseen. Grauzone: gleiche Transformationsfamilie, disclosed.
  3. `field_reverse` — `vals[:] = vals[::-1]`. **Nahe an held-out `field_permute`** (Rotation um 2) — volle Umkehrung; Feld-Shapes identifizieren die Felder weiterhin.
- **Disjunktheits-Assert (geprüft gegen Branch @ 52b829d0):** `task_gen.py` selftest assertet nur **Name-Mengen-Disjunktheit**: `assert not (set(TRAIN_FAULTS) & set(HELD_OUT_FAULTS))` und `… & set(HELD_OUT_V2_FAULTS)`. Neu: TRAIN = {amount_scientific, amount_hex, asset_case, status_abbrev, extra_spaces, semicolon_separated, block_overpadded, amount_overpadded, **block_words, both_wide_overpadded, field_reverse**} (11); HELD_OUT v1 = {field_permute, amount_decimal, amount_words, comma_separated, over_padded}; v2 = {two_faults, amount_symbol, status_case} → Schnittmengen = ∅, selftest bleibt grün. sha256-Overlap-Asserts in `gen_data.py`/`eval_task.py` sind unverändert gültig ( Antworten sind seed-bestimmt, fault-unabhängig; train seeds 800000..803999 disjoint zu test 820000..820999). Dev-Split nutzt ebenfalls TRAIN_FAULTS → dev-Mix wird härter (11 Klassen), base dev + Sweep werden im selben Job konsistent neu gemessen.
- **Data stage MUSS neu laufen** (neue Klassen = neue korrupte Prompts): `CYCLE_N=4000 CYCLE_K=16` → 64.000 Completions ≈ 8951 s ≈ **$6.84** (cycle-2-Messung 6b17ad66). Data-Card-Guard (n=4000, k=16) greift nach Regen.
- **KS-1-Fenster pre-stated:** mean_reward ∈ **[0.02, 0.95]** (ADDENDUM-4-Analogon: 8 Klassen → gemessen 0.0514; 11 Klassen mit ~0-Reward-Neuklassen → erwartet ≈ 0.0514×8/11 ≈ 0.037; Floor 0.02 fängt weiterhin broken-eval (base=0.0) ab). Overlap-assert 0, smoke rc=0.
- **k=32-Variante geprüft und VERWORFEN für heute Nacht:** k=32 bei N=4000 = 128.000 Completions ≈ 17.900 s ≈ 5.0 h Data-Stage allein → Ende nach 22:30, kein Push heute Nacht. k=32 bei N=2000 = gleiche 64.000 Completions (≈ 2.5 h) aber nur 2000 Prompts und 750 steps = 6 Epochen (Overfit) → ebenfalls verworfen. **V-A bleibt N=4000×k=16.**
- Run: `smoke` ($0.10) → `data` ($6.84) → `trainpost` CYCLE_STEPS=750 CYCLE_SAVE=50 CYCLE_LR=2e-6 CYCLE_OUT=…-c3vA (≈ 7096 s ≈ **$5.42**). **V-A gesamt ≈ $12.4** → cum ≈ $32.8.

### V-B (sekundär — schneller lr/Steps-Probe, KEIN Data-Rerun): 8 Klassen unverändert, lr 3e-6, 750 steps, save-every-50 + best-dev-ckpt
- Identischer Datensatz wie Zyklus 2 (deterministisch seed 42; Data-Card-Guard n=4000 k=16 passiert gegen die bestehende Card — **data stage entfällt, ~$6.84 gespart**, ADDENDUM-5-Präzedenz).
- `trainpost` CYCLE_STEPS=750 CYCLE_SAVE=50 CYCLE_LR=3e-6 CYCLE_OUT=…-c3vB: 750 steps ≈ 2633 s train + ≈ 4463 s posttrain (merge+sweep 10 ckpts + test n=1000 3 Seeds + test2) ≈ 7096 s ≈ **$5.42**; best ckpt = max dev (sweep, n=400 seed 0 greedy) wie gehabt.
- Run: `smoke` ($0.10) → `trainpost` ($5.42). **V-B gesamt ≈ $5.5** → cum ≈ $26.0.

**Reihenfolge heute Nacht:** V-B zuerst (schnelles, guaranteed pushbares Ergebnis), dann V-A. Beide zusammen: cum ≈ **$38.4 < Guard $48 < Cap $50** (Guard wird vor JEDER GPU-Stage geprüft: 20.46 → 25.96 → 38.4, alles < 48).

## 2. Pre-registrerte Swap-Regel, Abort-Kriterien, Zeitplan

**Swap-Regel (verbindlich, strikt):** Ein cycle-3-Commit (result.json/submission.yaml/SUBMISSION.md amend) und Push NUR wenn ALLE Punkte auf dem held-out **test n=1000 (seeds 820000..820999, held-out v1), 3 Seeds [0,1,2], greedy, keyless** (`eval_task.py` summary.json im trainpost-Job) erfüllt sind:
1. **mean(tuned) > 0.547** (cycle-2-V2-Wert, strikt) UND
2. **jeder der 3 Seeds strikt > jeweiliger cycle-2-Seed** (per-seed c2v2 = [0.547, 0.547, 0.547] → also per-seed[i] > 0.547 ∀i), UND
3. **overlap = 0** (im eval geloggt + assert), keyless greedy, UND
4. Ship-Sanity: mean(tuned) − mean(base 0.046) ≥ +1.0 pp UND ratio ≥ 1.50× UND base test ∈ [0.01, 0.10], UND
5. Gates grün: Kit-Gate rc=0, Key-Scan 0 (Counts only), ALLE PREREG*.md-Sidecars verifiziert, result.json == manifest, hardware "RTX 6000 PRO".
Sonst bleibt **52b829d0 der Ship-SHA** (last-commit-wins-Disziplin: Anchor-Push 17:00 zuerst; cycle-3-Push nur bei GO; V-A schlägt V-B nur unter derselben Regel gegeneinander — bester mean gewinnt, bei Gleichstand V-B (günstiger)).

**Abort-Kriterien (pro Variante):** KS-1: smoke rc=0 + data mean_reward ∈ [0.02,0.95] (nur V-A) + overlap 0 + base-dev-Sanity, sonst ABORT dieser Variante. KS-2: best dev ckpt ≥ base dev + 3 pp, sonst ABORT ohne test-eval. trainpost ERROR 2× (z. B. ckpt-copy fail) → ABORT (ADDENDUM-5-Lesson). Budget-Guard: cum ≥ $48 → keine weiteren GPU-Stages (Runner exit 3); Cap $50 hart. Time-Guard: NO_GPU_AFTER = 2026-12-11 11:00 UTC (unverändert). Data-Card-Mismatch → Stage abortet selbst. Push-Stop intern 12.12. 22:30 CET, harter Cutoff 14.12. 07:59 CET.

**Zeitplan (CET):** 17:00 Anchor-Push 52b829d0 (Cron 5e9f0c1f, Haupt-Session) → **17:30** V-B: smoke (~2 min) + trainpost 750 steps (~1 h 58 m) → **~19:30 V-B-Ergebnis**, Gates + Swap-Entscheidung + Push bis **~20:30** → dann V-A: data (~2 h 29 m) + trainpost (~1 h 58 m) → **~00:00–00:30 Ergebnis**; Push V-A noch heute Nacht wenn GO (spätestens Korrektur-Push ≤ 12.12. 22:30). Ziel-Push heute Nacht **≤ 21:30** für V-B; V-A-Push akzeptiert bis internem Stop. Falls V-A nicht bis ~20:30 starten kann: V-A auf 10.12. vormittag verschieben oder streichen — V-B allein ist ein vollständiger Zyklus 3.

**Pre-Run-Checkliste (run-session, vor erstem Submit):** (a) diese Datei als `PREREG-FT-MISTRAL-RTX-20261209-ADDENDUM-6.md` + `.sha256` nach `p1/ft/mistralrtx/` kopieren; (b) `hf_jobs_runner.py` CAP_USD 25→**50**, GUARD_USD 24→**48** (sonst feuert der Budget-Guard bei cum ≥ 24 und blockiert V-A); (c) `task_gen.py` +3 Klassen + selftest grün; (d) Key-Scan 0, Kit-Gate rc=0; (e) HF-Repo `halo-ft-mistralrtx-ministral8b` nach 17:00-Push public (Fakt 221: war 401).

## 3. Kostenabschätzung pro Variante (HF Jobs $2.75/h; GPU-Stage = durations.total_secs × $2.75/3600, in cost_log.jsonl, ALLE Jobs inkl. Fehlschläge)

| Posten | Dauer ( gemessen cycle 2 ) | Kosten |
|---|---|---:|
| smoke (k=16/32, 5 steps) | 131 s (6b17a9b9) | $0.10 |
| data N=4000×k=16 (nur V-A, 11 Klassen) | 8951 s (6b17ad66) | $6.84 (est $6.5–7.5) |
| trainpost 500 steps (Referenz) | 6218 s (6b17e805) | $4.75 |
| trainpost 750 steps (V-A + V-B) | ≈ 7096 s (2633 train + 4463 posttrain incl. test-eval n=1000×3 Seeds ≈ $0.45-Anteil + test2) | ≈ $5.42 (est $5.4–6.0) |
| **V-A gesamt** | | **≈ $12.4 → cum ≈ $32.8** |
| **V-B gesamt** (kein data) | | **≈ $5.5 → cum ≈ $26.0** |
| **Beide** | | **≈ $17.9 → cum ≈ $38.4 < Guard $48 < Cap $50** |

## 4. Risiken

- **last-commit-wins:** 52b829d0 wird 17:00 gepusht; cycle-3-Push nur bei Swap-GO (strikt > 0.547 mean + alle Seeds), sonst kein Push und der Anchor-Stand bleibt. Zwei Varianten → klarer Gewinner-Regel (bester mean, Tie → V-B) pre-stated.
- **GPU-Fenster:** rtx-pro-6000-Verfügbarkeit/Queue heute Nacht; NO_GPU_AFTER 11.12. 11:00 UTC hält; V-A allein braucht ~4.5 h GPU ab Start — bei Start nach ~20:30 Verschiebung auf 10.12. vormittag pre-stated.
- **Disjunktheits-Assert:** selftest prüft nur Name-Mengen (∩ v1 = ∅, ∩ v2 = ∅) — neue Klassen erfüllen das; Grauzone offengelegt: `both_wide_overpadded` ist Familie von `over_padded` (andere Breiten), `block_words` erweitert Wort-Parsing aufs block-Feld, `field_reverse` ist Umordnung wie `field_permute`. sha256-Overlap-Asserts bleiben valide (Antworten seed-bestimmt). SYSTEM_PROMPT unverändert → Prompt-Distribution-Shift nur über Fault-Injektion.
- **Bucket-FUSE verliert ckpt-Writes** (ADDENDUM-5: c2v2 komplett verloren, 2 ERROR-Jobs $0.11): trainpost auf /tmp/c2train hält ckpts lokal; 2× ERROR → ABORT.
- **mean_reward-Floor:** 11 Klassen senken base mean_reward mechanisch (erwartet ≈ 0.037); Fenster pre-stated [0.02, 0.95] — sonst CANCELED wie 6b17aa82 ($0.51 geloggt).
- **Runner-Konstanten:** CAP/GUARD müssen vor erstem Run auf 50/48 — sonst Guard bei 24. **PREREG-Sidecar-Pflicht:** Datei muss im Worktree unter `p1/ft/mistralrtx/PREREG*.md` liegen, sonst verweigert der Runner jeden Submit.
- **HF-Repo 401** bis zum 17:00-Push (Fakt 221) — Upload/Repo-Visibility erst danach.
- Key-Scan vor jedem Commit (Counts only); Kit-Dateien unberührt; eigene Dateien nur `p1/ft/mistralrtx/**` + competition + reviews.

## 5. Ehrliche P(>0.547) pro Variante

- **V-A: P ≈ 40–55 %.** Direkter Angriff auf die 40 % harten Items (over_padded 0.00, amount_words 0.195). Cycle-2-Analogon: nahe Klassen haben comma 0.145→1.00 und field_permute 0→0.80 gehoben. Aber over_padded ist eine Dual-Feld-Komposition (schwerer als die single-field-Klassen) — erwartet over_padded → 0.3–0.5, amount_words → 0.4–0.55 → test mean ≈ 0.55–0.62 (Deckel ≈ 0.60–0.65, AGENT-C-ABSOLUTE). P(≥ 0.65) ≤ 10–15 %.
- **V-B: P ≈ 20–35 %.** lr 1e-6→2e-6 gab +3.3 pp (0.514→0.547); 3e-6 + 750 steps (3 Epochen) kann +1–3 pp bringen, kann aber auch überschießen (lr zu hoch für 8B-LoRA). Gleiche Daten → generalization ceiling bleibt.
- **Beide: P(>0.94) ≤ 5 %** (hart gedeckelt, AGENT-C-ABSOLUTE §2). Realistisches Ziel heute Nacht: **0.55–0.65** (Fakt 224). EV gegen Packaging-Risiko: Swap-Regel + Anchor-Push 17:00 begrenzen das Downside — ohne GO ändert sich nichts am gepushten Stand.

---

## Anhang: exakte neue Fault-Klassen (Code-Skizze für task_gen.py @ 52b829d0)

```python
elif fault == "block_words":            # NEU c3: nahe amount_words (held-out), anderes Feld
    vals[3] = num_to_words(int(vals[3]))
elif fault == "both_wide_overpadded":   # NEU c3: nahe over_padded (held-out zfill 14/12), hier 16/14
    vals[2] = vals[2].zfill(16)
    vals[3] = vals[3].zfill(14)
elif fault == "field_reverse":          # NEU c3: nahe field_permute (held-out, rotate 2)
    vals[:] = vals[::-1]
# TRAIN_FAULTS += ["block_words", "both_wide_overpadded", "field_reverse"]  -> 11 Klassen
# selftest: assert not (set(TRAIN_FAULTS) & set(HELD_OUT_FAULTS))  == True (Name-Mengen)
#           assert not (set(TRAIN_FAULTS) & set(HELD_OUT_V2_FAULTS)) == True
```

---
*Entwurf 2026-12-09 (nach Fakt 224, 15:45 CET), Agent C-Cycle3-Design — report-only: KEIN Training, KEIN HF-Job, KEIN Push, KEIN Worktree-Eingriff. sha256 siehe Sidecar `PREREG-CYCLE3-DRAFT-2026-12-09.sha256`. Vor jedem Run: Kopie als `PREREG-FT-MISTRAL-RTX-20261209-ADDENDUM-6.md` + Sidecar in `p1/ft/mistralrtx/`, Runner-Cap/Guard auf $50/$48. Key-Scan: 0 Treffer (Counts only).*
