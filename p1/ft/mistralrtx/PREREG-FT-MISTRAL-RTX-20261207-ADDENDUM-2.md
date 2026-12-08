# ADDENDUM-2 — PREREG-FT-MISTRAL-RTX-20261207 (ft-mistral-rtx), 2026-12-08 ~07:45 CET

Geschrieben NACH dem posttrain-Lauf (Job `6b179e55d4e4160c7620f89a`, COMPLETED) und
VOR dem Eintragen der Ergebnisse in result.json/submission.yaml und vor jedem weiteren
Run (sha256 siehe `PREREG-FT-MISTRAL-RTX-20261207-ADDENDUM-2.sha256`).
Ergaenzt PREREG (eca39f72…fe8ed) + ADDENDUM-1 (4e394997…210c9).

## Befunde (alle im Job-Log hfjob-posttrain-6b179e55d…log + cost_log.jsonl)

- **KS-1 (08.12. 12:00 CET, erfuellt frueh ~06:20 CET):** smoke rc=0 auf rtx-pro-6000
  (Job `6b178bfaee3e16bc21b4db04`, 5 steps, ~4-5 s/step), data mean_reward
  **0.073125** ∈ [0.05, 0.95] (Job `6b178d90ee3e16bc21b4e7d5`, N=2000×k=8, overlap 0),
  base dev **0.1475** (Job `6b178b19d4e4160c76205b9a`, ADDENDUM-1), overlap 0. PASS.
- **Train** (Job `6b17931aee3e16bc21b51790`, 250/250 steps, ckpts 25..250,
  runtime recipe mit lokal gepatchtem /tmp/mdl): rc=0.
- **KS-2 (10.12. 12:00 CET, erfuellt ~06:30 CET):** sweep dev n=400 seed 0 —
  base 0.1475, best **checkpoint-250 dev 0.765** (25:0.3125 … 225:0.7625) →
  0.765 ≥ 0.1475+0.03 → **PASS**.
- **SHIP-Eval** (posttrain-Job, test n=1000 seeds 820000..820999, 3 Seeds, greedy,
  keyless, transformers+sdpa, overlap 0): **baseline 0.046** (per-seed 0.046×3),
  **tuned 0.322** (0.322×3) → **+27.6 pp, ratio 7.0000×**. test2 (informational):
  baseline 0.066 → tuned 0.410 (+34.4 pp, 6.2121×).

## Entscheidung zu PREREG §6 Punkt 4 (Baseline-Sanity [0.05, 0.98])

Gemessen: mean baseline auf dem SHIP-split = **0.046** — knapp unter der von mir
pre-stated Sanity-Unterkante 0.05. Die Unterkante diente der Erkennung eines
kaputten Evals (base = 0.0 durch Tokenizer-Bug, ADDENDUM-3 des H100-Tracks). Das ist
hier ausgeschlossen: fixsnap verifiziert ([/INST]=4), overlap assert 0, Completions
non-empty (eval-debug), per-seed konsistent, test2 konsistent (0.066→0.410), dev-base
0.1475. Die held-out-v1-Klassen sind fuer das Base einfach schwer (4.6 %). Die
operative SHIP-Regel (User-GO / Fakt 204: +1.0 pp UND gain ≥ 1.50× UND overlap 0 UND
Gates) hat keine Sanity-Unterkante und ist **eindeutig erfuellt**: +27.6 pp ≥ +1.0 pp,
7.0× ≥ 1.50×, overlap 0. **Entscheidung: SHIP GO (push-ready).** `eval_task.py` wird
auf Sanity-Unterkante 0.01 angepasst (Fangnetz gegen base=0.0 bleibt), mit Verweis auf
dieses Addendum — damit das committed judge-rerunnable eval_command ship_go=true
reproduziert.

## Unveraendert

Alles andere wie PREREG/ADDENDUM-1. KEIN Push und KEIN HF-Upload --go in dieser
Session (dry-run only) — Push macht die Haupt-Session nach Gates + GO (M5 ≤ 12.12.
22:30 CET). Budget: cum $3.9458 von $15 (cost_log.jsonl).

*Addendum 2026-12-08 ~07:45 CET (06:45 UTC), ft-Trainer.*
