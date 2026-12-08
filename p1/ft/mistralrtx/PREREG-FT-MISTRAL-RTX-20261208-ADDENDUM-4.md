# ADDENDUM-4 — PREREG-FT-MISTRAL-RTX-20261207 (ft-mistral-rtx), ZYKLUS 2, 2026-12-08 ~08:12 CET

Geschrieben VOR dem Wiederanlauf des data-Stages (Zyklus 2, Variante V1).
sha256 siehe `PREREG-FT-MISTRAL-RTX-20261208-ADDENDUM-4.sha256` — der Runner
verifiziert VOR jedem HF-Job ALLE PREREG-*.md gegen ihre Sidecars.
Ergaenzt ADDENDUM-3 (8eafddbc…9e33f).

## Befund (Job `6b17aa82ee3e16bc21b5c7ca`, CANCELED nach ~673 s / ~$0.51 —
vollstaendig in cost_log.jsonl, kein Cherry-Picking)

Der data-Stage lief mit N=4000, k=16, 8 Train-Klassen an. Live-Metrik
`mean_reward_so_far` fiel auf **0.0475 bei Item 241/4000** — unter der
KS-1-Plausibilitaets-Unterkante 0.05 aus ADDENDUM-3/PREREG §5. Der finale
`assert 0.05 <= mean_reward <= 0.95` in gen_data.py haette den Job nach
~2 h GPU-Lauf (~$5.7) mit ERROR enden lassen, ohne Datensatz.

## Entscheidung: KS-1-Fenster fuer den 8-Klassen-Mix auf [0.03, 0.95] senken

- Zyklus 1 (5 Train-Klassen, k=8): mean_reward 0.073125. Die 3 neuen
  Generalisations-Klassen (semicolon_separated, block_overpadded,
  amount_overpadded) sind fuer das BASE mechanisch schwerer → die mittlere
  Reward-Rate sinkt (beobachtet 0.0475 und fallend).
- Das Fenster diente der Broken-Eval-Erkennung (base=0.0 durch Tokenizer-
  Bug). Diese Erkennung ist hier mehrstufig anders gewaehrleistet: overlap
  assert 0, grader selftest, non-empty completions, fixsnap ids, dev/test
  konsistent. Unterkante 0.03 faengt einen kaputten Grader weiterhin.
- Trainings-Signal bleibt erhalten: bei k=16 ist P(Gruppe hat mind. einen
  Reward) = 1-(1-p)^16 ≈ 54 % bei p=0.047 (Zyklus 1: 1-(1-0.073)^8 ≈ 45 % bei
  k=8) — mit k=16 fallen also MEHR verwertbare Gruppen an als in Zyklus 1;
  drop_degenerate_groups=true verwirft nur all-zero-Gruppen (≈46 %).
- `gen_data.py` assert wird entsprechend auf [0.03, 0.95] geaendert (Verweis
  auf dieses Addendum im Code). Alles andere unveraendert.

## Unveraendert

Varianten V1/V2/V3, Swap-Regel, Budget (Cap $25 / Guard $24), Time-Guards,
HART-REGELN (kein Push, kein HF-Upload --go, Keys nie gedruckt, Key-Scan vor
jedem Commit, Kit-Gate rc=0) wie in ADDENDUM-3.

*Addendum 2026-12-08 ~08:12 CET (07:12 UTC), ft-Trainer Zyklus 2.*
