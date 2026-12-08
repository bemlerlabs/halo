# ADDENDUM-5 — PREREG-FT-MISTRAL-RTX-20261207 (ft-mistral-rtx), ZYKLUS 2, 2026-12-08 ~12:50 CET

Geschrieben VOR dem V2-Rerun (Zyklus 2, Variante V2 lr 2e-6).
sha256 siehe `PREREG-FT-MISTRAL-RTX-20261208-ADDENDUM-5.sha256` — der Runner
verifiziert VOR jedem HF-Job ALLE PREREG-*.md gegen ihre Sidecars.
Ergaenzt ADDENDUM-3 (8eafddbc…9e33f) + ADDENDUM-4.

## Befund: c2v2-Train-ckpts in der Bucket-FUSE komplett verloren

- V1 (lr 1e-6) data 6b17ad66 OK (N=4000×k=16, mean_reward 0.05140625, $6.8376),
  train 6b17d087 OK (500/500, $1.3330), posttrain 6b17d796 OK ($1.5301):
  test n=1000 3 Seeds **base 0.046 → tuned 0.514 (+46.8 pp, 11.17×, ship_go=true)**,
  best ckpt checkpoint-400 (dev 0.5975; ckpts 450/500 gingen wie in Zyklus 1
  teils in der FUSE verloren — Sweep lief ueber die ueberlebenden 50..400).
- V2 (lr 2e-6): train 6b17dfb2 OK (500/500, $1.3406, log zeigt "Saved PEFT
  adapters to …/c2v2/checkpoint-500"), aber posttrain 6b17e6a6 ERROR ($0.0550)
  und Retry 6b17e72f ERROR: `ckpts:` leer — `hf buckets ls -R` zeigt 0 Dateien
  unter c2v2 (c2v1: 72, Zyklus 1: 91). Die FUSE hat ALLE c2v2-Writes verworfen.
- Beide Fehlschlaege vollstaendig in cost_log.jsonl (cum danach $15.66).

## Entscheidung: neuer Stage `trainpost` (train + merge/sweep/eval in EINEM Job)

- Train schreibt ckpts nach **/tmp/c2train (lokale Container-Disk)** statt in
  die Bucket-FUSE; das posttrain im selben Job liest von dort (CKPT_SRC=/tmp/c2train)
  — innerhalb eines Containers sind lokale Writes sofort lesbar, die FUSE
  ist fuer ckpts damit komplett aus dem kritischen Pfad.
- V2 wird als `trainpost` mit CYCLE_LR=2e-6 wiederholt (Datensatz identisch:
  deterministisch seed 42, Data-Card-Guard prueft n=4000 k=16 — Datenstage
  wird NICHT wiederholt, spart ~$6.8; die deterministische Regeneration ist
  im selftest verankert).
- Kosten: trainpost ≈ train+posttrain ≈ ~$2.9 (eine GPU, eine Abrechnung).
- Unveraendert: Varianten, Swap-Regel (amend nur bei test mean strikt > bisher
  bestes, aktuell V1 0.514, UND Ship-Regel UND base in [0.01,0.10]), Budget
  Cap $25/Guard $24, Time-Guards, HART-REGELN.

*Addendum 2026-12-08 ~12:50 CET (11:50 UTC), ft-Trainer Zyklus 2.*
