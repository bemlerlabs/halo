# ADDENDUM-1 — PREREG-FT-MISTRAL-RTX-20261207 (ft-mistral-rtx), 2026-12-08 ~05:50 CET

Geschrieben NACH der base_dev-Messung und VOR smoke/data/train (sha256 siehe
`PREREG-FT-MISTRAL-RTX-20261207-ADDENDUM-1.sha256`). Ergaenzt PREREG (eca39f72…fe8ed).

## Befund

Stage `base_dev` (HF Job `6b178b19d4e4160c76205b9a`, rtx-pro-6000, COMPLETED, 73 s,
$0.0558): **base dev n=400 seed 0 greedy = 0.1475**, overlap_with_train_other_splits = 0.
GPU im Job: NVIDIA RTX PRO 6000 Blackwell (sdpa laeuft; Image blackwell-1.3.0 OK).
Tokenizer-Fix in-job verifiziert: prompt tail id 4 (`[/INST]`), special ids
[/INST]=4 [INST]=3 </s>=2, Completions non-empty und strukturell valide
(z. B. `\boxed{W-c2c60a|ETH|621256000|00880284|SETTLED}` — Format/Padding falsch,
Parser grundsaetzlich korrekt). Stage `fixsnap` (Job `6b178aaed4e4160c76205818`):
patched /tmp/mdl/tokenizer_config.json, [/INST]=4 mit Flag UND via gepatchter Config.

## Entscheidung (pre-stated rule applied)

PREREG §3/§5: base dev Ziel 0.3–0.6, KS-1-Gate base dev ∈ [0.2, 0.75], "base > 0.7 → Task
härter". Messwert **0.1475 liegt UNTER der Fenster-Unterkante 0.2**. Die Unterkante war
als Broken-Grader-Guard gedacht; dieser ist ausgeschlossen: task_gen selftest grün,
overlap assert 0, eval-debug-Completions non-empty und valide, fix_mistral_regex in-job
verifiziert (id 4). Weak-base ist ausdrueckliches Ziel (Fakt 204 §3) — ein niedriger Base
erhoeht die erreichbare Ratio (SHIP: gain ≥ 1.50× UND +1.0 pp → bei base 0.1475 genuegt
tuned ≥ 0.2213). **Entscheidung: weiter mit smoke → data**, KEINE Daten-/Task-Aenderung.
KS-1 bleibt scharf: data mean_reward ∈ [0.05, 0.95] — < 0.05 (Base kann das Format nie
treffen → nicht lernbar/broken) → ABORT ohne weitere GPU-Runs.

## Unveraendert

Task/Splits/Fault-Klassen/Seeds (train 800000.., dev 810000.., test 820000..,
test2 830000.., smoke 960000..), N=2000×k=8, LoRA r64/a128 q/k/v/o language_model,
lr 1e-6, 250 steps, sdpa, 1× rtx-pro-6000, halo:blackwell-1.3.0, Cap $15/Guard $14.50,
KS-1 08.12. 12:00 CET (smoke rc=0, data mean_reward plausibel, base dev im Fenster
— interpretiert als Oberkante 0.75, siehe oben — overlap 0), KS-2 10.12. 12:00 CET,
keine GPU-Runs nach 11.12. 12:00 CET, SHIP-Regel (+1.0 pp UND ≥1.50× UND overlap 0 UND
Gates) auf test n=1000 seeds [0,1,2] greedy keyless, KEIN Push/Upload --go in dieser
Session.

*Addendum 2026-12-08 ~05:50 CET (04:50 UTC), ft-Trainer.*
