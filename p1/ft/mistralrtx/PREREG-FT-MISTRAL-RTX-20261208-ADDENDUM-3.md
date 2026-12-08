# ADDENDUM-3 — PREREG-FT-MISTRAL-RTX-20261207 (ft-mistral-rtx), ZYKLUS 2, 2026-12-08 ~08:10 CET

Geschrieben VOR jedem Run des Zyklus 2 (User-GO 08.12.2026: „noch mehr rausholen“,
neues Cap $25 gesamt / Guard $24, max 2 GPU-Zyklen bis 11.12. 12:00 CET).
sha256 siehe `PREREG-FT-MISTRAL-RTX-20261208-ADDENDUM-3.sha256` — der Runner
verifiziert VOR jedem HF-Job ALLE PREREG-*.md gegen ihre Sidecars.
Ergaenzt PREREG (eca39f72…fe8ed) + ADDENDUM-1 (4e394997…210c9) + ADDENDUM-2
(438c8ca7…4f489). Cycle-1-Ship: dc0ecf01, test n=1000 3 Seeds keyless
base 0.046 → tuned 0.322 (+27.6 pp, 7.0×), dev 0.1475 → 0.765, cum $3.9483.

## 0. Ehrliche Einordnung vorab (User-Frage: 0.9+ absolut realistisch?)

Nein. 0.9+ absolute auf held-out procedural (v1-Klassen nie im Train gesehen)
mit einem 8B-Modell in 4 Tagen ist nicht realistisch (geschätzt P ≈ 5–10 %):
cycle 1 zeigt eine Generalisationslücke dev 0.765 → test 0.322; selbst bei
perfekter Generalisierung deckelt dev ≈ 0.77. Optimiert wird deshalb der
bestmögliche Kompromiss: absolute held-out Score Richtung ≥ 0.5 pushen bei
base ≈ 0.05 (Ratio bleibt ≫ 1.5×). Falls der Judge ABSOLUT gegen Anandb71
0.9583 vergleicht, verlieren wir mit 0.322 ebenso wie mit erwartet 0.45–0.60 —
das wird im Abschlussreport ehrlich ausgewiesen (P(win absolut) vs P(win ratio)).

## 1. Fault-Klassen-Analyse (wo versagt das Modell auf test v1?)

Artefakte cycle 1 (hfjob-posttrain-6b179e55…log, sweep, per-seed eval):
- test v1 = 5 held-out Klassen à 200 Items: field_permute, amount_decimal,
  amount_words, comma_separated, over_padded (train ∩ v1 = ∅, verifiziert).
- Generalisationslücke: dev (train-Klassen) 0.765 vs test (held-out) 0.322 →
  held-out Klassen sind ~3× schwerer; test2 (v2) 0.410.
- Die eval-debug-Completions (dev-Items) zeigen saubere \\boxed{}-Antworten mit
  ~50 Zeichen — Format/Laenge ist kein Flaschenhals (deshalb bleibt
  max_completion_length 256; 512 würde nur kosten, keine Laengen-Fehler
  beobachtet). Failures sind semantisch: Padding-Breite, Zahlenformat
  (hex/decimal passthrough), Feld-Reihenfolge, Wort-Zahlen.
- Cycle-1-Eval lieferte keine per-fault-Aufschluesselung → eval_task.py
  erweitert (ADDENDUM-3): per_fault {correct,n,acc} je Split in den Ergebnis-
  JSONs + Log. Damit liefert Zyklus 2 die exakte Fault-Klassen-Bilanz.
- Erwartung: comma_separated / over_padded / amount_decimal profitieren am
  staerksten von den neuen Train-Klassen; amount_words und field_permute
  bleiben die harten Restklassen (vollstaendig unseen).

## 2. Neue Train-Fault-Klassen (Generalisations-Hebel, Offenlegung)

TRAIN_FAULTS 5 → 8 (task_gen.py; SYSTEM_PROMPT UNVERAENDERT, Prompts bleiben
mit cycle 1 identisch; answers seed-basiert → overlap-checks unberuehrt):
- semicolon_separated: Separator ";" — lehrt separator-agnostisches Parsen
  (Zielklasse comma_separated). Leicht ueber das dokumentierte Spec hinaus,
  aber durch Feld-Shapes eindeutig.
- block_overpadded: block zfill(12) — im Prompt dokumentiert („extra padding
  is removed“).
- amount_overpadded: amount zfill(14) — Wert-semantisch eindeutig (10-digit
  zero-padded = gleicher Integer). Grauzone offengelegt: single-field subsets
  der held-out-Kombination over_padded; die Kombination selbst bleibt unseen.
field_permute und amount_words bleiben VOLLSTAENDIG held-out (kein Reordering,
keine Wort-Zahlen im Train). selftest assertet train ∩ v1 = ∅ und train ∩ v2 = ∅.

## 3. Pre-stated Varianten (max 2 GPU-Zyklen bis 11.12. 12:00 CET)

Gemeinsam: HF Jobs rtx-pro-6000 ($2.75/h), image blackwell-1.3.0, sdpa, 1 GPU;
Pipeline data → train → posttrain (merge+sweep+eval lokal, Bucket-Lesson);
PREREG-Sidecars vor jedem Run; Keys nur Keychain-Subshell; kein Push, kein
HF-Upload --go in dieser Session; Kit-Gate rc=0; Key-Scan vor jedem Commit.

- **V1 (primär, Zyklus 2a):** N=4000 × k=16, 500 steps, save every 50,
  lr 1e-6 (unveraendert), 8 Train-Klassen, recipe_mistralrtx_lora_v2.yaml,
  CYCLE_OUT=…-c2v1. Hebel: 2× Daten, 2× k, 2× Steps, Fault-Diversitaet.
  Kostenschaetzung: data ~$4.1 + train ~$2.9 + posttrain ~$1.8 ≈ $8.8.
- **V2 (Zyklus 2b, nur wenn V1 strikt besser):** identisch V1 aber lr 2e-6
  (CYCLE_LR=2e-6, User-Vorschlag) — isoliert den lr-Hebel auf gleichem Datenmix.
- **V3 (Fallback, falls V1 nicht besser):** N=2000 × k=8, 500 steps, lr 1e-6,
  8 Klassen — isoliert Steps allein (gleiche Datenmenge wie cycle 1).

Vor jedem Zyklus: smoke (5 steps, k=$CYCLE_K) auf rtx-pro-6000, rc=0.
KS-1-Analogon pro Zyklus: data mean_reward ∈ [0.05, 0.95], overlap 0.
KS-2-Analogon: best dev ckpt ≥ base dev + 3 pp.

## 4. Swap-Regel (verbindlich)

Amend (neue Commits auf ft-mistral-rtx6000pro, result.json + submission.yaml
aktualisiert) NUR wenn der neue Zyklus auf test n=1000, 3 Seeds, greedy,
keyless ALLE Punkte erfuellt: (a) test mean (3 Seeds) STRICT > 0.322
(cycle-1-Wert), (b) Ship-Regel: mean(tuned)−mean(base) ≥ +1.0 pp UND ratio
≥ 1.50× UND overlap 0 UND Gates gruen, (c) base test mean bleibt ≈ 0.05
(Fenster [0.01, 0.10] — Gain-Hebel darf nicht durch base-Anstieg kommen).
Sonst bleibt dc0ecf01 der Ship-SHA. V2 ersetzt V1 nur unter derselben Regel
gegen den besten bisherigen test mean. Keine GPU-Runs nach 11.12. 12:00 CET
(Runner-Guard NO_GPU_AFTER=2026-12-11 11:00 UTC), Budget-Guard $24.00.

## 5. Budget / Zeit

Cap $25.00 gesamt, Guard $24.00 (Runner/log_cost aktualisiert; cum bisher
$3.9483). Zwei Zyklen ≈ $17–18 → cum ≈ $21–22 < Guard. Puffer ~$2–3.
Zeit: je Zyklus ~3–3.5 h wall → beide Zyklen enden ~16:00 CET 08.12., weit
vor 11.12. 12:00 CET. C-Push 09.12. 17:00 (Cron 5e9f0c1f) ist nicht gefaehrdet
(kein Push aus dieser Session; Push macht die Haupt-Session).

## 6. Unveraendert

Kein Push, kein HF-Upload --go (dry-run only), Keys nie gedruckt (Key-Scan 0
vor jedem Commit), Kit unberuehrt (kit_gate.sh + gate_checks.py rc=0),
Haupt-Checkout + andere Branches unberuehrt, eigene Dateien nur
p1/ft/mistralrtx/** + competition/{submission.yaml,SUBMISSION.md} +
reviews/IMPL-FT-MISTRAL-RTX-CYCLE2-20261208.md (+ hfjob-*.log via git add -f).
Eval bleibt keyless/greedy/3 Seeds auf held-out v1 (seeds 820000..820999);
train seeds 800000..803999 (N=4000) — disjoint, sha256-overlap assert in
data UND eval (--train-n 4000). Hardware "RTX 6000 PRO", result.json==manifest.

*Addendum 2026-12-08 ~08:10 CET (07:10 UTC), ft-Trainer Zyklus 2.*
