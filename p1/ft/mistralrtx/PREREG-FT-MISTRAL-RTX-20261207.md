# PRE-REGISTRATION — ft-mistral Track auf RTX 6000 PRO: Ministral-3-8B LoRA r64 offline GRPO via HF Jobs rtx-pro-6000 auf procedural hidden-test "wire-repair", 2026-12-07

**Status:** PRE-REGISTRIERT vor dem ersten HF-Jobs-Lauf dieses Tracks (geschrieben 2026-12-07 ~20:45 CET / 19:45 UTC, M0). Noch kein HF-Job dieses Tracks submitted (nur `--dry-run`), kein Training, kein Upload. User-GO 07.12.2026 ~21:30 CET, Fakt 204 (Plan C).
**Autor:** ft-Trainer (Halo-Team), Track `ft-mistral` (RTX-6000-PRO-Bucket). Scope dieser Session: **prepare + gates + report; KEIN Push, KEIN HF-Upload (--go), nur dry-run** — push-ready lokal vorbereiten; Push/Upload macht die Haupt-Session nach Gate-Tripel + Doppel-Freigabe + explizitem User-GO (M5 ≤ 12.12. 22:30 CET; harter Cutoff 14.12. 07:59 CET, Fakt 200). Kit-Dateien (`scripts/benchmarks/reference/**`, `tests/common/**`) unberührt (Kit-Gate rc=0). Haupt-Checkout `~/halo-private` und alle anderen Branches UNBERÜHRT — Arbeit im eigenen Worktree `~/halo-work/wt-mistral-rtx`. Die bestehende lokale Branch `ft-mistral-ministral8b-grpo @ a8824eb3` (H100, NO-GO, bleibt lokal) wird nicht angefasst; **von dieser neuen Branch `ft-mistral-rtx6000pro` wird ALLEIN entschieden, ob je eine ft-mistral-Branch gepusht wird (1 Branch / 1 Track)**.
**Dokument-Hash:** sha256 siehe Sidecar `PREREG-FT-MISTRAL-RTX-20261207.sha256` (sofort nach dem Schreiben berechnet; zitiert in `p1/ft/mistralrtx/result.json`/`eval_detail.prereg_sha256`, in `competition/submission.yaml` notes und in `reviews/IMPL-FT-MISTRAL-RTX-20261207.md`).
**Branch:** `ft-mistral-rtx6000pro`, neu ab `base_commit db5cca3f2f529557a50dc9c76d116469dfbbdb32` im Worktree `~/halo-work/wt-mistral-rtx` (`git worktree add ~/halo-work/wt-mistral-rtx -b ft-mistral-rtx6000pro db5cca3f…`). Eigene Dateien dieser Session: **`p1/ft/mistralrtx/**`, `competition/submission.yaml`, `competition/SUBMISSION.md`, `reviews/IMPL-FT-MISTRAL-RTX-20261207.md`** — nichts anderes. (Root `result.json` existiert auf db5cca3f nicht und ist nicht in der eigenen-Dateien-Liste; die Track-Result-Datei liegt in `p1/ft/mistralrtx/result.json` und wird von der Haupt-Session beim Push nach `result.json` gespiegelt — Gate 4 vergleicht In-Dir-result.json == manifest.result.)

---

## 1. Hypothese

Offline GRPO (Mini-GRPO: k=8 Completions pro Prompt, einmalig vom Base gesampelt, Reward = strenger programmatischer Grader des procedural Tasks) mit **LoRA r64/a128 auf q/k/v/o des language_model** von **Ministral-3-8B-Instruct-2512 (BF16)** verbessert die held-out Task-Accuracy des Base Models um **mindestens +1,0 pp UND mindestens 1.50×** auf dem vollen hidden Test (n=1.000, 3 Seeds, greedy, keyless, judge-rerunnable eval_command) — gemessen auf **1× RTX 6000 PRO (96 GB)**. Hebel (Fakt 204 §3): **weak base** — Task-Design so, dass base dev ≈ 0.3–0.6 (Cross-Task-Bar im Bucket: Anandb71 0→0.9583 absolut auf RTX 6000 PRO; hohe Ratios kommen von schwachem Base, nicht von mehr Training — unser H100-Track: base 0.707 → nur 1.0293×, NO-GO). Ziel gain ≥ 1.5× via weak base. P(win vs Anandb71-Bar) wird im Report ehrlich abgeschätzt.

## 2. Modell, Hardware & Kit-Referenz

- **Model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16`, revision `fb3313d27dd71163eb24636a1845883489b542f2` (~17.8 GB bf16, 8.92B params, `Mistral3ForConditionalGeneration`; ~16 GB — passt auf 1× RTX 6000 PRO 96 GB mit LoRA r64 + gradient checkpointing). Das Klartext-Repo `mistralai/Ministral-3-8B-Instruct-2512` (FP8) wird NICHT genutzt.
- **Compute: HF Jobs** (erlaubte Compute-Quelle, deklarationslos — README: „your own, or one from Modal or HuggingFace Jobs“; Allowlist-Partner sind nur die 7 — HF ist keiner, reine Credit-Nutzung laut Terms §3.2 zulässig, Fakt 123): **hardware flavor `rtx-pro-6000` ($0.0458/min = $2.75/h, 1× RTX PRO 6000 96 GB, 23 vCPU, 256 GB RAM, 475 GB disk — `hf jobs hardware` verifiziert 2026-12-07), Image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`** (HF cookbook PR #275 mapped rtx-pro-6000→blackwell-1.3.0; human-docs/huggingface-jobs.md „RTX PRO 6000“; arbitrary docker image + command = das IMPL-E2-Muster). Wir haben HF Jobs bereits genutzt (IMPL-E/IMPL-E2, cpu-xl).
- **Constraints (rules-gpu, human-docs/supported-matrix.md:29):** RTX PRO 6000 Blackwell (cc 12.x) → `halo:blackwell` image, **`attn_implementation: sdpa` ONLY** (auto-FA4 läuft nicht auf cc 12.x; flash_attention_2 wäre auch erlaubt, wir nehmen sdpa), **kein EP** (DeepEP braucht NVLink), **1 GPU** plain FSDP2. **„not validated“** — dokumentiert: keine Halo-Validierung auf der Karte, unsere Messung ist die Evidenz.
- **Kit-Referenzen (read-only):** `agent-docs/models/ministral3.md` (dense mistral3 composite; LoRA per Regex auf das language_model — Namensliste würde auch 168 Pixtral-Module matchen; `use_liger_kernel: false`), `examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml`, `human-docs/huggingface-jobs.md`.
- **In-Job:** `/workspace` = publiziertes Halo 1.3.0 im Image; Pipeline-Dateien kommen als base64-tar im Job-Command (Branch ist lokal only — das base64-Patch-Muster aus IMPL-E2) nach `/ft`; `uvx whitehalo==1.3.0 launch grpo/offline /ft/recipe_mistralrtx_lora.yaml -n 1` (whitehalo im Job via uvx, `HALO_IN_CONTAINER=1`, `PYTHONPATH=/workspace`); Env `HF_HOME=/outputs/hf` (bucket volume `hf://buckets/bemlerlabs/halo-runs:/outputs`, Persistenz über Jobs hinweg), `--secrets HF_TOKEN` (name-only Wiring; Wert nur via Keychain-Subshell `security find-generic-password -s "halo/hf-token" -w` in die Env des hf-CLI-Prozesses, nie gedruckt/geloggt).
- **fix_mistral_regex=True von Anfang an** (Rootcause des H100-Tracks, ADDENDUM-3 dort: ohne Flag tokenisiert transformers 5.x `[/INST]` als id 1093 statt 4 → base antwortet `</s>`, dev acc 0.0): eval/gen laden `AutoTokenizer.from_pretrained(..., fix_mistral_regex=True)`; für den Train-Seiten-Tokenizer (halo lädt ohne kwargs) patcht Stage `fixsnap` die **gecachte Snapshot**-`tokenizer_config.json` im Bucket-HF_HOME auf `"fix_mistral_regex": true` (Original als `.bak` gesichert; Hub-Repo und Kit unberührt).
- **Gen/Eval-Backend: transformers + sdpa** (ADDENDUM-1 des H100-Tracks: vLLM 0.32 hängt auf der mistral3-VLM-Arch; ADDENDUM-2: eager decode zu langsam → auf Blackwell sdpa, das ist ohnehin rules-gpu-Vorgabe).

## 3. Exakte Daten — procedural hidden-test Task „wire-repair" (EIGENE Implementierung)

Vollständig procedural, seed-parameterisiert, contamination-frei by construction; `p1/ft/mistralrtx/task_gen.py` ist der einzige Generator (committed, keyless, rerunnable, `selftest` grün). **Neue Domain + neue Seed-Familien** gegen den H100-Track (statement-repair, seeds 5xxxxx/6xxxxx/7xxxxx — dort lokal, NO-GO): hier **8xxxxx/9xxxxx**.

- **Item:** kanonischer 5-Feld Settlement-Wire-Record `wire_id,asset,amount_sats,block,status`; **kanonische Antwort = EXAKTER, leerzeichen-freier, zero-gepaddeter Pipe-String** `W-<6hex>|<ASSET>|<amount %010d>|<block %08d>|<STATUS>` (z. B. `W-a1b2c3|BTC|0000123456|00881234|CONFIRMED`) — Weak-base-Hebel: das Base schreibt typischerweise ` | ` mit Spaces / unpadded und landet damit falsch. Ein Item = kanonischer Record + genau **eine** injizierte Fault-Klasse → korrupte Zeile; Ground Truth = kanonische Zeile.
- **Train-Fault-Klassen (5, gesehen):** `amount_scientific` (1.234567e6), `amount_hex` (0x…), `asset_case` (lowercase), `status_abbrev` (CNF/PND/RJX/SET), `extra_spaces` (" | " mit Spaces).
- **Held-out v1 (5, NUR im test = SHIP split):** `field_permute` (Felder rotiert; an kanonischer Breite/Form erkennbar), `amount_decimal` ("123.45" = major → ×100), `amount_words` (ausgeschriebene Zahl), `comma_separated` (Komma statt Pipe), `over_padded` (14/12 statt 10/8 Breite).
- **Held-out v2 (3, test2 informational):** `two_faults`, `amount_symbol` ("BTC 123.45"), `status_case` (lowercase).
- **Reparatur-Regeln (im system prompt voll spezifiziert, eindeutig):** kanonische Feldreihenfolge; asset ∈ [BTC,ETH,SOL,USDT,XRP] uppercase; amount_sats positiver int in sats, 10-stellig zero-gepadded (Dezimalstring ×100; scientific/hex/Wörter = der denoted int; Asset-Präfix/Suffix streichen); block 8-stellig zero-gepadded; status ∈ [CONFIRMED,PENDING,REJECTED,SETTLED] uppercase (Abbrev expandieren, lowercase → uppercase); keine Spaces. Antwort: NUR den reparierten Record in `\boxed{}`.
- **Reward (strict):** `extract_last_boxed` (verbatim Halo-Mirror) → strip → **exakter String-Match** gegen die kanonische Zeile → 1.0/0.0.
- **Splits (disjointe Seed-Familien):** train seeds `800000..800000+N-1` (N=2000), dev `810000..810399` (n=400, train classes; base-dev + sweep), **test** `820000..820999` (n=1000, held-out v1 — SHIP split), test2 `830000..830999` (n=1000, held-out v2), smoke `960000..960063` (n=64). Overlap train↔dev↔test↔test2↔smoke = 0 by construction + sha256 je Item + expliziter Hash-Check in data stage UND eval (assert 0).
- **Data stage:** N=2000 train-Prompts × k=8 Completions vom BASE via transformers+sdpa (temp 1.0, top_p 1.0, max_tokens 256, seed 42, batch 24, fix_mistral_regex=True), Rewards via `task_gen.grade`. Output `/outputs/ft-mistralrtx/data/ft_mistralrtx_offline_grpo.jsonl` + `data_card.json` + Marker (bucket volume). Row-Shape = OfflineGRPOConfig-Contract `{"id","prompt","completions","rewards","answer","source"}`.
- **Assertions:** eindeutige ids; 0 Overlap (Hash); jede Row genau k Completions/Rewards; mean_reward plausibel ∈ [0.05, 0.95] (sonst KS-1).
- **Base-dev FIRST (Fakt 204 §3):** Stage `base_dev` misst **base dev n=400 seed 0 greedy BEVOR data gen**; Ziel base ∈ [0.3, 0.6]; KS-1-Gate [0.2, 0.75]; **base > 0.7 → Task härter machen** (z. B. strengeres Format) vor data gen. Usefulness des Tasks dokumentiert im Report (domänen-spezifische Format-Reparatur, nützlich für Settlement-Parsing).

## 4. Training (Rezept `p1/ft/mistralrtx/recipe_mistralrtx_lora.yaml`)

Port von `p1/ft/mistral/recipe_mistral_lora_c2.yaml` (H100 cycle 2) — Änderungen: attn `eager`→**`sdpa`** (rules-gpu), Image blackwell-1.3.0, Output/Dataset auf `/outputs/ft-mistralrtx/...` (bucket), Rest identisch:

| Parameter | Wert |
|---|---|
| model_name_or_path / model_revision | `mistralai/Ministral-3-8B-Instruct-2512-BF16` / `fb3313d27dd71163eb24636a1845883489b542f2` |
| attn_implementation / use_liger_kernel | **`sdpa`** / `false` |
| use_peft / lora_r / lora_alpha / lora_dropout | `true` / 64 / 128 / 0.0 |
| lora_target_modules | `'.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)'` |
| loss/advantage/kl/formulation | dapo / quantile_norm / 0.0 / prob_weighted |
| drop_degenerate_groups / use_chunked_grpo_logprobs | true / true |
| batch | per_device 2 × accum 8 = 16 Gruppen/Step |
| learning_rate / scheduler / warmup | **1.0e-06** / cosine / 0.03 |
| seed / data_seed | 42 / 42 |
| max_prompt_length / max_completion_length | 512 / 256 |
| gradient_checkpointing | true |
| max_steps | **250** (N=2000×k=8, 16/Step → 2 Epochen; Track-Vorgabe ~250–300) |
| save_strategy / save_steps / save_only_model | steps / 25 / true → ckpts {25..250} |
| output_dir | `/outputs/ft-mistralrtx/checkpoints/ft-mistralrtx-ministral8b-lora` |
| report_to / logging | `[]` / steps 1 (keyless) |

Launch (im Job): `uvx whitehalo==1.3.0 launch grpo/offline /ft/recipe_mistralrtx_lora.yaml -n 1`.

## 5. Stage-Reihenfolge (HF Jobs) & Kill-Switches

1. **`ensure_bucket`** (cpu-basic, $0.01/h): `hf buckets create halo-runs --private` (idempotent; nur im Submit-Modus).
2. **`prefetch`** (cpu-xl): BF16-Snapshot (17.8 GB) in bucket HF_HOME cachen.
3. **`fixsnap`** (cpu-xl): gecachten Snapshot-Tokenizer auf `fix_mistral_regex:true` patchen (ADDENDUM-3-Rootcause, hier von Anfang an).
4. **`base_dev`** (rtx-pro-6000): BASE dev n=400 seed 0 greedy → baseline_dev (VOR data gen; §3).
5. **`smoke`** (rtx-pro-6000): 64 smoke-Items, Dummy-Completions gemischte Rewards, `max_steps=5, save_strategy=no` → rc=0 + t_step (Fakt 104).
6. **`data`** (rtx-pro-6000): §3 — 2.000 Prompts × k=8, overlap-assert 0, mean_reward ∈ [0.05,0.95].
7. **`train`** (rtx-pro-6000): voller Run, 250 steps, save_steps 25, sdpa, 1 GPU.
8. **`merge`** (cpu-xl): pro ckpt `python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir <ck> --output_dir /outputs/ft-mistralrtx/merged/<n> --device_map cpu`.
9. **`sweep`** (rtx-pro-6000): base dev + jedes merged ckpt dev n=400 seed 0 greedy → `sweep.json`, best ckpt.
10. **`eval`** (rtx-pro-6000): `python3 /ft/eval_task.py --base <BF16> --tuned <best merged> --seeds 3 --split test --n 1000` greedy keyless → summary.json + SHIP RULE; zusätzlich test2 informational.
11. **`dryupload`** (cpu-basic): Upload-Skript **--dry-run only** (nie --go in dieser Session).

**Kill-Switches (strikt, pre-stated):**
- **KS-1 08.12.2026 12:00 CET:** smoke rc=0 auf rtx-pro-6000 + data mean_reward plausibel + **base dev ∈ [0.2, 0.75]** + overlap 0, sonst ABORT (keine weiteren GPU-Runs).
- **KS-2 10.12.2026 12:00 CET:** best ckpt auf dev (seed 0, n=400) ≥ baseline_dev + 3 pp, sonst ABORT ohne full eval.
- **Keine GPU-Runs nach 11.12.2026 12:00 CET** (hart im Runner: NO_GPU_AFTER = 2026-12-11 11:00 UTC).
- **Push-Slot M5 ≤ 12.12. 22:30 CET** (nur Haupt-Session mit Gates + GO; harter Cutoff 14.12. 07:59 CET).

Milestones: **M0 PREREG heute Abend (07.12.)** · M1 ≤ 08.12. 12:00 (KS-1) · M2 ≤ 09.12. 18:00 · M3 ≤ 10.12. 12:00 (KS-2) · M4 ≤ 11.12. 18:00 · M5 Push ≤ 12.12. 22:30 (Haupt-Session mit Gates+GO).

Job-IDs, Start/Ende UTC, `durations.total_secs` × $2.75/3600 pro GPU-Job (cpu: $1.00/h) in `cost_log.jsonl` (jede Run, auch Fehlschläge — kein Cherry-Picking) + Report; Job-Logs lokal gespiegelt nach `~/halo-research/p1/ft/mistralrtx/`.

## 6. SHIP-REGEL (strikt, pre-deklariert) — GO/NO-GO

**Push-ready (SHIP GO) nur wenn ALLE Punkte erfüllt:**
1. keyless full eval auf held-out **test n=1.000** (seeds 820000..820999, held-out v1), **3 Seeds [0,1,2], greedy, judge-rerunnable eval_command** (`python p1/ft/mistralrtx/eval_task.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 --tuned <ckpt> --seeds 3 --split test --n 1000 --out-dir eval-results`): **mean(tuned) − mean(baseline) ≥ +1.0 pp**, UND
2. **gain = mean(tuned)/mean(baseline) ≥ 1.50×**, UND
3. **Overlap = 0** (im eval geloggt), UND
4. Baseline-Sanity: mean baseline ∈ [0.05, 0.98], UND
5. alle Gates grün: Kit-Gate rc=0 (`git diff --quiet db5cca3f -- scripts/benchmarks/reference/ tests/common/`), Key-Scan über `git show` 0 Treffer (Pattern + alle Keychain-Werte via Subshell, counts only), Manifest-YAML parse-clean + Key-Set == Template + `base_commit == db5cca3f` + `partner_tracks == []` + **`run.hardware == "RTX 6000 PRO"` exakt aus dem Enum** + `result.json == manifest.result`, alle geänderten Dateien < 10 MB.

**Sonst NO-GO:** Branch bleibt lokal, `final_review: false`, KEIN Push (Präzedenz ft-gpt-oss a68bda99 und ft-mistral-ministral8b-grpo a8824eb3), ehrlicher Report in `reviews/IMPL-FT-MISTRAL-RTX-20261207.md`.

## 7. Eval-Protokoll (keyless, judge-rerunnable)

`python p1/ft/mistralrtx/eval_task.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 --tuned <HF-Repo oder lokaler Pfad des gemergten best ckpt> --seeds 3 --split test --n 1000 --out-dir eval-results`
- keyless: Base/Tuned public auf HF, Eval-Set deterministisch aus committed Generator `task_gen.py` (held-out seeds 820000..820999) — kein Download außer Model-Weights, keine Keys, `--report_to=none` äquivalent. Backend transformers + sdpa (vLLM 0.32 hängt auf dieser VLM-Arch; sdpa = rules-gpu), `fix_mistral_regex=True` kodifiziert.
- held-out n=1.000, greedy temp 0.0, max_tokens 512, seeds [0,1,2], Grader = `task_gen.grade`. Overlap-Check gegen train + andere eval splits im Eval (assert 0).
- Chat-Render: hub-eigener Template des Checkpoints, train==serve.

## 8. Budget & Kosten-Logging

- **Cap ~$15.00 HF für den Track** (rtx-pro-6000 $2.75/h sekündlich aus HF-Credits; Gesamt-HF-Budget $150 + 150 Cr, Fakt 204). Pre-Stage-Guard: kumuliert ≥ **$14.50** → keine weiteren GPU-Stages (hf_jobs_runner.py, exit 3). Keine GPU-Runs nach 11.12. 12:00 CET unabhängig vom Budget.
- Kosten = `hf jobs inspect` `durations.total_secs` × $2.75/3600 (GPU) bzw. $1.00/3600 (cpu-xl) pro Stage in `cost_log.jsonl`.
- Erwartung (96 GB Karte, sdpa): prefetch/fixsnap ≈ $0.1 · base_dev ≈ $0.5–1 · smoke ≈ $0.3 · data ≈ $2–4 · train ≈ $2–4 · merge ≈ $0.2 · sweep ≈ $1–2 · eval ≈ $2–4 → **Summe ≈ $8–14**, Reserve für einen Cycle nur wenn KS-1/KS-2 grün und Zeit vor 11.12. 12:00.

## 9. Guardrails

Keine Keys in Dateien/Chat/Logs (Keychain nur via Subshell `security find-generic-password -s "halo/<name>" -w`; Key-Scan (Pattern-Set + alle Keychain-Werte, counts only) vor jedem Commit; HF_TOKEN im Job nur als `--secrets HF_TOKEN` name-only). Kein Push, keine HF-Uploads (Upload-Skript nur --dry-run). Kit-Dateien unberührt. Task vollständig procedural — kein externer Datensatz, keine Web-Daten. **`partner_tracks: []`** — HF Jobs ist reine Compute-Nutzung, deklarationslos (nicht in der 7er-Allowlist); Offenlegung im Writeup/Report (welche Jobs, IDs, Kosten). Eigene Dateien nur `p1/ft/mistralrtx/**`, `competition/submission.yaml`, `competition/SUBMISSION.md`, `reviews/IMPL-FT-MISTRAL-RTX-20261207.md`. Nichts nach Cutoff 14.12. 07:59 CET (hart). Freeze der anderen Branches läuft parallel in der Haupt-Session — nie anfassen.

---
*Pre-registriert 2026-12-07 ~20:45 CET (19:45 UTC) vom ft-Trainer, Track ft-mistral @ RTX 6000 PRO. Hash: siehe `PREREG-FT-MISTRAL-RTX-20261207.sha256`.*
