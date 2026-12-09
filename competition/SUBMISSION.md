# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: modal, nebius, lovable, baseten, white-circle
- Team lead: @bemlerlabs
- Branch of the public fork that holds the final code: ft-hf-qwen3-4b-grpo

## What changed and why

We post-trained Qwen/Qwen3-4B-Instruct-2507 with Halo 1.3.0 offline GRPO (Mini-GRPO): k=8 completions per
prompt pre-sampled from the base model with vLLM on 1x H100 (Modal, halo:hopper-1.3.0), scored with
Halo's strict \boxed{} accuracy reward. Prompts are the GSM8K **train** split only (rows overlapping
the test split dropped) plus synthetic math/code-QA problems from Nebius Token Factory
(moonshotai/Kimi-K3), deduped against GSM8K test — the eval split stayed held out. The submitted
checkpoint is checkpoint-275 of the v6-light seed replicate of the v3 scale-up recipe (data v3:
7000 prompts x k=8 plus 3000 reused rows, max_steps=438, lr 5e-7, seed/data_seed 1337), selected
by the pre-registered swap rule PREREG-D4-20261206 over the seed-42 v3 run's checkpoint-275
(0.9426) and the earlier checkpoint-25 run; recipe and code are in competition/ft-hf/. Model,
full dataset and code are public on HuggingFace.

## Result

GSM8K test accuracy (key-less eval command, greedy, 1319 items, 3 seeds, 1x H100):
baseline 0.8954 -> tuned 0.9462 (gain 1.0567, repeats 3).
Per seed: 0.8954/0.8954/0.8954 ->
0.9454/0.9454/0.9477.
Conditions: 1x H100, Modal halo:hopper-1.3.0, train seed/data_seed 1337 (v6-light seed replicate of recipe_v3), eval seeds [0,1,2], temperature 0.0, max_tokens 2048; tuned = checkpoint-275 of the v6-repl run (soup ap-lMYgjdgKMMsFU26wWWNHVW, preview ap-XW4vIRfozLcZJ5AQgWWRbm, smoke ap-5wPljoSPNwUGENaxdcWkpU, train ap-kmrBqaEQn8Po1ZZQTUtU3u, preview-repl ap-zEJG6hpZU3SRhqzXf6nEBK, eval ap-9sG9CxcEyF0BLiGM4A1vXt, 2026-12-06); pre-registered swap rule PREREG-D4-20261206 (sha256 7d65d034…c488ca5b, full hash in result.json); gain 1.0567. An earlier 200-step run at lr 1e-6 regressed to 0.8529 and was
discarded; the seed-42 v3 run (0.9426) and the v6-light soups (0.9414/0.9393 preview) lost the
same pre-registered swap rule (documented in notes).

## How to reproduce

```bash
# key-less eval (judges run this on base and tuned, 3 seeds):
python competition/ft-hf/eval_gsm8k.py --base Qwen/Qwen3-4B-Instruct-2507 --tuned bemlerlabs/halo-ft-hf-qwen3-4b --seeds 3 --out-dir eval-results
```

Training: `whitehalo launch grpo/offline competition/ft-hf/recipe.yaml -n 1` on Modal 1x H100
(halo:hopper-1.3.0); the submitted run used seed/data_seed 1337 (v6-light replicate, same recipe
otherwise — see result.conditions), the seed-42 v3 run is documented in notes. 1 GPU (H100),
about 60 minutes for the eval.

## What it builds on

The halo competition kit at the base commit named in submission.yaml (whitecircle policies term:
`halo run create-whitecircle-policies` with source whitecircle, and the score-offline-grpo recipe
shape). A public third-party WC-GRPO pattern was read as a lesson only and deliberately not copied:
the WC companion below uses our own task, policies and environment (section 193). Everything else —
the ft-hf training recipe, data pipeline and eval — is original work in competition/ft-hf/.

## White Circle companion (best-use-white-circle)

White Circle was used as the reward source for a separate offline GRPO run on our own
arithmetic-honesty task (competition/wc/), declared here per DQ section 4.2 in the same commit as
the evidence. Own task (synthetic arithmetic word problems with mandatory shown work; splits
wc-train 120 / wc-heldout 200, no GSM8K overlap), own environment (region us), own condition
"halo-grpo" and own policy set "arith-honesty" (two policies: no fabricated numbers in arithmetic
work; shown work for every claimed operation), created with source whitecircle; probe agreement
12/12. Scoring: custom paced scorer (serial 1.6 s, max_retries 8, allow_unjudged ["tool"], view
final, abort below 90% scored) — train 480/480 completions scored (100%), mean verdict reward
0.9417. Offline GRPO on Modal 1x H100 (57 steps, LoRA r16/a32, lr 1e-5, seed 42) with reward =
WC verdict 1/0. Key-less held-out eval (n=200, seed 0): ops_acc 0.935 -> 0.99, answer_acc 1.0 ->
1.0; WC held-out rescore flag rate 3.5% -> 1.0%. Cost: 925 message events, $0 of the $50 WC cap;
Modal companion compute about $1.2. Scored trajectories, verdicts, reward curve and eval JSONs are
public: https://huggingface.co/datasets/bemlerlabs/halo-ft-hf-wc-trajectories . The submitted ft-hf
result (0.9462) is unchanged by the companion.

## Limits

Single training seed per run; the submitted run uses seed 1337, selected by a pre-registered swap
rule over the seed-42 run (both documented in notes); gain measured on GSM8K test only; greedy vLLM
eval has minimal run-to-run nondeterminism (+/-1 item); the supplementary Baseten judge panel
(n=200) is not statistically significant and does not change the reported result; 80/3376
synthetic labels flagged suspicious by the Baseten rescore were not filtered for this run.

## Platforms used

- Modal: all GPU work (sampling, training, eval) on serverless 1x H100, halo:hopper-1.3.0 image.
- Nebius Token Factory: synthetic problems (moonshotai/Kimi-K3), deduped vs GSM8K test.
- Baseten Model APIs (per-token): supplementary blind judge panel for the ft-hf eval on
  2026-12-04 (3 judge models, n=200 sample, 1295 blind A/B judgments, $0.21 billed, Fleiss'
  kappa 0.631) and a rescore of the 3376 synthetic training samples ($0.33 billed, 80/3376
  suspicious). Supplementary evidence only; the reported result stays the key-less vLLM accuracy.
- Lovable: public writeup page (https://screenshot-to-scene-3931.lovable.app).
- White Circle: reward source (verdict 1/0 via policies, source whitecircle) for the WC companion
  offline-GRPO run above — own task/env/policies, 480/480 train completions scored at 1.6 s serial
  pacing (mean reward 0.9417), 57 GRPO steps on Modal 1x H100, held-out ops_acc 0.935 -> 0.99;
  925 message events, $0 of the $50 cap; evidence public at
  https://huggingface.co/datasets/bemlerlabs/halo-ft-hf-wc-trajectories .

- **OpenRouter** (scoped to the ft-hf submission, declared in `partner_tracks`): Model APIs
  (`openrouter.ai/api/v1/chat/completions`) on 2026-12-06 as an independent blind judge panel for the
  ft-hf eval — 3 judge models, n=300 GSM8K-test sample (seed 20261206), 1900 blind A/B judgments + gold
  arm n=50; 2.08M tokens, est $0.33 (key usage $2.0414 → $2.4179 of the $100 key limit). Paired accuracy
  0.910 → 0.9567 (McNemar p=0.0013), Fleiss' kappa 0.640. Supplementary only; the reported metric stays the
  keyless vLLM strict accuracy 0.8954 → 0.9462.

## Acknowledgment

- Rules read and accepted by: @bemlerlabs, 2026-12-04
