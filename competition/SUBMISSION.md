# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: modal, nebius, lovable, baseten
- Team lead: @bemlerlabs
- Branch of the public fork that holds the final code: ft-hf-qwen3-4b-grpo

## What changed and why

We post-trained Qwen/Qwen3-4B-Instruct-2507 with Halo 1.3.0 offline GRPO (Mini-GRPO): k=8 completions per
prompt pre-sampled from the base model with vLLM on 1x H100 (Modal, halo:hopper-1.3.0), scored with
Halo's strict \boxed{} accuracy reward. Prompts are the GSM8K **train** split only (rows overlapping
the test split dropped) plus synthetic math/code-QA problems from Nebius Token Factory
(moonshotai/Kimi-K3), deduped against GSM8K test — the eval split stayed held out. The submitted
checkpoint is checkpoint-275 of the v3 scale-up run (data v3: 7000 prompts x k=8 plus 3000 reused
rows, max_steps=438, lr 5e-7, seed 42), selected by a pre-registered swap rule over the earlier
checkpoint-25 run; recipe and code are in competition/ft-hf/. Model, full dataset and code are
public on HuggingFace.

## Result

GSM8K test accuracy (key-less eval command, greedy, 1319 items, 3 seeds, 1x H100):
baseline 0.8969 -> tuned 0.9426 (gain 1.051, repeats 3).
Per seed: 0.8976/0.8954/0.8976 ->
0.9431/0.9416/0.9431.
Conditions: 1x H100, Modal halo:hopper-1.3.0, seed 42, temperature 0.0, max_tokens 2048, 3 seeds; tuned = checkpoint-275 of the v3 run (train ap-djhmfVRJYwrUCi2UTjgA4e, eval ap-daDOdLbJ74JAYspkqNPTct, 2026-12-04); pre-registered swap rule PREREG-D-SCALEUP-20261204 (sha256 53284a3b…c6cc1, full hash in result.json); gain 1.051. An earlier 200-step run at lr 1e-6 regressed to 0.8529 and was
discarded (documented in notes).

## How to reproduce

```bash
# key-less eval (judges run this on base and tuned, 3 seeds):
python competition/ft-hf/eval_gsm8k.py --base Qwen/Qwen3-4B-Instruct-2507 --tuned bemlerlabs/halo-ft-hf-qwen3-4b --seeds 3 --out-dir eval-results
```

Training: `whitehalo launch grpo/offline competition/ft-hf/recipe.yaml -n 1` on Modal 1x H100
(halo:hopper-1.3.0), seed 42. 1 GPU (H100), about 60 minutes for the eval.

## What it builds on

Nothing (builds_on is empty): the training recipe, data pipeline and eval are original work in
competition/ft-hf/ on top of the base commit named in submission.yaml.

## Limits

Single training seed (42); gain measured on GSM8K test only; greedy vLLM eval has minimal run-to-run nondeterminism (+/-1 item); the supplementary Baseten judge panel (n=200) is not statistically significant and does not change the reported result; 80/3376 synthetic labels flagged suspicious by the Baseten rescore were not filtered for this run.

## Platforms used

- Modal: all GPU work (sampling, training, eval) on serverless 1x H100, halo:hopper-1.3.0 image.
- Nebius Token Factory: synthetic problems (moonshotai/Kimi-K3), deduped vs GSM8K test.
- Baseten Model APIs (per-token): supplementary blind judge panel for the ft-hf eval on
  2026-12-04 (3 judge models, n=200 sample, 1295 blind A/B judgments, $0.21 billed, Fleiss'
  kappa 0.631) and a rescore of the 3376 synthetic training samples ($0.33 billed, 80/3376
  suspicious). Supplementary evidence only; the reported result stays the key-less vLLM accuracy.
- Lovable: public writeup page (https://screenshot-to-scene-3931.lovable.app).

## Acknowledgment

- Rules read and accepted by: @bemlerlabs, 2026-12-04
