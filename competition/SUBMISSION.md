# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: modal, nebius, lovable
- Team lead: @bemlerlabs
- Branch of the public fork that holds the final code: ft-hf-qwen3-4b-grpo

## What changed and why

We post-trained Qwen3-4B-Instruct-2507 with Halo 1.3.0 offline GRPO (Mini-GRPO): k=8 completions per
prompt pre-sampled from the base model with vLLM on 1x H100 (Modal, halo:hopper-1.3.0), scored with
Halo's strict \boxed{} accuracy reward. Prompts are the GSM8K **train** split only (rows overlapping
the test split dropped) plus 3376 synthetic math/code-QA problems from Nebius Token Factory
(moonshotai/Kimi-K3), deduped against GSM8K test — the eval split stayed held out. Recipe:
competition/ft-hf/recipe.yaml, launched with `whitehalo launch grpo/offline` from the private copy
(max_steps=50, lr 5e-7, seed 42). Model, full dataset and code are public on HuggingFace.

## Result

GSM8K test accuracy (key-less eval command, greedy, 1319 items, 3 seeds, 1x H100):
baseline 0.8956 -> tuned 0.9363 (checkpoint-25). Per seed: 0.8969/0.8954/0.8946 -> 0.9363/0.9363/0.9363.
An earlier 200-step run at lr 1e-6 regressed to 0.8529 and was discarded (documented in notes).

## How to reproduce

```bash
# training (Modal 1x H100, halo:hopper-1.3.0):
whitehalo launch grpo/offline competition/ft-hf/recipe.yaml -n 1
# key-less eval (judges run this on base and tuned, 3 seeds):
python competition/ft-hf/eval_gsm8k.py --base Qwen/Qwen3-4B-Instruct-2507 \
  --tuned bemlerlabs/halo-ft-hf-qwen3-4b --seeds 3 --out-dir eval-results
```

## Platforms used

- Modal: all GPU work (sampling, training, eval) on serverless 1x H100, ~3 H100-h.
- Nebius Token Factory: 3376 synthetic problems (moonshotai/Kimi-K3), deduped vs GSM8K test.
- Lovable: public writeup page (https://screenshot-to-scene-3931.lovable.app).
