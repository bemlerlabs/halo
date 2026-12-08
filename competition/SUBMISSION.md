# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16 (revision fb3313d27dd71163eb24636a1845883489b542f2)
- Category (optimization tracks): — (post-training track)
- Reference row (optimization tracks): —
- Best-use tracks: none (partner_tracks: []; HF Jobs was pure compute, disclosed in the review report, not an allowlist partner)
- Team lead: @bemlerlabs
- Branch of the public fork that holds the final code: pushed only after Ship-GO by the main session, from local branch `ft-mistral-rtx6000pro` (1 Branch / 1 Track decision)

## What changed and why

Post-trained the BF16 release of Ministral-3-8B-Instruct-2512 with Halo 1.3.0 offline GRPO (LoRA r64/a128 on the language model's self_attn q/k/v/o, lr 1e-6, 250 steps, N=2000 prompts x k=8 base-sampled completions, seed 42) on 1x RTX 6000 PRO via HF Jobs (flavor rtx-pro-6000, image halo:blackwell-1.3.0, sdpa only, no EP, 1 GPU). The task is a fully procedural hidden-test "wire-repair" generator (p1/ft/mistralrtx/task_gen.py): corrupted settlement-wire records must be repaired to an exact no-space zero-padded canonical line; train uses 5 fault classes, the held-out test uses 5 unseen fault classes (seeds disjoint, sha256, overlap assert 0). Weak-base design: base dev is measured before data gen (target 0.3-0.6), goal gain >= 1.5x. The pipeline ports the H100 track with fix_mistral_regex=True applied from the start (root cause of its ADDENDUM-3). All of it lives in p1/ft/mistralrtx/**; the Halo kit is untouched (Kit-Gate rc=0).

## Result

Measured 2026-12-08 on 1x RTX 6000 PRO (HF Jobs rtx-pro-6000, halo:blackwell-1.3.0, sdpa, 1 GPU; eval command ~10 min): held-out test n=1000 (seeds 820000..820999, held-out v1 classes), 3 seeds, greedy, keyless — **baseline 0.046, tuned 0.322** (best ckpt checkpoint-250 by dev sweep, dev 0.765 vs base 0.1475) = **+27.6 pp, gain 7.0x, overlap 0**. Ship rule (PREREG §6): +1.0 pp AND gain >= 1.50x AND overlap 0 AND all gates green — all met, gates green at commit → **SHIP GO (push-ready)**; the push itself and the HF upload happen only in the main session after gates + GO (M5 <= 12.12. 22:30 CET). Hardware: "RTX 6000 PRO", 1 GPU. test2 (informational): 0.066 -> 0.410. Track cost cum $3.95 of $15 cap (cost_log.jsonl).

## How to reproduce

```bash
# the one command from run.command in submission.yaml (keyless, judge-rerunnable)
python p1/ft/mistralrtx/eval_task.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 --tuned bemlerlabs/halo-ft-mistralrtx-ministral8b --seeds 3 --split test --n 1000 --out-dir eval-results
```

Training command (inside the HF Jobs rtx-pro-6000 job): `uvx whitehalo==1.3.0 launch grpo/offline p1/ft/mistralrtx/recipe_mistralrtx_lora.yaml -n 1`. PREREG with sha256 sidecar: p1/ft/mistralrtx/PREREG-FT-MISTRAL-RTX-20261207.md(.sha256). Report: reviews/IMPL-FT-MISTRAL-RTX-20261207.md.

## Platforms used

Hugging Face Jobs (pure compute, not a partner track): flavor rtx-pro-6000, image public.ecr.aws/whitecircle/halo:blackwell-1.3.0, stages base_dev/smoke/data/train/sweep/eval; job IDs and costs in p1/ft/mistralrtx/cost_log.jsonl (track cap $15) and reviews/IMPL-FT-MISTRAL-RTX-20261207.md. No allowlist partner platform was used, so partner_tracks is [].
