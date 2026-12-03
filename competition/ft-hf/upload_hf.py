#!/usr/bin/env python3
"""Public Hugging Face upload for the ft-hf Halo submission.

Uploads, all PUBLIC:
  * model repo    bemlerlabs/halo-ft-hf-qwen3-4b        (checkpoint + model card
    saying "for the White Circle Halo Competition" + the pipeline code)
  * dataset repo  bemlerlabs/halo-ft-hf-qwen3-4b-data   (full training jsonl +
    data card + the dataset generation code)

The token comes ONLY from the environment (HF_TOKEN):
  * inside the Modal container it is injected from the Modal secret
    "huggingface-secret";
  * locally:  HF_TOKEN=$(~/halo-work/halo-secrets.sh get hf-token) python upload_hf.py ...
    (keychain via subshell — the value is never printed, logged, or written).
The script itself never prints, logs or persists the token.

    python upload_hf.py --checkpoint /mnt/halo/ft/checkpoints/ft-hf-qwen3-4b \
        --data /mnt/halo/ft/data/ft_hf_offline_grpo.jsonl \
        --data-card /mnt/halo/ft/data/data_card.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

MODEL_REPO = "bemlerlabs/halo-ft-hf-qwen3-4b"
DATASET_REPO = "bemlerlabs/halo-ft-hf-qwen3-4b-data"
ORG_NOTE = "for the White Circle Halo Competition"

MODEL_CARD = f"""---
license: apache-2.0
tags:
  - halo
  - white-circle-halo-competition
  - ft-hf
  - grpo
  - gsm8k
---

# halo-ft-hf-qwen3-4b

Qwen/Qwen3-4B-Instruct-2507 post-trained with **Halo 1.3.0** (offline GRPO / Mini-GRPO,
strict `\\boxed{{}}` accuracy reward on GSM8K **train** only) on **1x H100 on Modal**
(`whitehalo launch grpo/offline`, recipe in `code/recipe.yaml`) — {ORG_NOTE}.

- Track: `ft-hf` (post-training, any Hub model). Cutoff 10.12.2026 23:59 CET.
- Training data: GSM8K train split + deduped Nebius-Token-Factory synthetic problems,
  fully public in `bemlerlabs/halo-ft-hf-qwen3-4b-data`. The GSM8K **test** split was
  never used for training (contamination guard: train rows overlapping test questions
  were dropped); eval is key-less on GSM8K test with 3 seeds (`code/eval_gsm8k.py`).
- Eval: judges run the committed key-less `eval_command` on the base and the tuned
  model, 3 seeds each -> `result.baseline` / `result.value`.
- Recipe/command/seed: `code/recipe.yaml`, `whitehalo launch grpo/offline`, seed 42.
- Hardware: 1x H100 (Modal, halo:hopper-1.3.0 image), ~6-10 H100-h total.
"""

DATASET_CARD = f"""---
license: apache-2.0
tags:
  - halo
  - white-circle-halo-competition
  - ft-hf
  - gsm8k
  - synthetic
---

# halo-ft-hf-qwen3-4b training data — {ORG_NOTE}

Full offline-GRPO training set (`ft_hf_offline_grpo.jsonl`): one row per prompt with
`prompt` (chat messages), `completions` (k=8 samples from the base model, vLLM),
`rewards` (Halo strict accuracy), `answer`, `source` (`gsm8k-train` or `nebius-synth`).

- GSM8K **train** split only (`openai/gsm8k:main@train`); rows whose question text
  appears in the test split were dropped (see `data_card.json`).
- `nebius-synth` rows were generated with Nebius Token Factory (daten-engineer-ft)
  and deduplicated against GSM8K test and train. `generated_with` in the manifest:
  "Nebius Token Factory: <model>".
- Eval data is GSM8K **test**, held out: `openai/gsm8k:main@test`.
- Generation/scoring code: `code/modal_ft_train.py` (stage data) + `code/eval_gsm8k.py`
  (grader). {ORG_NOTE}.
"""


def _api():
    from huggingface_hub import HfApi

    # Modal secret or keychain subshell; never printed. Strip stray whitespace —
    # a trailing space in a keychain value otherwise breaks the auth header.
    token = (os.environ.get("HF_TOKEN") or "").strip() or None
    return HfApi(token=token)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="local dir of the tuned checkpoint")
    ap.add_argument("--data", required=True, help="training jsonl (offline-GRPO rows)")
    ap.add_argument("--data-card", default="", help="data_card.json with counts/dedup stats")
    ap.add_argument("--model-repo", default=MODEL_REPO)
    ap.add_argument("--dataset-repo", default=DATASET_REPO)
    ap.add_argument("--code-dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()

    if not os.path.isdir(args.checkpoint):
        raise SystemExit(f"checkpoint dir not found: {args.checkpoint}")
    if not os.path.isfile(args.data):
        raise SystemExit(f"training data not found: {args.data}")
    if "HF_TOKEN" not in os.environ:
        print("note: HF_TOKEN not in env — public repos only work without it if already public; "
              "locally use: HF_TOKEN=$(~/halo-work/halo-secrets.sh get hf-token) python upload_hf.py ...",
              file=sys.stderr)

    api = _api()
    api.create_repo(args.model_repo, repo_type="model", private=False, exist_ok=True)
    api.create_repo(args.dataset_repo, repo_type="dataset", private=False, exist_ok=True)

    # model repo: checkpoint + card + code
    api.upload_folder(
        folder_path=args.checkpoint,
        repo_id=args.model_repo,
        repo_type="model",
        path_in_repo="",
    )
    api.upload_file(
        path_or_fileobj=MODEL_CARD.encode(),
        path_in_repo="README.md",
        repo_id=args.model_repo,
        repo_type="model",
    )
    for name in ("recipe.yaml", "modal_ft_train.py", "eval_gsm8k.py", "upload_hf.py"):
        fp = os.path.join(args.code_dir, name)
        if os.path.isfile(fp):
            api.upload_file(
                path_or_fileobj=fp,
                path_in_repo=f"code/{name}",
                repo_id=args.model_repo,
                repo_type="model",
            )

    # dataset repo: full training jsonl + card + data card + code
    api.upload_file(
        path_or_fileobj=args.data,
        path_in_repo="ft_hf_offline_grpo.jsonl",
        repo_id=args.dataset_repo,
        repo_type="dataset",
    )
    api.upload_file(
        path_or_fileobj=DATASET_CARD.encode(),
        path_in_repo="README.md",
        repo_id=args.dataset_repo,
        repo_type="dataset",
    )
    if args.data_card and os.path.isfile(args.data_card):
        api.upload_file(
            path_or_fileobj=args.data_card,
            path_in_repo="data_card.json",
            repo_id=args.dataset_repo,
            repo_type="dataset",
        )
    for name in ("modal_ft_train.py", "eval_gsm8k.py"):
        fp = os.path.join(args.code_dir, name)
        if os.path.isfile(fp):
            api.upload_file(
                path_or_fileobj=fp,
                path_in_repo=f"code/{name}",
                repo_id=args.dataset_repo,
                repo_type="dataset",
            )

    print(json.dumps({
        "model_repo": f"https://huggingface.co/{args.model_repo}",
        "dataset_repo": f"https://huggingface.co/datasets/{args.dataset_repo}",
        "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "token_used": "HF_TOKEN" in os.environ,
    }, indent=2))


if __name__ == "__main__":
    main()
