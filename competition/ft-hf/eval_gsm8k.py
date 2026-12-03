#!/usr/bin/env python3
"""Key-less GSM8K-test eval for the ft-hf Halo submission (White Circle Halo
Competition). This is the `eval_command`: the judges run it on the BASE model and
on the TUNED model, 3 seeds each; our numbers go into result.baseline/.value.

    python eval_gsm8k.py --base Qwen/Qwen3-4B-Instruct-2507 \
        --tuned bemlerlabs/halo-ft-hf-qwen3-4b --seeds 3 --out-dir ./eval-results

Key-less by design: models and the eval dataset are PUBLIC on the HF hub, so no
API key is needed. If HF_TOKEN is present in the environment (Modal secret
"huggingface-secret" in our pipeline) it is used for the hub download; it is
never printed, logged or written anywhere. Eval data is GSM8K **test** only
(held out — training used the train split exclusively, Fakt 100).

Generation: vLLM offline LLM API when importable (our Modal eval), transformers
fallback otherwise (judge rerun on the public Halo image, which ships no vLLM).
Grading is Halo's strict accuracy reward (last \\boxed{} == answer after the GSM8K
`####` split, `,`/`$` stripped, empty never correct) — `extract_last_boxed` below
is a verbatim copy of halo/rewards/graders/matching.py and `strict_accuracy` a
verbatim mirror of halo/rewards/graders/verifiable.py:accuracy_reward, so eval
scores exactly what the GRPO accuracy term scored at training time. When the halo
package is importable (public Halo image) the originals are used directly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

SYSTEM_PROMPT = "Solve the problem step by step and put your final numeric answer in \\boxed{}."
EVAL_DATA = "openai/gsm8k:main@test"  # held out; never used for training


# --- grader: verbatim mirror of halo/rewards/graders/matching.py --------------
_BOXED_TOKEN = "\\boxed{"


def extract_last_boxed(text: str) -> str | None:
    """Content of the last balanced ``\\\\boxed{...}``, or ``None`` when none closes.

    Verbatim copy of halo.rewards.graders.matching.extract_last_boxed (braces match
    by depth; a backslash escapes the next character; one left-to-right pass).
    """
    open_braces: list[int | None] = []
    best_start = -1
    best: str | None = None

    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            if text.startswith(_BOXED_TOKEN, index):
                index += len(_BOXED_TOKEN)
                open_braces.append(index)
            elif text.startswith(_BOXED_TOKEN, index + 1):
                index += 1
            else:
                index += 2
            continue
        if char == "{":
            open_braces.append(None)
        elif char == "}" and open_braces:
            start = open_braces.pop()
            if start is not None and start > best_start and text[start:index].strip():
                best_start, best = start, text[start:index]
        index += 1

    return best


def strict_accuracy(completions: list[str], answer: str) -> list[float]:
    """Verbatim mirror of halo.rewards.graders.verifiable.accuracy_reward for
    string completions: 1.0 where the last \\boxed{} equals the ground truth."""
    gt = str(answer)
    if "####" in gt:
        gt = gt.rsplit("####", 1)[-1]
    gt = gt.strip().replace(",", "").replace("$", "")
    rewards = []
    for text in completions:
        extracted = (extract_last_boxed(text) or "").strip().replace(",", "").replace("$", "")
        rewards.append(1.0 if extracted and extracted == gt else 0.0)
    return rewards


def _halo_accuracy(completions, answer):
    """Prefer Halo's own grader when importable (identical logic, exact parity)."""
    try:
        from halo.rewards.graders.verifiable import accuracy_reward

        msgs = [[{"role": "assistant", "content": c}] for c in completions]
        return accuracy_reward(msgs, [answer] * len(completions))
    except Exception:
        return strict_accuracy(completions, answer)


# --- eval ----------------------------------------------------------------------
def load_gsm8k_test() -> list[dict]:
    import datasets

    ds = datasets.load_dataset("openai/gsm8k", "main", split="test")
    return [{"question": r["question"], "answer": r["answer"]} for r in ds]


def run_vllm(model: str, prompts: list[str], seed: int, args) -> list[str]:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        seed=seed,
    )
    sp = SamplingParams(
        n=1,
        temperature=args.temperature,
        top_p=1.0,
        max_tokens=args.max_tokens,
        seed=seed,
    )
    outs = llm.generate(prompts, sp)
    return [o.outputs[0].text for o in outs]


def run_transformers(model: str, prompts: list[str], seed: int, args) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    mdl = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    mdl.eval()
    texts = []
    bs = args.batch_size
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True).to(mdl.device)
        with torch.no_grad():
            gen = mdl.generate(
                **enc,
                max_new_tokens=args.max_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature if args.temperature > 0 else None,
                top_p=1.0,
                pad_token_id=tok.eos_token_id,
            )
        for j in range(gen.shape[0]):
            texts.append(tok.decode(gen[j][enc["input_ids"].shape[1] :], skip_special_tokens=True))
    return texts


def resolve_model_path(model: str) -> str:
    """A local output_dir may only hold a checkpoint-* subdir (save_only_model);
    resolve to the newest checkpoint-* so both forms work."""
    if os.path.isdir(model) and not os.path.isfile(os.path.join(model, "config.json")):
        cands = sorted(
            (
                os.path.join(model, d)
                for d in os.listdir(model)
                if d.startswith("checkpoint-") and os.path.isfile(os.path.join(model, d, "config.json"))
            ),
            key=lambda p: int(p.rsplit("checkpoint-", 1)[1]),
        )
        if cands:
            return cands[-1]
    return model


def eval_model(name: str, model: str, rows: list[dict], seeds: list[int], args, fallback_tokenizer_src: str | None = None) -> dict:
    from transformers import AutoTokenizer

    model = resolve_model_path(model)
    try:
        tok = AutoTokenizer.from_pretrained(model)
    except Exception as exc:
        # A saved checkpoint can miss tokenizer.json; the tuned model shares the
        # base tokenizer, so fall back to it (on HF repos the tokenizer files are
        # complete, so judges hit this only for bare local dirs).
        if fallback_tokenizer_src is None:
            raise
        print(f"[{name}] tokenizer load from {model} failed ({type(exc).__name__}); "
              f"falling back to {fallback_tokenizer_src}", flush=True)
        tok = AutoTokenizer.from_pretrained(fallback_tokenizer_src)
    convs = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": r["question"]},
        ]
        for r in rows
    ]
    prompts = [
        tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs
    ]
    if args.max_items > 0:
        prompts = prompts[: args.max_items]
        rows = rows[: args.max_items]

    use_vllm = True
    try:
        import vllm  # noqa: F401
    except Exception:
        use_vllm = False
    print(f"[{name}] model={model} items={len(prompts)} seeds={seeds} backend={'vllm' if use_vllm else 'transformers'}", flush=True)

    acc_per_seed = []
    for seed in seeds:
        runner = run_vllm if use_vllm else run_transformers
        completions = runner(model, prompts, seed, args)
        rewards = [
            _halo_accuracy([c], r["answer"])[0] for c, r in zip(completions, rows)
        ]
        acc = sum(rewards) / len(rewards) if rewards else 0.0
        acc_per_seed.append(acc)
        print(f"[{name}] seed={seed} accuracy={acc:.4f} ({int(sum(rewards))}/{len(rewards)})", flush=True)

    return {
        "model": model,
        "eval_data": EVAL_DATA,
        "n": len(rows),
        "seeds": seeds,
        "accuracy_per_seed": acc_per_seed,
        "accuracy": sum(acc_per_seed) / len(acc_per_seed) if acc_per_seed else 0.0,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "backend": "vllm" if use_vllm else "transformers",
        "keyless": True,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507", help="HF repo id or local dir of the base model")
    ap.add_argument("--tuned", default="bemlerlabs/halo-ft-hf-qwen3-4b", help="HF repo id or local checkpoint dir of the tuned model")
    ap.add_argument("--seeds", type=int, default=3, help="number of seeds (judges use 3)")
    ap.add_argument("--out-dir", default="./eval-results")
    ap.add_argument("--max-items", type=int, default=0, help="0 = all 1319 GSM8K test items")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (deterministic; seeds guard infra noise)")
    ap.add_argument("--max-tokens", type=int, default=2048, help="matches recipe max_completion_length")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--batch-size", type=int, default=16, help="transformers fallback only")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seeds = list(range(args.seeds))
    rows = load_gsm8k_test()

    baseline = eval_model("baseline", args.base, rows, seeds, args)
    value = eval_model("tuned", args.tuned, rows, seeds, args, fallback_tokenizer_src=args.base)

    with open(os.path.join(args.out_dir, "result.baseline.json"), "w") as f:
        json.dump(baseline, f, indent=2)
    with open(os.path.join(args.out_dir, "result.value.json"), "w") as f:
        json.dump(value, f, indent=2)
    summary = {
        "eval_data": EVAL_DATA,
        "seeds": seeds,
        "baseline_accuracy": baseline["accuracy"],
        "tuned_accuracy": value["accuracy"],
        "delta": value["accuracy"] - baseline["accuracy"],
        "keyless": True,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
