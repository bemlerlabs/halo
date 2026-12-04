"""WC companion pipeline on Modal (ft-hf branch, White Circle Halo Competition,
cutoff 10.12.2026 23:59 CET). NO keys in this file: HF_TOKEN comes from the Modal
secret "huggingface-secret"; the White Circle key is NEVER sent to Modal — scoring
runs locally (score_wc_paced.py), only the scored jsonl goes onto the volume.

Stages (local entrypoint --stage):
  gen    = sample k completions per wc-train problem from the BASE model (vLLM,
           1x H100) -> /mnt/halo/wc/data/trajectories_raw.jsonl (+ wc_train.json,
           wc_heldout.json ground truth)
  train  = whitehalo launch grpo/offline /wc/wc_recipe.yaml (1x H100, our private
           halo copy at /workspace) on /mnt/halo/wc/data/wc_scored.jsonl, whose
           rewards are the WC verdicts 1/0 -> LoRA adapter on the volume
  eval   = key-less eval on the wc-heldout split: base vs merged WC adapter
           (ops-naming accuracy + boxed-answer accuracy), 1x H100, greedy

Run from this directory (workspace halo-comp-2026):
  MODAL_WORKSPACE=halo-comp-2026 ~/.local/bin/modal run modal_wc.py --stage gen
  MODAL_WORKSPACE=halo-comp-2026 ~/.local/bin/modal run modal_wc.py --stage train
  MODAL_WORKSPACE=halo-comp-2026 ~/.local/bin/modal run modal_wc.py --stage eval
"""

from __future__ import annotations

import json
import os
import time

import modal

TRAIN_REG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_REG = os.environ.get("HALO_FT_VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
HALO_PRIVATE = os.environ.get("HALO_FT_PRIVATE_COPY", os.path.expanduser("~/halo-private"))
WC_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
VOLUME_NAME = "halo-runs"
DATA_DIR = "/mnt/halo/wc/data"
CKPT_DIR = "/mnt/halo/wc/checkpoints/wc-adapter"
MERGED_DIR = "/mnt/halo/wc/checkpoints/wc-merged"
EVAL_DIR = "/mnt/halo/wc/eval"

KIT_IGNORE = ["**/__pycache__", "**/.env", "**/.venv", "**/node_modules"]
WC_IGNORE = ["**/__pycache__", "**/.cache", "**/*.log", "**/trajectories_raw.jsonl",
             "**/wc_scored.jsonl", "**/wc_verdicts.jsonl", "**/wc_train.json", "**/wc_heldout.json"]

app = modal.App("halo-wc-companion")
MODAL_CLIENT_PIN = f"modal=={modal.__version__}"

train_image = (
    modal.Image.from_registry(TRAIN_REG)
    .entrypoint([])
    .run_commands(
        "pip install --upgrade "
        f"'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' '{MODAL_CLIENT_PIN}'"
    )
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir(HALO_PRIVATE, "/workspace", copy=False, ignore=KIT_IGNORE)
    .add_local_dir(WC_DIR, "/wc", copy=False, ignore=WC_IGNORE)
)

vllm_image = (
    modal.Image.from_registry(
        VLLM_REG,
        setup_dockerfile_commands=[
            "RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version",
            f"RUN python -m pip install --no-cache-dir '{MODAL_CLIENT_PIN}'",
        ],
    )
    .entrypoint([])
    .add_local_dir(WC_DIR, "/wc", copy=False, ignore=WC_IGNORE)
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

VOLUME_ENV = {
    "PYTHONPATH": "/workspace",
    "HALO_IN_CONTAINER": "1",
    "HF_HOME": "/mnt/halo/hf",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
}
VLLM_ENV = {"HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"}

GPU_FUNC = dict(gpu="H100:1", cpu=(8.0, 8.0), memory=32768, timeout=4 * 3600)


def _run_logged(argv: list[str], cwd: str, log_path: str, timeout_s: int) -> tuple[object, str]:
    import subprocess

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as lf:
        p = subprocess.Popen(argv, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            rc: object = p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = "TIMEOUT"
    with open(log_path) as lf:
        tail = lf.read()[-6000:]
    return rc, tail


def _ensure_vllm_deps() -> None:
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "datasets>=3.0", "huggingface_hub>=0.30", "sentencepiece>=0.2", "tiktoken>=0.8", "peft>=0.13"],
        check=True,
    )


@app.function(
    image=vllm_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=VLLM_ENV,
    **GPU_FUNC,
)
def gen(n_prompts: int = 120, k: int = 4, seed: int = 20261204) -> dict:
    """Sample k completions per wc-train problem from the BASE model -> raw trajectories."""
    _ensure_vllm_deps()
    import sys

    sys.path.insert(0, "/wc")
    import task_gen
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    os.makedirs(DATA_DIR, exist_ok=True)
    train_rows = task_gen.make_split("wc-train")
    heldout_rows = task_gen.make_split("wc-heldout")
    with open(f"{DATA_DIR}/wc_train.json", "w") as f:
        json.dump(train_rows, f)
    with open(f"{DATA_DIR}/wc_heldout.json", "w") as f:
        json.dump(heldout_rows, f)
    if n_prompts < len(train_rows):
        train_rows = train_rows[:n_prompts]

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in train_rows]
    llm = LLM(model=BASE_MODEL, gpu_memory_utilization=0.90, max_model_len=4096, seed=seed)
    sp = SamplingParams(n=k, temperature=1.0, top_p=1.0, max_tokens=1024, seed=seed)
    outputs = llm.generate(prompts, sp)

    n = 0
    with open(f"{DATA_DIR}/trajectories_raw.jsonl", "w") as out:
        for r, gen_out in zip(train_rows, outputs):
            completions = [[{"role": "assistant", "content": o.text}] for o in gen_out.outputs]
            out.write(json.dumps({
                "id": r["id"],
                "prompt": r["prompt"],
                "completions": completions,
                "answer": r["answer"],
                "ops": r["ops"],
                "source": "wc-arith",
            }) + "\n")
            n += len(completions)
    marker = {
        "stage": "gen", "n_prompts": len(train_rows), "k": k, "seed": seed,
        "n_completions": n, "base_model": BASE_MODEL,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw": f"{DATA_DIR}/trajectories_raw.jsonl",
    }
    with open(f"{DATA_DIR}/gen_marker.json", "w") as f:
        json.dump(marker, f, indent=1)
    volume.commit()
    print(f"[gen] wrote {len(train_rows)} prompts x {k} = {n} completions -> {DATA_DIR}/trajectories_raw.jsonl", flush=True)
    return marker


@app.function(
    image=train_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=VOLUME_ENV,
    **GPU_FUNC,
)
def train() -> dict:
    """whitehalo launch grpo/offline /wc/wc_recipe.yaml on the WC-scored jsonl (rewards = verdicts)."""
    scored = f"{DATA_DIR}/wc_scored.jsonl"
    if not os.path.exists(scored):
        raise SystemExit(f"missing {scored} — score locally first (score_wc_paced.py) and modal volume put it")
    log_path = f"/mnt/halo/wc/logs/train-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.log"
    argv = ["whitehalo", "launch", "grpo/offline", "/wc/wc_recipe.yaml", "-n", "1", "--",
            f"--output_dir={CKPT_DIR}"]
    rc, tail = _run_logged(argv, cwd="/workspace", log_path=log_path, timeout_s=int(3.5 * 3600))
    # reward curve out of the trainer log (step -> mean reward), for the report
    curve = []
    try:
        with open(log_path) as lf:
            for line in lf:
                if '"reward"' in line or "'reward'" in line:
                    try:
                        obj = json.loads(line[line.index("{"):])
                        if "reward" in obj:
                            curve.append({"step": obj.get("step"), "reward": obj.get("reward")})
                    except Exception:
                        pass
    except FileNotFoundError:
        pass
    with open(f"{DATA_DIR}/reward_curve.json", "w") as f:
        json.dump(curve, f)
    volume.commit()
    return {"rc": rc, "argv": argv, "log": log_path, "log_tail": tail,
            "reward_curve_steps": len(curve),
            "reward_first": curve[0] if curve else None, "reward_last": curve[-1] if curve else None}


@app.function(
    image=vllm_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=VLLM_ENV,
    **GPU_FUNC,
)
def evaluate(max_items: int = 200, seeds: str = "0") -> dict:
    """Key-less eval on wc-heldout: base vs WC adapter (merged), greedy."""
    _ensure_vllm_deps()
    os.makedirs(EVAL_DIR, exist_ok=True)
    log_path = f"/mnt/halo/wc/logs/eval-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.log"
    seed_list = [int(s) for s in seeds.split(",")]
    argv = [
        "python", "/wc/eval_wc_task.py",
        "--heldout", f"{DATA_DIR}/wc_heldout.json",
        "--base", BASE_MODEL,
        "--tuned", CKPT_DIR,
        "--merged", MERGED_DIR,
        "--out-dir", EVAL_DIR,
        "--max-items", str(max_items),
        "--seeds", ",".join(str(s) for s in seed_list),
    ]
    rc, tail = _run_logged(argv, cwd="/wc", log_path=log_path, timeout_s=int(3.5 * 3600))
    volume.commit()
    result = {"rc": rc, "log": log_path, "log_tail": tail, "argv": argv}
    for name in ("result.baseline.json", "result.adapter.json"):
        fp = os.path.join(EVAL_DIR, name)
        if os.path.exists(fp):
            result[name] = json.load(open(fp))
    return result


@app.local_entrypoint()
def main(stage: str = "gen", n_prompts: int = 120, k: int = 4, max_items: int = 200, seeds: str = "0") -> None:
    if stage == "gen":
        print(json.dumps(gen.remote(n_prompts=n_prompts, k=k), indent=2, default=str))
    elif stage == "train":
        print(json.dumps(train.remote(), indent=2, default=str)[:8000])
    elif stage == "eval":
        print(json.dumps(evaluate.remote(max_items=max_items, seeds=seeds), indent=2, default=str)[:8000])
    else:
        raise SystemExit(f"unknown stage {stage!r} (gen|train|eval)")
