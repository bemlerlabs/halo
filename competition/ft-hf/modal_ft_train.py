"""ft-hf pipeline on Modal: Qwen3-4B offline-GRPO (Mini-GRPO) on 1x H100 for the
White Circle Halo Competition (cutoff 10.12.2026 23:59 CET).

Stages (local entrypoint `--stage`):
  smoke  = gen_data(n_prompts=192, full=False) + train(max_steps=5)   <- run FIRST
  data   = gen_data(n_prompts=3000, full=True)  (GSM8K train + deduped Nebius synth)
  train  = whitehalo launch grpo/offline /ft/recipe.yaml -n 1  (submitted run: max_steps=50 @ lr 5e-7, checkpoint-25)
  eval   = python /ft/eval_gsm8k.py --base <base> --tuned <ckpt|repo> --seeds 3
  all    = data -> train -> eval   (only after a green smoke)

Run from this directory:
    ~/.local/bin/modal run modal_ft_train.py --stage smoke
    ~/.local/bin/modal run modal_ft_train.py --stage data
    ~/.local/bin/modal run modal_ft_train.py --stage train
    ~/.local/bin/modal run modal_ft_train.py --stage eval

Images:
  * train image  public.ecr.aws/whitecircle/halo:hopper-1.3.0 + whitehalo==1.3.0,
    private Halo copy mounted as an image layer at /workspace (Fakt 122(8)) so
    `whitehalo launch` runs OUR copy, this dir mounted at /ft. .env is excluded
    from the layer on purpose (keys never enter the image; HF_TOKEN comes from
    the Modal secret "huggingface-secret" only).
  * vllm image   public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 (the training
    image ships no vLLM) for completion generation (data stage) and fast eval.

Hardware per stage: gpu="H100:1", cpu=(8.0, 8.0), memory=32768, timeout=4h.
Results persist on Modal Volume v2 "halo-runs" under /mnt/halo/ft/.
"""

from __future__ import annotations

import json
import os
import time

import modal

TRAIN_REG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_REG = os.environ.get(
    "HALO_FT_VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
)
HALO_PRIVATE = os.environ.get("HALO_FT_PRIVATE_COPY", os.path.expanduser("~/halo-private"))
FT_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
TUNED_REPO = "bemlerlabs/halo-ft-hf-qwen3-4b"
SYNTH_REPO = "bemlerlabs/halo-ft-hf-synth-data"  # daten-engineer-ft (synth.jsonl/synth.parquet), optional

VOLUME_NAME = "halo-runs"
DATA_PATH = "/mnt/halo/ft/data/ft_hf_offline_grpo.jsonl"
MARKER_PATH = "/mnt/halo/ft/data/.stage.json"
CKPT_DIR = "/mnt/halo/ft/checkpoints/ft-hf-qwen3-4b-v2/checkpoint-25"  # submitted checkpoint (v2 run: 50 steps @ lr 5e-7)
SMOKE_CKPT = "/mnt/halo/ft/checkpoints/smoke"

SYSTEM_PROMPT = "Solve the problem step by step and put your final numeric answer in \\boxed{}."

# .env of the private copy holds keys and must NEVER enter an image layer.
KIT_IGNORE = ["**/__pycache__", "**/.env", "**/.venv", "**/node_modules"]
# The ft dir is shared with the daten-engineer-ft session (cost_log.jsonl,
# raw_generations.jsonl, dataset/, .cache/ change constantly) — only ship the
# stable pipeline files into the image.
FT_IGNORE = [
    "**/__pycache__",
    "**/.cache",
    "**/dataset",
    "**/*.log",
    "**/*.jsonl",
    "**/SMOKE-REPORT.md",
    "**/eval-results/**",
]

app = modal.App("halo-ft-hf-qwen3-4b")

# Modal mountet seinen Client (/pkg/modal) zur Laufzeit in den Container; das
# Image muss exakt die Client-Deps tragen, sonst crash-loopt der Start mit
# "No module named 'grpclib'" (Client/Image-Skew). Version = lokaler Client.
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
    .add_local_dir(FT_DIR, "/ft", copy=False, ignore=FT_IGNORE)
)

vllm_image = (
    modal.Image.from_registry(
        VLLM_REG,
        # The vllm-openai base ships python3 but no `python` on PATH, so Modal
        # cannot detect the image's Python version (ConflictError). Symlink it;
        # same interpreter, vLLM stays importable.
        setup_dockerfile_commands=[
            "RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version",
            # Modal >=2024.10 mounts its client runtime at /pkg at runtime; the
            # registry image's python must import it -> install the SAME client
            # version as the local CLI (pulls grpclib/cbor2/h2/... itself).
            f"RUN python -m pip install --no-cache-dir '{MODAL_CLIENT_PIN}'",
        ],
    )
    .entrypoint([])
    # no run_commands here: build-time pip on a registry image needs the same
    # detection — deps are installed at runtime via sys.executable -m pip.
    .add_local_dir(FT_DIR, "/ft", copy=False, ignore=FT_IGNORE)
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

VOLUME_ENV = {
    "PYTHONPATH": "/workspace",
    "HALO_IN_CONTAINER": "1",  # whitehalo: run halo launch directly, no Docker (Modal has no /.dockerenv marker)
    "HF_HOME": "/mnt/halo/hf",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
}
VLLM_ENV = {
    "HF_HOME": "/mnt/halo/hf",
    "TMPDIR": "/mnt/halo/tmp",
}

# Harte Vorgaben des Einsatzbriefs: H100:1, cpu request=limit, 32 GB+, 4 h.
GPU_FUNC = dict(gpu="H100:1", cpu=(8.0, 8.0), memory=32768, timeout=4 * 3600)


def _run_logged(argv: list[str], cwd: str, log_path: str, timeout_s: int) -> tuple[object, str]:
    """Run argv, stream stdout+stderr into log_path, return (rc, tail)."""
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
    """Install datasets/huggingface_hub at runtime (registry image, no build-time pip)."""
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "datasets>=3.0", "huggingface_hub>=0.30", "sentencepiece>=0.2", "tiktoken>=0.8"],
        check=True,
    )


@app.function(
    image=vllm_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=VLLM_ENV,
    **GPU_FUNC,
)
def gen_data(n_prompts: int = 192, k: int = 8, full: bool = False, seed: int = 42) -> dict:
    """Sample k completions per prompt from the BASE model (vLLM, offline LLM API)
    and score them with the strict \\boxed{} accuracy reward -> offline-GRPO jsonl.

    GSM8K TRAIN split only; train rows whose question text appears in GSM8K test
    are dropped (contamination guard, Fakt 100). Nebius synth (if the dataset repo
    exists yet) is merged after dedup against test and train.
    """
    import random
    import sys

    _ensure_vllm_deps()
    sys.path.insert(0, "/ft")
    from eval_gsm8k import strict_accuracy  # noqa: E402  (verbatim halo mirror)

    import datasets
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out_dir = os.path.dirname(DATA_PATH)
    os.makedirs(out_dir, exist_ok=True)
    log_path = f"/mnt/halo/ft/logs/gen_data-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.log"

    gsm_train = datasets.load_dataset("openai/gsm8k", "main", split="train")
    gsm_test = datasets.load_dataset("openai/gsm8k", "main", split="test")  # dedup filter ONLY
    test_questions = {q.strip() for q in gsm_test["question"]}

    rows = [
        {"question": r["question"], "answer": r["answer"], "source": "gsm8k-train"}
        for r in gsm_train
        if r["question"].strip() not in test_questions
    ]
    n_dropped = len(gsm_train) - len(rows)

    n_synth = 0
    try:
        synth_dir = snapshot_download(SYNTH_REPO, repo_type="dataset")
        import glob

        synth_rows = []
        for fp in glob.glob(os.path.join(synth_dir, "**", "*.jsonl"), recursive=True):
            with open(fp) as lf:
                for line in lf:
                    synth_rows.append(json.loads(line))
        if not synth_rows:
            import pyarrow.parquet as pq

            for fp in glob.glob(os.path.join(synth_dir, "**", "*.parquet"), recursive=True):
                synth_rows.extend(pq.read_table(fp).to_pylist())
        for r in synth_rows:
            q = str(r.get("question", "")).strip()
            a = str(r.get("answer", ""))
            if not q or not a or q in test_questions:
                continue
            rows.append({"question": q, "answer": a, "source": "nebius-synth"})
            n_synth += 1
    except Exception as exc:  # repo not public yet -> train on GSM8K train only
        n_synth = -1
        print(f"[gen_data] synth repo {SYNTH_REPO} unavailable ({type(exc).__name__}); skipping", flush=True)

    rng = random.Random(seed)
    rng.shuffle(rows)
    chosen = rows[:n_prompts]
    # dedup identical questions within the chosen set
    seen = set()
    deduped = []
    for r in chosen:
        key = r["question"].strip()
        if key not in seen:
            seen.add(key)
            deduped.append(r)
    chosen = deduped

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    convs = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": r["question"]},
        ]
        for r in chosen
    ]
    prompt_texts = [
        tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs
    ]

    llm = LLM(model=BASE_MODEL, gpu_memory_utilization=0.90, max_model_len=4096, seed=seed)
    sp = SamplingParams(n=k, temperature=1.0, top_p=1.0, max_tokens=2048, seed=seed)
    outputs = llm.generate(prompt_texts, sp)

    n_correct = 0
    with open(DATA_PATH, "w") as out:
        for r, conv, gen in zip(chosen, convs, outputs):
            completions = [[{"role": "assistant", "content": o.text}] for o in gen.outputs]
            rewards = strict_accuracy([c[-1]["content"] for c in completions], r["answer"])
            n_correct += int(sum(rewards))
            out.write(
                json.dumps(
                    {
                        "id": "",
                        "prompt": conv,
                        "completions": completions,
                        "rewards": rewards,
                        "answer": r["answer"],
                        "source": r["source"],
                    }
                )
                + "\n"
            )
    # rewrite ids deterministically
    lines = open(DATA_PATH).read().splitlines()
    with open(DATA_PATH, "w") as out:
        for i, line in enumerate(lines):
            row = json.loads(line)
            row["id"] = f"{row['source']}-{i:05d}"
            out.write(json.dumps(row) + "\n")

    marker = {
        "stage": "full" if full else "smoke",
        "n_prompts": len(chosen),
        "k": k,
        "seed": seed,
        "n_rows_total": len(rows),
        "n_dropped_test_overlap": n_dropped,
        "n_synth": n_synth,
        "n_completions": len(chosen) * k,
        "n_correct_completions": n_correct,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_path": DATA_PATH,
    }
    with open(MARKER_PATH, "w") as mf:
        json.dump(marker, mf, indent=2)
    with open("/mnt/halo/ft/data/data_card.json", "w") as cf:
        json.dump(marker, cf, indent=2)
    volume.commit()
    print(f"[gen_data] wrote {len(chosen)} prompts x {k} completions -> {DATA_PATH}", flush=True)
    print(f"[gen_data] marker: {json.dumps(marker)}", flush=True)
    return marker


@app.function(
    image=train_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=VOLUME_ENV,
    **GPU_FUNC,
)
def train(stage: str = "smoke", out_dir: str | None = None) -> dict:
    """whitehalo launch grpo/offline /ft/recipe.yaml from the private copy at
    /workspace (Fakt 122(8)). stage "smoke" overrides max_steps=5, no save.
    out_dir (optional) overrides --output_dir, e.g. for a v2 retrain."""
    if os.path.exists(MARKER_PATH):
        marker = json.load(open(MARKER_PATH))
    else:
        raise SystemExit(f"no data marker at {MARKER_PATH} — run stage 'data'/'smoke' gen first")
    if stage == "smoke" and marker.get("stage") != "smoke":
        raise SystemExit("data marker is not a smoke set — regenerate with gen_data(full=False)")
    if stage == "train" and marker.get("stage") != "full":
        raise SystemExit("data marker is not the full set — run stage 'data' first (smoke must be green)")

    overrides = []
    if stage == "smoke":
        overrides = [
            "--max_steps=5",
            "--save_strategy=no",
            f"--output_dir={SMOKE_CKPT}",
        ]
    if out_dir:
        overrides.append(f"--output_dir={out_dir}")
    log_path = f"/mnt/halo/ft/logs/train-{stage}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.log"
    argv = [
        "whitehalo", "launch", "grpo/offline", "/ft/recipe.yaml", "-n", "1", "--",
        *overrides,
    ]
    rc, tail = _run_logged(argv, cwd="/workspace", log_path=log_path, timeout_s=int(3.5 * 3600))
    volume.commit()
    return {
        "stage": stage,
        "rc": rc,
        "argv": argv,
        "log": log_path,
        "log_tail": tail,
        "marker": marker,
        "hf_token": "present" if os.environ.get("HF_TOKEN") else "absent",
    }


@app.function(
    image=vllm_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=VLLM_ENV,
    **GPU_FUNC,
)
def evaluate(seeds: int = 3, tuned: str = CKPT_DIR, out_dir: str = "/mnt/halo/ft/eval") -> dict:
    """Key-less eval: base AND tuned on GSM8K test, `seeds` seeds each."""
    import sys

    _ensure_vllm_deps()
    os.makedirs(out_dir, exist_ok=True)
    log_path = f"/mnt/halo/ft/logs/eval-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.log"
    argv = [
        "python", "/ft/eval_gsm8k.py",
        "--base", BASE_MODEL,
        "--tuned", tuned,
        "--seeds", str(seeds),
        "--out-dir", out_dir,
    ]
    rc, tail = _run_logged(argv, cwd="/ft", log_path=log_path, timeout_s=int(3.5 * 3600))
    volume.commit()
    result = {"rc": rc, "log": log_path, "log_tail": tail}
    for name in ("result.baseline.json", "result.value.json"):
        fp = os.path.join(out_dir, name)
        if os.path.exists(fp):
            result[name] = json.load(open(fp))
    return result


@app.function(
    image=train_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env=VOLUME_ENV,
    cpu=(4.0, 4.0),
    memory=16384,
    timeout=2 * 3600,
)
def upload(checkpoint: str, data: str = DATA_PATH, data_card: str = "/mnt/halo/ft/data/data_card.json") -> dict:
    """Public HF upload INSIDE the workspace: HF_TOKEN comes from the Modal
    secret (never passed locally, never printed). Runs upload_hf.py on the
    volume paths."""
    log_path = f"/mnt/halo/ft/logs/upload-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.log"
    argv = [
        "python", "/ft/upload_hf.py",
        "--checkpoint", checkpoint,
        "--data", data,
        "--data-card", data_card,
    ]
    rc, tail = _run_logged(argv, cwd="/ft", log_path=log_path, timeout_s=3600)
    volume.commit()
    return {"rc": rc, "log": log_path, "log_tail": tail,
            "hf_token": "present" if os.environ.get("HF_TOKEN") else "absent"}


def _write_smoke_report(result: dict, path: str) -> None:
    marker = result.get("train", {}).get("marker", {})
    train = result.get("train", {})
    lines = [
        "# SMOKE-REPORT — ft-hf qwen3-4b offline GRPO, 1x H100 (Modal)",
        "",
        f"- date (UTC): {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}",
        f"- stage: smoke (max_steps=5, save_strategy=no)",
        f"- train rc: {train.get('rc')}",
        f"- train log: {train.get('log')}",
        f"- data: {marker.get('n_prompts')} prompts x {marker.get('k')} completions, "
        f"seed {marker.get('seed')}, source counts: gsm8k-train + nebius-synth (n_synth={marker.get('n_synth')}), "
        f"test-overlap rows dropped: {marker.get('n_dropped_test_overlap')}",
        f"- HF_TOKEN in container: {train.get('hf_token')} (from Modal secret, never printed)",
        "",
        "## train log tail",
        "",
        "```",
        train.get("log_tail", "")[-4000:],
        "```",
        "",
        "Verdict: GREEN if rc == 0 and the tail shows 5 optimizer steps; otherwise see log on the volume.",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


@app.local_entrypoint()
def main(stage: str = "smoke", n_prompts: int = 3000, k: int = 8, seeds: int = 3,
         out_dir: str = "", tuned: str = "") -> None:
    """modal run modal_ft_train.py --stage smoke|data|train|eval|upload|all
    extra: --out-dir (train), --tuned (eval checkpoint path)"""
    if stage == "smoke":
        g = gen_data.remote(n_prompts=min(n_prompts, 192), k=k, full=False)
        t = train.remote(stage="smoke")
        result = {"gen_data": g, "train": t}
        _write_smoke_report(result, os.path.join(FT_DIR, "SMOKE-REPORT.md"))
        print(json.dumps(result, indent=2, default=str)[:8000])
        if t.get("rc") != 0:
            raise SystemExit(f"smoke FAILED rc={t.get('rc')} — see SMOKE-REPORT.md and {t.get('log')}")
        print("SMOKE GREEN — full run freigegeben: --stage data, dann --stage train, dann --stage eval")
    elif stage == "data":
        print(json.dumps(gen_data.remote(n_prompts=n_prompts, k=k, full=True), indent=2))
    elif stage == "train":
        print(json.dumps(train.remote(stage="train", out_dir=out_dir or None), indent=2, default=str)[:8000])
    elif stage == "eval":
        tuned_path = tuned or CKPT_DIR
        tag = os.path.basename(tuned_path.rstrip("/")) or "default"
        e = evaluate.remote(seeds=seeds, tuned=tuned_path, out_dir=f"/mnt/halo/ft/eval/{tag}")
        print(json.dumps(e, indent=2, default=str)[:8000])
        lines = [
            "# EVAL-REPORT — ft-hf qwen3-4b, GSM8K test (held out), key-less, 3 seeds",
            "",
            f"- date (UTC): {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}",
            f"- tuned: {tuned_path}",
            f"- rc: {e.get('rc')}  log: {e.get('log')}",
            f"- baseline: {json.dumps(e.get('result.baseline.json'), default=str)}",
            f"- tuned:    {json.dumps(e.get('result.value.json'), default=str)}",
            "",
            f"Files on volume: /mnt/halo/ft/eval/{tag}/result.baseline.json + result.value.json",
        ]
        with open(os.path.join(FT_DIR, "EVAL-REPORT.md"), "w") as f:
            f.write("\n".join(lines) + "\n")
    elif stage == "upload":
        u = upload.remote(checkpoint=tuned or CKPT_DIR)
        print(json.dumps(u, indent=2, default=str)[:4000])
        with open(os.path.join(FT_DIR, "UPLOAD-REPORT.md"), "w") as f:
            f.write("# UPLOAD-REPORT — public HF upload (Modal secret, token never local)\n\n"
                    + json.dumps(u, indent=2, default=str) + "\n")
    elif stage == "all":
        g = gen_data.remote(n_prompts=n_prompts, k=k, full=True)
        t = train.remote(stage="train", out_dir=out_dir or None)
        e = evaluate.remote(seeds=seeds, tuned=tuned or CKPT_DIR)
        print(json.dumps({"gen_data": g, "train": t, "eval": e}, indent=2, default=str)[:12000])
    else:
        raise SystemExit(f"unknown stage {stage!r} (smoke|data|train|eval|upload|all)")
