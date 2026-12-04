# Submission opt-meta

## Track

- Track: opt-meta
- Model: unsloth/Muse-Spark-Open-816B-A42B
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): muse-spark-open-tokenization-cpu16
- Best-use tracks: modal, lovable
- Team lead: @bemlerlabs
- Branch of the public fork that holds the final code: opt-meta-prep-fused-text-bake

## What changed and why

The change fuses the text-mode row map and the rejected-row filter of `prepare_dataset --mode text`
into one batched pass over the sample (`halo/data/pipeline/text_rows.py`,
`halo/data/preprocessed/tokenization.py`), instead of a per-row Python map plus a second full copy
of the data in the filter. Token ids are emitted as int32 with an overflow guard and the
attention_mask is no longer materialized for packed rows. The output is bit-identical to the base
commit (batch_digests ok on every measured repeat, digest-stability gate D3 green), so the gain is
pure speed: one pass over the data, batched tokenizer encode, far fewer host syncs. Only tokenizer,
config and template files of the model release are read; no weights are downloaded.

## Result

text-tokens per second over the whole pinned text sample, on 16 pinned CPUs: baseline 2942959.5 -> value 4331935.1 text-tokens/s
(gain 1.472, repeats 5).
Measured point: whole sample 2942959.5 -> 4331935.1 text-tokens/s.
Conditions: reference row muse-spark-open-tokenization-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map workers on CPUs 0-15 (HALO_DATASET_NUM_PROC=16), cold cache per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32; checks inputs, batch_digests, cold_launches, whole_launch green on every repeat; measured on Modal workspace halo-comp-2026, run ap-hFWhBDjuYiD44gdRorthbX (tok r5, 2026-12-04), gain 1.472 (1 point outside noise).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-spark-open-tokenization-cpu16
```

Config: scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml. CPU-only row (16 pinned CPUs), no GPU requested; about 5 minutes
including the sample and tokenizer downloads from empty caches.

## What it builds on

Nothing (builds_on is empty): the fused text-bake patch is original work on top of the base commit
named in submission.yaml.

## Limits

This tokenization row was measured at repeats=5 (tok r5, 2026-12-04): every repeat is outside noise and all checks were green on every repeat. The row choice was pre-stated before the measurement (margin rule: swap only if the new row's r5 gain exceeds the incumbent gain times 1.045); the measured alternatives of the same patch on this track are documented here so nothing looks cherry-picked: muse-glimmer-30b-tokenization-cpu16 gain 1.385 (Modal run ap-cImeFTXWbPjTW6CCLmPEvy, 2026-12-04) and muse-spark-open-data-processing-cpu16 gain 1.403 (Modal run ap-CApsN9EHQAHAY9cc7q4CeH, 2026-12-04). One reference row per track is judged: this is the Muse Spark tokenization row. The hardware field for CPU-only rows is undefined by the organizers (W8) and left empty here. run.minutes is an estimate: one cold measure launch (~60 s) plus the sample and tokenizer downloads from empty caches.

## Platforms used

All measurements ran on **Modal** (workspace `halo-comp-2026`, Halo image `halo:hopper-1.3.0`,
16 vCPU / 64 GiB per container, no GPU, cold caches, ephemeral /tmp). Absolute rates on the Modal
host sit below the row's `fits` reference (per-core host difference); base and head were always
measured interleaved on identical hardware within the same run, so the reported speedup is the
paired within-run ratio, which is also what `compare.py` judges. The writeup is hosted with
**Lovable**. No other partner platform is claimed.

## Acknowledgment

- Rules read and accepted by: @bemlerlabs, 2026-12-04
