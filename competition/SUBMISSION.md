# Submission opt-gpt-oss

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gpt-oss-20b-data-processing-cpu16
- Best-use tracks: modal, lovable
- Team lead: @bemlerlabs
- Branch of the public fork that holds the final code: opt-gpt-oss-prep-fused-text-bake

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

rows per second over the whole pinned text sample, on 16 pinned CPUs: baseline 3079.6 -> value 4325.1 rows/s
(gain 1.404, repeats 5).
Measured point: whole sample 3079.6 -> 4325.1 rows/s.
Conditions: reference row gpt-oss-20b-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map workers on CPUs 0-15 (HALO_DATASET_NUM_PROC=16), cold cache per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32; checks inputs, batch_digests, cold_launches, whole_launch green on every repeat; measured on Modal workspace halo-comp-2026, gain 1.404 (1 point outside noise).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

Config: scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml. CPU-only row (16 pinned CPUs), no GPU requested; about 5 minutes
including the sample and tokenizer downloads from empty caches.

## What it builds on

Nothing (builds_on is empty): the fused text-bake patch is original work on top of the base commit
named in submission.yaml.

## Limits

The data-processing row was chosen over the tokenization row of the same family because the tok repeats=5 measurement (1.371) fell below the dp repeats=5 measurement (1.404) and tok is noisier (fits spread 12.7% vs 3.0%). The hardware field for CPU-only rows is undefined by the organizers (W8) and left empty here. run.minutes is an estimate: one cold measure launch (~60 s) plus the sample and tokenizer downloads from empty caches.

## Platforms used

All measurements ran on **Modal** (workspace `halo-comp-2026`, Halo image `halo:hopper-1.3.0`,
16 vCPU / 64 GiB per container, no GPU, cold caches, ephemeral /tmp). Absolute rates on the Modal
host sit below the row's `fits` reference (per-core host difference); base and head were always
measured interleaved on identical hardware within the same run, so the reported speedup is the
paired within-run ratio, which is also what `compare.py` judges. The writeup is hosted with
**Lovable**. No other partner platform is claimed.

## Acknowledgment

- Rules read and accepted by: @bemlerlabs, 2026-12-04
