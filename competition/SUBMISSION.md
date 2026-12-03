# Submission opt-mistral

The final code for track `opt-mistral` is on branch `opt-mistral-prep-fused-text-bake` of the public fork.

The change fuses the text-mode row map and the rejected-row filter of `prepare_dataset --mode text`
into one batched pass over the sample (`halo/data/pipeline/text_rows.py`,
`halo/data/preprocessed/tokenization.py`). The output is bit-identical to the base commit, so the
gain is pure tokenization speed. Only the tokenizer and config files of the Mistral Hub release are
read; no model conversion is involved.

`competition/submission.yaml` on this branch names the reference row, the measured result and the
one command that reproduces it.

## Platforms used

All measurements ran on **Modal** (workspace `halo-comp-2026`, Halo image `halo:hopper-1.3.0`,
16 vCPU / 64 GiB per container, no GPU, cold caches, ephemeral /tmp). Absolute rates on the Modal
host sit below the row's `fits` reference (per-core host difference); base and head were always
measured interleaved on identical hardware within the same run, so the reported speedup is the
paired within-run ratio, which is also what `compare.py` judges. The writeup is hosted with
**Lovable**. No other partner platform is claimed.
