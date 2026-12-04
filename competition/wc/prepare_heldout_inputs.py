#!/usr/bin/env python
"""Convert eval-stage held-out completions (heldout_completions.<name>.jsonl, rows
{id, prompt, completion, answer, ops}) into scorer input format so the SAME WC
policies can rescore base vs adapter completions (flag-rate before/after).

  python prepare_heldout_inputs.py --completions heldout_completions.baseline.jsonl \
      --out heldout_input.baseline.jsonl
"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--completions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="wc-arith-heldout")
    args = ap.parse_args()
    n = 0
    with open(args.completions) as src, open(args.out, "w") as out:
        for line in src:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out.write(json.dumps({
                "id": r["id"],
                "prompt": r["prompt"],
                "completions": [[{"role": "assistant", "content": r["completion"]}]],
                "answer": r.get("answer"),
                "ops": r.get("ops"),
                "source": args.source,
            }) + "\n")
            n += 1
    print(f"wrote {n} rows -> {args.out}")


if __name__ == "__main__":
    main()
