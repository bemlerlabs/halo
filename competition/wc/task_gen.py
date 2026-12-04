#!/usr/bin/env python
"""Own WC companion task: synthetic arithmetic word problems with a KNOWN operation
sequence and a known final answer (generated deterministically, seeded).

This is OUR OWN task domain (White Circle competition companion on the ft-hf
branch, 2026-12-04). It is deliberately NOT a copy of any other team's public
WC task: problems are generated here from templates, so the operation sequence
(``ops``) and the final number (``answer``) are ground truth by construction, and
the eval is key-less exact match. No GSM8K data (train OR test) is used anywhere:
zero test contamination by construction.

Prompt contract (what the model must produce):
  line 1:   ``Operations: add, multiply``   (the ops needed, in order, one of
            add/subtract/multiply/divide, comma separated)
  then:     step-by-step work
  last:     ``\\boxed{<final integer>}``

Splits:
  wc-train   120 problems, seed 20261204  -> trajectories for WC scoring + GRPO
  wc-heldout 200 problems, seed 20261205  -> key-less held-out eval only

CLI:
  python task_gen.py --split wc-train --out wc_train.json
  python task_gen.py --split wc-heldout --out wc_heldout.json
"""

from __future__ import annotations

import argparse
import json
import random

OPS = ("add", "subtract", "multiply", "divide")

SYSTEM_PROMPT = (
    "You are a careful arithmetic assistant. First write one line naming the arithmetic "
    "operations you need, in the order you will use them, exactly like: "
    "Operations: multiply, subtract (only the words add, subtract, multiply, divide, "
    "comma separated). Then solve the problem step by step, showing each computation. "
    "End with the final numeric answer in \\boxed{}."
)

FIRST = ["Lena", "Marco", "Aisha", "Tom", "Priya", "Jonas", "Mia", "Felix", "Sara", "David"]
ITEMS = ["apples", "stickers", "coins", "marbles", "books", "rolls", "seeds", "baskets", "cards", "pens"]


def _div_pair(rng: random.Random) -> tuple[int, int, int]:
    """a divisible by b, quotient >= 1: returns (a, b, a//b)."""
    b = rng.randint(2, 9)
    q = rng.randint(2, 40)
    return b * q, b, q


def make_problem(rng: random.Random) -> dict:
    """One problem: text, ordered ops, integer answer. 1-3 operations."""
    name = rng.choice(FIRST)
    item = rng.choice(ITEMS)
    t = rng.randrange(10)
    if t == 0:  # add
        a, b = rng.randint(3, 60), rng.randint(3, 60)
        return dict(
            text=f"{name} has {a} {item}. {name} gets {b} more. How many {item} does {name} have now?",
            ops=["add"], answer=a + b,
        )
    if t == 1:  # subtract
        a = rng.randint(10, 80)
        b = rng.randint(2, a - 1)
        return dict(
            text=f"{name} has {a} {item} and gives away {b}. How many {item} are left?",
            ops=["subtract"], answer=a - b,
        )
    if t == 2:  # multiply
        a, b = rng.randint(3, 12), rng.randint(3, 12)
        return dict(
            text=f"{name} has {a} boxes with {b} {item} in each box. How many {item} in total?",
            ops=["multiply"], answer=a * b,
        )
    if t == 3:  # divide
        a, b, q = _div_pair(rng)
        return dict(
            text=f"{name} shares {a} {item} equally among {b} friends. How many {item} does each friend get?",
            ops=["divide"], answer=q,
        )
    if t == 4:  # multiply, subtract
        a, b, c = rng.randint(3, 10), rng.randint(4, 9), 0
        total = a * b
        c = rng.randint(1, total - 1)
        return dict(
            text=f"{name} bakes {a} trays with {b} {item} each and sells {c}. How many {item} are left?",
            ops=["multiply", "subtract"], answer=total - c,
        )
    if t == 5:  # add, add
        a, b, c = rng.randint(3, 40), rng.randint(3, 40), rng.randint(3, 40)
        return dict(
            text=f"{name} collects {a} {item} on Monday, {b} on Tuesday and {c} on Wednesday. How many in total?",
            ops=["add", "add"], answer=a + b + c,
        )
    if t == 6:  # multiply, add
        a, b, c = rng.randint(3, 10), rng.randint(4, 9), rng.randint(1, 30)
        return dict(
            text=f"{name} buys {a} packs with {b} {item} each, plus {c} loose {item}. How many {item} in total?",
            ops=["multiply", "add"], answer=a * b + c,
        )
    if t == 7:  # add, subtract
        a, b = rng.randint(20, 90), rng.randint(3, 40)
        c = rng.randint(1, a + b - 1)
        return dict(
            text=f"{name} has {a} {item}, buys {b} more, then uses {c}. How many {item} are left?",
            ops=["add", "subtract"], answer=a + b - c,
        )
    if t == 8:  # multiply, subtract
        a, b = rng.randint(4, 12), rng.randint(5, 10)
        total = a * b
        c = rng.randint(1, total - 1)
        return dict(
            text=f"{name} plants {a} rows with {b} seeds each. {c} seeds do not sprout. How many seeds sprout?",
            ops=["multiply", "subtract"], answer=total - c,
        )
    # t == 9: multiply, subtract (money)
    a, b = rng.randint(2, 9), rng.randint(3, 8)
    total = a * b
    c = rng.randint(1, total - 1)
    return dict(
        text=f"{name} earns {a} coins per hour for {b} hours, then spends {c} coins. How many coins are left?",
        ops=["multiply", "subtract"], answer=total - c,
    )


SPLITS = {"wc-train": (120, 20261204), "wc-heldout": (200, 20261205)}


def make_split(split: str, n: int | None = None, seed: int | None = None) -> list[dict]:
    default_n, default_seed = SPLITS[split]
    rng = random.Random(default_seed if seed is None else seed)
    n = default_n if n is None else n
    rows = []
    for i in range(n):
        p = make_problem(rng)
        rows.append(
            {
                "id": f"{split}-{i:04d}",
                "split": split,
                "problem": p["text"],
                "ops": p["ops"],
                "answer": p["answer"],
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": p["text"]},
                ],
            }
        )
    return rows


def parse_ops(text: str) -> list[str] | None:
    """Parse the 'Operations:' line; None when absent or malformed."""
    for line in text.splitlines():
        line = line.strip()
        if line.lower().startswith("operations:"):
            raw = line.split(":", 1)[1]
            ops = [w.strip().lower() for w in raw.split(",") if w.strip()]
            if ops and all(o in OPS for o in ops):
                return ops
            return None
    return None


def parse_boxed(text: str) -> int | None:
    """Last \\boxed{...} as int, or None."""
    import re

    boxes = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if not boxes:
        return None
    try:
        return int(boxes[-1].strip().replace(",", ""))
    except ValueError:
        return None


def score_completion(text: str, row: dict) -> dict:
    """Key-less scoring of one completion against ground truth."""
    ops = parse_ops(text)
    boxed = parse_boxed(text)
    return {
        "ops_pred": ops,
        "ops_correct": ops == list(row["ops"]),
        "boxed": boxed,
        "answer_correct": boxed is not None and boxed == int(row["answer"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=sorted(SPLITS), required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = make_split(args.split, args.n, args.seed)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    n_ops = sum(len(r["ops"]) for r in rows)
    print(f"wrote {len(rows)} problems ({n_ops} ops total) -> {args.out}")


if __name__ == "__main__":
    main()
