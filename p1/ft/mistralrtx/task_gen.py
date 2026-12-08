#!/usr/bin/env python3
"""Procedural hidden-test task "wire-repair" for the ft-mistral RTX 6000 PRO track
(White Circle Halo Competition, branch ft-mistral-rtx6000pro). Single committed
generator + strict programmatic grader — keyless, deterministic, rerunnable,
contamination-free by construction (disjoint seed families; see
PREREG-FT-MISTRAL-RTX-20261207 §3).

EIGENE Implementierung — neue Domain gegenueber dem H100-Track "statement-repair"
(p1/ft/mistral/task_gen.py auf Branch ft-mistral-ministral8b-grpo, bleibt lokal):
eigene Datensaetze, eigene Fault-Klassen, eigene Seed-Familien (8xxxxx/9xxxxx statt
5xxxxx/6xxxxx/7xxxxx). Weak-base Design (Fakt 204 §3): die kanonische Antwort ist
ein EXAKTER, Leerzeichen-freier, zero-gepaddeter Pipe-String — das Base-Modell
schreibt typischerweise " | " mit Spaces und unpadded -> base dev Ziel 0.3–0.6.

Item: a canonical 5-field settlement-wire record
    wire_id,asset,amount_sats,block,status
canonical line (EXACT, no spaces):
    W-<6hex>|<ASSET>|<amount zero-padded to 10>|<block zero-padded to 8>|<STATUS>
e.g.  W-a1b2c3|BTC|0000123456|00881234|CONFIRMED
One injected fault class -> the corrupted line shown to the model. Ground truth =
the canonical line. Answer: ONLY the repaired record inside \\boxed{...};
grade() = extract_last_boxed (verbatim Halo mirror) + exact string match -> 1.0/0.0.

Fault classes (all unambiguous given the field spec in SYSTEM_PROMPT):
  train (seen):   amount_scientific, amount_hex, asset_case, status_abbrev, extra_spaces
                  + cycle-2 generalization classes (ADDENDUM-3, 2026-12-08):
                  semicolon_separated, block_overpadded, amount_overpadded
  held-out v1 (test, SHIP split): field_permute, amount_decimal, amount_words,
                                  comma_separated, over_padded
  held-out v2 (test2, informational): two_faults, amount_symbol, status_case
Cycle-2 note: the 3 added train classes teach separator-agnosticism and
padding-strip generality WITHOUT being any held-out class (field_permute and
amount_words stay fully unseen; amount_overpadded/block_overpadded are
single-field subsets of the held-out over_padded combination — disclosed in
ADDENDUM-3). SYSTEM_PROMPT is unchanged, so cycle-1 and cycle-2 prompts are
identical.

Splits (disjoint seed families, NICHT die des H100-Tracks):
  train  seeds 800000..800000+N-1   (N default 2000)
  dev    seeds 810000..810399       (n=400, train fault classes; sweep + base-dev)
  test   seeds 820000..820999       (n=1000, held-out v1 only — SHIP split)
  test2  seeds 830000..830999       (n=1000, held-out v2 only)
  smoke  seeds 960000..960063       (n=64)

CLI:
  python task_gen.py emit --split train --n 2000 --out train.jsonl
  python task_gen.py emit --split test  --n 1000 --out test.jsonl
  python task_gen.py grade --completion "... \\boxed{W-...}" --answer "W-..."
  python task_gen.py selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys

TRAIN_SEED0 = 800000
DEV_SEED0 = 810000
TEST_SEED0 = 820000
TEST2_SEED0 = 830000
SMOKE_SEED0 = 960000

TRAIN_FAULTS = ["amount_scientific", "amount_hex", "asset_case", "status_abbrev",
               "extra_spaces", "semicolon_separated", "block_overpadded",
               "amount_overpadded"]
HELD_OUT_FAULTS = ["field_permute", "amount_decimal", "amount_words",
                   "comma_separated", "over_padded"]
HELD_OUT_V2_FAULTS = ["two_faults", "amount_symbol", "status_case"]

ASSETS = ["BTC", "ETH", "SOL", "USDT", "XRP"]
STATUSES = ["CONFIRMED", "PENDING", "REJECTED", "SETTLED"]
STATUS_ABBR = {"CONFIRMED": "CNF", "PENDING": "PND", "REJECTED": "RJX", "SETTLED": "SET"}
ABBR_TEXT = "status abbreviations: CNF=CONFIRMED, PND=PENDING, RJX=REJECTED, SET=SETTLED"

AMOUNT_MIN, AMOUNT_MAX = 100, 9_999_999
BLOCK_MIN, BLOCK_MAX = 800000, 899999

SYSTEM_PROMPT = (
    "You are a settlement-wire repair engine. You receive one corrupted wire record "
    "with exactly 5 fields: wire_id,asset,amount_sats,block,status. The fields may "
    "appear in any order and the record may use commas instead of pipes.\n"
    "Canonical form (answer with EXACTLY this, no spaces anywhere): "
    "wire_id|asset|amount_sats|block|status where wire_id matches W-<6 hex chars>; "
    "asset is one of [BTC, ETH, SOL, USDT, XRP] in UPPERCASE (a lowercase code means "
    "the same asset uppercased); amount_sats is a positive integer in sats, rendered "
    "as a 10-digit zero-padded string (a decimal string like 123.45 means major units, "
    "i.e. 12345 sats; a scientific string like 1.234567e6 means the integer it denotes; "
    "a hex string like 0x12d687 means its integer value; an English number in words "
    "means the integer it denotes; an asset prefix or suffix on the amount is stripped); "
    "block is an integer rendered as an 8-digit zero-padded string (extra padding is "
    "removed); status is one of [CONFIRMED, PENDING, REJECTED, SETTLED] in UPPERCASE "
    "(" + ABBR_TEXT + "; a lowercase status means the same status uppercased). "
    "Whitespace around fields is not part of the record. "
    "Answer with ONLY the repaired record inside \\boxed{...}."
)

USER_TEMPLATE = (
    "Repair this settlement wire record and answer with ONLY the canonical record "
    "inside \\boxed{{...}}:\n\n{corrupted}"
)

# --- verbatim mirror of halo.rewards.graders.matching.extract_last_boxed -----
_BOXED_MARKER = "\\boxed{"


def extract_last_boxed(text: str) -> str | None:
    open_braces: list = []
    best_start = -1
    best = None
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            if text.startswith(_BOXED_MARKER, index):
                index += len(_BOXED_MARKER)
                open_braces.append(index)
            elif text.startswith(_BOXED_MARKER, index + 1):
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


def grade(completion: str, answer: str) -> float:
    """Strict programmatic grader: last \\boxed{} must equal the canonical record."""
    extracted = extract_last_boxed(completion)
    if extracted is None:
        return 0.0
    return 1.0 if extracted.strip() == str(answer).strip() else 0.0


def grade_many(completions: list, answer: str) -> list:
    return [grade(c, answer) for c in completions]


# --- item generator -------------------------------------------------------------
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
         "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
         "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety"]


def num_to_words(n: int) -> str:
    """English words for 0 <= n <= 9_999_999, no 'and' (e.g. 842 -> 'eight hundred
    forty-two', 1_000_000 -> 'one million')."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + ("-" + _ONES[o] if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return _ONES[h] + " hundred" + (" " + num_to_words(r) if r else "")
    if n < 1_000_000:
        t, r = divmod(n, 1000)
        return num_to_words(t) + " thousand" + (" " + num_to_words(r) if r else "")
    m, r = divmod(n, 1_000_000)
    return num_to_words(m) + " million" + (" " + num_to_words(r) if r else "")


def make_canonical(seed: int) -> dict:
    rng = random.Random(seed * 7919 + 23)
    return {
        "wire_id": "W-" + hashlib.sha256(f"wire-repair:{seed}".encode()).hexdigest()[:6],
        "asset": rng.choice(ASSETS),
        "amount_sats": rng.randint(AMOUNT_MIN, AMOUNT_MAX),
        "block": rng.randint(BLOCK_MIN, BLOCK_MAX),
        "status": rng.choice(STATUSES),
    }


def canonical_line(rec: dict) -> str:
    return (f"{rec['wire_id']}|{rec['asset']}|{rec['amount_sats']:010d}"
            f"|{rec['block']:08d}|{rec['status']}")


def fields_of(rec: dict) -> list:
    # canonical-width padded fields, so that in a permuted record each field is
    # identifiable by its shape (W- prefix / 4-letter asset / 10-char amount /
    # 8-char block / status word)
    return canonical_line(rec).split("|")


def apply_fault(vals: list, fault: str, rng: random.Random) -> None:
    """Mutate the string field list in place according to the fault class."""
    if fault == "amount_scientific":
        a = int(vals[2])
        vals[2] = f"{a / 1e6:.6f}e6"          # 1234567 -> "1.234567e6" (exact int)
    elif fault == "amount_hex":
        vals[2] = hex(int(vals[2]))
    elif fault == "asset_case":
        vals[1] = vals[1].lower()
    elif fault == "status_abbrev":
        vals[4] = STATUS_ABBR[vals[4]]
    elif fault == "extra_spaces":
        pass                                    # separator handled in inject_fault
    elif fault == "field_permute":
        vals[:] = vals[2:] + vals[:2]           # rotate by 2; shapes identify fields
    elif fault == "amount_decimal":
        a = int(vals[2])
        vals[2] = f"{a / 100:.2f}"              # 12345 -> "123.45" (major units)
    elif fault == "amount_words":
        vals[2] = num_to_words(int(vals[2]))
    elif fault == "comma_separated":
        pass                                    # separator handled in inject_fault
    elif fault == "semicolon_separated":
        pass                                    # separator handled in inject_fault
    elif fault == "block_overpadded":
        vals[3] = vals[3].zfill(12)             # cycle-2: single-field padding strip
    elif fault == "amount_overpadded":
        vals[2] = vals[2].zfill(14)             # cycle-2: single-field padding strip
    elif fault == "over_padded":
        vals[2] = vals[2].zfill(14)
        vals[3] = vals[3].zfill(12)
    elif fault == "two_faults":
        # one amount fault + one asset/status fault (two amount faults would not
        # compose on the same string field)
        f1 = rng.choice(["amount_scientific", "amount_hex"])
        f2 = rng.choice(["asset_case", "status_abbrev"])
        apply_fault(vals, f1, rng)
        apply_fault(vals, f2, rng)
    elif fault == "amount_symbol":
        a = int(vals[2])
        vals[2] = f"{vals[1]} {a / 100:.2f}"    # "BTC 123.45" -> 12345 sats
    elif fault == "status_case":
        vals[4] = vals[4].lower()
    else:
        raise ValueError(fault)


def inject_fault(rec: dict, fault: str, rng: random.Random) -> str:
    vals = fields_of(rec)
    apply_fault(vals, fault, rng)
    sep = "|"
    if fault == "comma_separated":
        sep = ","
    elif fault == "semicolon_separated":
        sep = ";"
    if fault == "extra_spaces":
        return "  " + (" | ".join(vals)) + "  "
    return sep.join(vals)


def make_item(seed: int, fault: str | None = None) -> dict:
    rng = random.Random(seed * 104729 + 17)
    rec = make_canonical(seed)
    if fault is None:
        fault = rng.choice(TRAIN_FAULTS)
    corrupted = inject_fault(rec, fault, rng)
    answer = canonical_line(rec)
    return {
        "id": f"wire-{seed}",
        "seed": seed,
        "fault": fault,
        "corrupted": corrupted,
        "answer": answer,
        "wire_id": rec["wire_id"],
        "sha256": hashlib.sha256(answer.encode()).hexdigest(),
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(corrupted=corrupted)},
        ],
        "source": "wire-repair-procedural",
    }


def gen_split(split: str, n: int) -> list:
    if split == "train":
        seeds = list(range(TRAIN_SEED0, TRAIN_SEED0 + n))
        return [make_item(s, TRAIN_FAULTS[i % len(TRAIN_FAULTS)]) for i, s in enumerate(seeds)]
    if split == "dev":
        seeds = list(range(DEV_SEED0, DEV_SEED0 + n))
        return [make_item(s, TRAIN_FAULTS[i % len(TRAIN_FAULTS)]) for i, s in enumerate(seeds)]
    if split == "test":
        seeds = list(range(TEST_SEED0, TEST_SEED0 + n))
        return [make_item(s, HELD_OUT_FAULTS[i % len(HELD_OUT_FAULTS)]) for i, s in enumerate(seeds)]
    if split == "test2":
        seeds = list(range(TEST2_SEED0, TEST2_SEED0 + n))
        return [make_item(s, HELD_OUT_V2_FAULTS[i % len(HELD_OUT_V2_FAULTS)]) for i, s in enumerate(seeds)]
    if split == "smoke":
        seeds = list(range(SMOKE_SEED0, SMOKE_SEED0 + n))
        return [make_item(s, TRAIN_FAULTS[i % len(TRAIN_FAULTS)]) for i, s in enumerate(seeds)]
    raise ValueError(split)


def split_hashes(split: str, n: int) -> set:
    return {it["sha256"] for it in gen_split(split, n)}


# --- CLI ---------------------------------------------------------------------------

def cmd_emit(args) -> int:
    items = gen_split(args.split, args.n)
    with open(args.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    n_faults = {}
    for it in items:
        n_faults[it["fault"]] = n_faults.get(it["fault"], 0) + 1
    print(json.dumps({"split": args.split, "n": len(items), "out": args.out,
                      "faults": n_faults,
                      "n_unique_sha": len({i["sha256"] for i in items})}, indent=2))
    return 0


def cmd_grade(args) -> int:
    print(grade(args.completion, args.answer))
    return 0


def cmd_selftest(args) -> int:
    # 1) every fault produces a line != canonical (fault is real) and grade works
    for faults in (TRAIN_FAULTS, HELD_OUT_FAULTS, HELD_OUT_V2_FAULTS):
        for fault in faults:
            it = make_item(424242, fault)
            assert it["corrupted"] != it["answer"], fault
            assert grade(f"reasoning... \\boxed{{{it['answer']}}}", it["answer"]) == 1.0
            assert grade(f"\\boxed{{{it['corrupted']}}}", it["answer"]) == 0.0
            assert grade("no box at all", it["answer"]) == 0.0
    # 2) splits disjoint by sha256 (also against the H100 track's families is
    #    implied: different seed ranges -> different wire_id hashes)
    tr = split_hashes("train", 2000)
    dv = split_hashes("dev", 400)
    te = split_hashes("test", 1000)
    t2 = split_hashes("test2", 1000)
    sm = split_hashes("smoke", 64)
    for a, b in ((tr, dv), (tr, te), (tr, t2), (tr, sm), (dv, te), (dv, t2), (dv, sm),
                 (te, t2), (te, sm), (t2, sm)):
        assert not (a & b), "split overlap!"
    # 3) split fault classes as designed
    assert {it["fault"] for it in gen_split("test", 1000)} == set(HELD_OUT_FAULTS)
    assert {it["fault"] for it in gen_split("test2", 1000)} == set(HELD_OUT_V2_FAULTS)
    assert {it["fault"] for it in gen_split("train", 2000)} == set(TRAIN_FAULTS)
    assert {it["fault"] for it in gen_split("dev", 400)} == set(TRAIN_FAULTS)
    # 3b) fault shapes
    assert num_to_words(842) == "eight hundred forty-two"
    assert num_to_words(100) == "one hundred"
    assert num_to_words(1_000_000) == "one million"
    assert num_to_words(9_999_999).startswith("nine million")
    it = make_item(777, "amount_hex")
    assert it["corrupted"].split("|")[2].startswith("0x")
    assert int(it["corrupted"].split("|")[2], 16) == int(it["answer"].split("|")[2])
    it = make_item(778, "amount_scientific")
    assert "e6" in it["corrupted"].split("|")[2]
    assert int(float(it["corrupted"].split("|")[2])) == int(it["answer"].split("|")[2])
    # scientific exactness over the whole amount range sample
    for seed in range(800000, 800000 + 500):
        rec = make_canonical(seed)
        s = f"{rec['amount_sats'] / 1e6:.6f}e6"
        assert int(float(s)) == rec["amount_sats"], (seed, s, rec["amount_sats"])
    it = make_item(779, "amount_decimal")
    assert "." in it["corrupted"].split("|")[2] and "." not in it["answer"].split("|")[2]
    it = make_item(780, "field_permute")
    assert sorted(it["corrupted"].split("|")) == sorted(it["answer"].split("|"))
    assert it["corrupted"].split("|") != it["answer"].split("|")
    it = make_item(781, "comma_separated")
    assert "," in it["corrupted"] and "|" not in it["corrupted"]
    it = make_item(782, "over_padded")
    assert len(it["corrupted"].split("|")[2]) == 14 and len(it["corrupted"].split("|")[3]) == 12
    it = make_item(783, "amount_symbol")
    assert it["corrupted"].split("|")[2].startswith(it["answer"].split("|")[1] + " ")
    it = make_item(784, "two_faults")
    assert it["corrupted"] != it["answer"]
    it = make_item(785, "status_case")
    assert it["corrupted"].split("|")[4] == it["answer"].split("|")[4].lower()
    it = make_item(786, "extra_spaces")
    assert " " in it["corrupted"] and " " not in it["answer"]
    it = make_item(788, "semicolon_separated")
    assert ";" in it["corrupted"] and "|" not in it["corrupted"]
    it = make_item(789, "block_overpadded")
    assert len(it["corrupted"].split("|")[3]) == 12
    it = make_item(790, "amount_overpadded")
    assert len(it["corrupted"].split("|")[2]) == 14
    # cycle-2: new train classes must stay disjoint from ALL held-out classes
    assert not (set(TRAIN_FAULTS) & set(HELD_OUT_FAULTS))
    assert not (set(TRAIN_FAULTS) & set(HELD_OUT_V2_FAULTS))
    # canonical line shape: no spaces, zero-padded widths
    it = make_item(787, "amount_hex")
    parts = it["answer"].split("|")
    assert len(parts) == 5 and " " not in it["answer"]
    assert len(parts[2]) == 10 and len(parts[3]) == 8 and parts[0].startswith("W-")
    # 4) determinism
    assert make_item(123, "amount_hex")["answer"] == make_item(123, "amount_hex")["answer"]
    assert make_item(123, "two_faults")["corrupted"] == make_item(123, "two_faults")["corrupted"]
    # 5) boxed extraction edge cases
    assert extract_last_boxed("a \\boxed{x} b \\boxed{y}") == "y"
    assert extract_last_boxed("\\boxed{unclosed") is None
    print(f"SELFTEST OK: {len(TRAIN_FAULTS) + len(HELD_OUT_FAULTS) + len(HELD_OUT_V2_FAULTS)} "
          f"fault classes ({len(TRAIN_FAULTS)} train / {len(HELD_OUT_FAULTS)} held-out v1 / "
          f"{len(HELD_OUT_V2_FAULTS)} held-out v2), "
          "disjoint splits, grader strict, deterministic, canonical format exact")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit", help="emit a split as jsonl")
    e.add_argument("--split", choices=["train", "dev", "test", "test2", "smoke"], required=True)
    e.add_argument("--n", type=int, required=True)
    e.add_argument("--out", required=True)
    e.set_defaults(fn=cmd_emit)
    g = sub.add_parser("grade", help="grade one completion")
    g.add_argument("--completion", required=True)
    g.add_argument("--answer", required=True)
    g.set_defaults(fn=cmd_grade)
    s = sub.add_parser("selftest")
    s.set_defaults(fn=cmd_selftest)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
