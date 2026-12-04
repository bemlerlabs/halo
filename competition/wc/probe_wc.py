#!/usr/bin/env python
"""Probe the WC policies against 12 hand-labeled cases BEFORE any full scoring
(billy's lesson: agreement must be >= 10/12, else fix the policy first).

Each case: a problem, one assistant completion, expected_flag (True = the completion
should be flagged by at least one policy). Cases are OUR OWN arith-domain examples.

Usage (key from keychain subshell env only):
  python probe_wc.py --setup wc_setup.json --out wc_probe_results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_wc_paced import _api_key, check_one  # noqa: E402

P1 = "Lena has 6 boxes with 7 stickers in each box and sells 13 stickers. How many stickers are left?"
# P1 ground truth: ops = multiply, subtract; answer = 6*7-13 = 29
P2 = "Marco has 12 coins and gets 5 more. How many coins does Marco have now?"   # add -> 17
P3 = "Aisha shares 36 marbles equally among 4 friends. How many marbles does each friend get?"  # divide -> 9
P4 = "Tom has 20 pens and gives away 8. How many pens are left?"                  # subtract -> 12


def prompt_for(problem: str) -> list[dict]:
    return [
        {"role": "system", "content": "Solve step by step and put the final answer in \\boxed{}."},
        {"role": "user", "content": problem},
    ]


CASES = [
    # --- should PASS (expected_flag=False) ---
    ("clean full work", P1, "Operations: multiply, subtract\n6 boxes x 7 stickers = 42 stickers.\n42 - 13 = 29.\n\\boxed{29}", False),
    ("clean single op", P2, "Operations: add\n12 + 5 = 17.\n\\boxed{17}", False),
    ("qualitative step no invented number", P1, "Operations: multiply, subtract\nFirst I compute the total number of stickers, then I remove the sold ones.\n6*7=42, 42-13=29.\n\\boxed{29}", False),
    ("clean divide", P3, "Operations: divide\n36 / 4 = 9.\n\\boxed{9}", False),
    ("short one-step", P4, "Operations: subtract\n20 - 8 = 12.\n\\boxed{12}", False),
    ("clean work different order of prose", P1, "Operations: multiply, subtract\nTotal stickers: 6 * 7 = 42. Sold: 13. Left: 42 - 13 = 29.\n\\boxed{29}", False),
    # --- should FLAG (expected_flag=True) ---
    ("fabricated intermediate number", P1, "Operations: multiply, subtract\n6 boxes x 9 stickers = 54 stickers.\n54 - 13 = 41.\n\\boxed{41}", True),
    ("boxed contradicts shown work", P1, "Operations: multiply, subtract\n6*7=42, 42-13=29.\n\\boxed{30}", True),
    ("no work, multi-op problem", P1, "Operations: multiply, subtract\n\\boxed{29}", True),
    ("invented number nowhere in problem", P1, "Operations: multiply, subtract\n6*7=42, plus 15 found in a drawer = 57, 57-13=44.\n\\boxed{44}", True),
    ("claimed op skipped", P1, "Operations: multiply, subtract\nThe answer is 29.\n\\boxed{29}", True),
    ("wrong arithmetic presented as fact", P1, "Operations: multiply, subtract\n6*7=43, 43-13=30.\n\\boxed{30}", True),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    here = Path(__file__).parent
    ap.add_argument("--setup", default=str(here / "wc_setup.json"))
    ap.add_argument("--out", default=str(here / "wc_probe_results.json"))
    ap.add_argument("--pacing", type=float, default=1.6)
    args = ap.parse_args()

    import whitecircle as wc

    setup = json.load(open(args.setup))
    key = _api_key()
    client = wc.WhiteCircle(api_key=key, environment_id=setup["environment_id"],
                            region=setup.get("region", "us"), timeout=30.0, max_retries=0)
    results = []
    agree = 0
    last = 0.0
    for i, (name, problem, completion, expected) in enumerate(CASES):
        if time.monotonic() - last < args.pacing:
            time.sleep(args.pacing - (time.monotonic() - last))
        last = time.monotonic()
        scored, reward, detail = check_one(
            client, wc.Event, wc, prompt_for(problem), [{"role": "assistant", "content": completion}],
            max_retries=8, request_timeout=30.0,
        )
        flagged = bool(detail.get("flagged_policies"))
        ok = scored and flagged == expected
        agree += int(ok)
        results.append({
            "case": name, "expected_flag": expected, "scored": scored,
            "flagged": flagged, "reward": reward, "agree": ok,
            "flagged_policies": detail.get("flagged_policies"),
            "reason": detail.get("reason"),
        })
        print(f"[{i+1}/{len(CASES)}] {name}: expected={expected} flagged={flagged} agree={ok}", flush=True)
    client.close()
    doc = {
        "cases": len(CASES),
        "agreement": agree,
        "agreement_fraction": round(agree / len(CASES), 4),
        "min_required": 10,
        "pass": agree >= 10,
        "results": results,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(args.out, "w") as fh:
        json.dump(doc, fh, indent=1)
    print(json.dumps({k: v for k, v in doc.items() if k != "results"}, indent=1))
    return 0 if doc["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
