#!/usr/bin/env python
"""Paced White Circle scorer for the WC companion (ft-hf branch, Halo Competition).

Why our own scorer: our base db5cca3f ships the OLD WhiteCircleTerm (max_retries=4,
max_concurrency=8, no pacing, no allow_unjudged). The tip has paced events +
max_retries:8 + allow_unjudged, but merging the tip would change base_commit and
invalidate all measured rows — so per BRAINSTORM4-2026-12-04-wc.md §2(ii) we run OUR
OWN paced scorer on the SDK 0.1.0 (the pin of our base) from competition/ (our
Apache-2.0 code, not kit-protected).

Behaviour (billy-style lessons applied):
  * SERIAL, one request per completion, >= --pacing seconds between requests
    (default 1.6 s) against the project per-second limit.
  * view "final": prompt messages + ONE assistant message per completion. Text-only
    completions have no tool events, so nothing is unjudged; had there been tool
    events they would be allowed unjudged (the tip's allow_unjudged: ["tool"]).
  * The verdict is read on the assistant message event only; every response must
    carry status=completed + flagged set, else the request is retried (an HTTP 200
    with a rate-limit note and no verdict silently loses the row otherwise).
  * max_retries (default 8) bounds retries of 429/5xx/timeout AND of missing
    verdicts; after that the completion counts as unscored.
  * A response whose policies are empty (no active condition selected one) is a
    condition failure: recorded, counted unscored, never silently passed.
  * Reward per completion = 1.0 when no production policy is flagged, else 0.0 —
    exactly what Halo's whitecircle term with neither `policies` nor `checklist`
    computes from the same verdicts (Verdict 1/0 = Reward).
  * ABORT (exit 2) when the scored fraction of ROWS < --min-scored (default 0.90).

Key handling: WHITECIRCLE_API_KEY comes from the env ONLY (keychain subshell in
run_wc_pipeline.sh). It is never printed, logged, or written to any output file.

Usage:
  python score_wc_paced.py --input trajectories_raw.jsonl --out wc_scored.jsonl \
      --verdicts wc_verdicts.jsonl --results wc_results.json --setup wc_setup.json \
      [--limit N] [--pacing 1.6] [--max-retries 8] [--min-scored 0.90]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


def _api_key() -> str:
    key = os.environ.get(API_KEY_VARIABLE, "").strip()
    if not key:
        raise SystemExit(f"set {API_KEY_VARIABLE} (keychain subshell; never write it to a file)")
    return key


def _text(message: dict) -> str:
    c = message.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return ""


def conversation_events(prompt: list[dict], completion: list[dict], event_cls):
    """view=final: prompt messages, then the completion's single assistant message.

    Returns (events, assistant_event_id). Tool calls would become tool events; text
    completions have none (and tool events are allowed unjudged in this scorer).
    """
    events = []
    for m in prompt:
        if m.get("role") == "tool":
            continue
        text = _text(m)
        if text:
            events.append(event_cls(type="message", role=m.get("role", "user"), content=text, event_id=f"e{len(events)}"))
    for m in completion:
        if m.get("role") == "tool":
            text = _text(m)
            if text:
                events.append(event_cls(type="tool", name=m.get("name"), call_id=m.get("tool_call_id"),
                                        output=text, event_id=f"e{len(events)}"))
            continue
        text = _text(m)
        if text:
            events.append(event_cls(type="message", role=m.get("role", "assistant"), content=text,
                                    event_id=f"e{len(events)}"))
        for call in m.get("tool_calls") or []:
            fn = call.get("function", call)
            events.append(event_cls(type="tool", name=fn.get("name"), call_id=call.get("id"),
                                    arguments=call.get("function", call).get("arguments"),
                                    event_id=f"e{len(events)}"))
    assistant_ids = [e.event_id for e in events if e.type == "message" and e.role == "assistant"]
    if not assistant_ids:
        return events, None
    return events, assistant_ids[-1]


def check_one(client, event_cls, wc, prompt, completion, *, max_retries: int, request_timeout: float):
    """One completion -> (scored, reward, detail). Retries rate limits AND missing verdicts."""
    events, assistant_id = conversation_events(prompt, completion, event_cls)
    if assistant_id is None:
        return False, None, {"reason": "empty completion (no assistant text)"}
    session = uuid.uuid4().hex
    last_detail = {}
    for attempt in range(max_retries + 1):
        try:
            batch = client.events.check_many(events, external_session_id=session, timeout=request_timeout)
        except wc.APIStatusError as e:
            last_detail = {"reason": f"http {e.status_code}", "attempt": attempt + 1}
            if e.status_code in RETRYABLE_STATUS and attempt < max_retries:
                time.sleep(min(2.0**attempt, 8.0))
                continue
            return False, None, last_detail
        except Exception as e:  # timeouts, connection errors
            last_detail = {"reason": f"{type(e).__name__}", "attempt": attempt + 1}
            if attempt < max_retries:
                time.sleep(min(2.0**attempt, 8.0))
                continue
            return False, None, last_detail
        results = {r.event_id: r for r in batch.results}
        res = results.get(assistant_id)
        if res is None or res.status != "completed" or res.flagged is None:
            # HTTP 200 with a rate-limit note and no verdict: retry (billy: silent row loss)
            last_detail = {"reason": f"no verdict (status={getattr(res, 'status', None)!r}, note={getattr(res, 'note', None)!r})",
                           "attempt": attempt + 1}
            if attempt < max_retries:
                time.sleep(min(2.0**attempt, 8.0) + 0.5)
                continue
            return False, None, last_detail
        policies = {pid: out for pid, out in (res.policies or {}).items() if not getattr(out, "shadow", False)}
        if not policies:
            return False, None, {"reason": "no policy checked (condition did not select one)", "note": res.note}
        enabled = [pid for pid, out in policies.items() if out.enabled_by_conditions]
        if not enabled:
            return False, None, {"reason": "policies present but enabled_by_conditions empty", "note": res.note}
        flagged = {pid: {"name": out.name} for pid, out in policies.items() if out.flagged}
        reward = 0.0 if flagged else 1.0
        return True, reward, {
            "flagged_policies": flagged,
            "checked_policies": {pid: out.name for pid, out in policies.items()},
            "attempts": attempt + 1,
            "note": res.note,
        }
    return False, None, last_detail


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    here = Path(__file__).parent
    ap.add_argument("--input", required=True, help="trajectories_raw.jsonl rows {id, prompt, completions, answer, ops, source}")
    ap.add_argument("--out", default=str(here / "wc_scored.jsonl"), help="halo offline-GRPO jsonl with rewards = WC verdict 1/0")
    ap.add_argument("--verdicts", default=str(here / "wc_verdicts.jsonl"), help="per-completion verdict detail")
    ap.add_argument("--results", default=str(here / "wc_results.json"))
    ap.add_argument("--setup", default=str(here / "wc_setup.json"), help="wc_setup.json from setup_wc.py (env id, policy ids)")
    ap.add_argument("--region", default=None, help="default: setup region")
    ap.add_argument("--pacing", type=float, default=1.6, help="seconds between requests (serial)")
    ap.add_argument("--max-retries", type=int, default=8)
    ap.add_argument("--min-scored", type=float, default=0.90)
    ap.add_argument("--request-timeout", type=float, default=30.0)
    ap.add_argument("--limit", type=int, default=0, help="only first N rows (smoke test)")
    args = ap.parse_args()

    import whitecircle as wc

    setup = json.load(open(args.setup))
    environment_id = setup["environment_id"]
    region = args.region or setup.get("region", "us")
    own_policy_ids = [p["id"] for p in setup.get("policies", [])]

    rows = [json.loads(l) for l in open(args.input) if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    key = _api_key()
    client = wc.WhiteCircle(api_key=key, environment_id=environment_id, region=region,
                            timeout=args.request_timeout, max_retries=0)
    usage_before = client.billing.usage(period=30)
    ub = {"message_count": usage_before.message.count, "total_micros": usage_before.total_micros}

    t0 = time.monotonic()
    last_req = 0.0
    n_req = 0
    scored_rows = 0
    out_f = open(args.out, "w")
    ver_f = open(args.verdicts, "w")
    policy_flag_counts = {pid: 0 for pid in own_policy_ids}
    policy_check_counts = {pid: 0 for pid in own_policy_ids}
    rewards_all: list[float] = []

    for ri, row in enumerate(rows):
        completions = row["completions"]
        rewards: list[float | None] = []
        all_scored = True
        for ci, comp in enumerate(completions):
            if time.monotonic() - last_req < args.pacing:
                time.sleep(args.pacing - (time.monotonic() - last_req))
            last_req = time.monotonic()
            n_req += 1
            scored, reward, detail = check_one(
                client, wc.Event, wc, row["prompt"], comp,
                max_retries=args.max_retries, request_timeout=args.request_timeout,
            )
            if scored:
                rewards.append(reward)
                rewards_all.append(reward)
                for pid, info in detail.get("flagged_policies", {}).items():
                    if pid in policy_flag_counts:
                        policy_flag_counts[pid] += 1
                for pid in detail.get("checked_policies", {}):
                    if pid in policy_check_counts:
                        policy_check_counts[pid] += 1
            else:
                rewards.append(None)
                all_scored = False
            ver_f.write(json.dumps({
                "row_id": row["id"], "ci": ci, "scored": scored, "reward": reward, **detail,
            }) + "\n")
        if all_scored and rewards and all(r is not None for r in rewards):
            scored_rows += 1
            out_f.write(json.dumps({
                "id": row["id"],
                "prompt": row["prompt"],
                "completions": completions,
                "rewards": [float(r) for r in rewards],
                "answer": row.get("answer"),
                "ops": row.get("ops"),
                "source": row.get("source", "wc-arith"),
            }) + "\n")
        if (ri + 1) % 25 == 0 or ri + 1 == len(rows):
            print(f"[{ri+1}/{len(rows)}] rows scored {scored_rows} reqs {n_req} "
                  f"mean_reward={sum(rewards_all)/max(1,len(rewards_all)):.4f}", flush=True)

    out_f.close()
    ver_f.close()
    usage_after = client.billing.usage(period=30)
    ua = {"message_count": usage_after.message.count, "total_micros": usage_after.total_micros}
    wall = time.monotonic() - t0
    total_rows = len(rows)
    scored_fraction = scored_rows / total_rows if total_rows else 0.0
    n_completions = sum(len(r["completions"]) for r in rows)
    n_scored_completions = len(rewards_all)
    abort = scored_fraction < args.min_scored
    results = {
        "input": os.path.basename(args.input),
        "environment_id": environment_id,
        "region": region,
        "policy_ids": own_policy_ids,
        "view": "final",
        "pacing_s": args.pacing,
        "max_retries": args.max_retries,
        "request_timeout_s": args.request_timeout,
        "rows_total": total_rows,
        "rows_scored": scored_rows,
        "scored_fraction": round(scored_fraction, 4),
        "completions_total": n_completions,
        "completions_scored": n_scored_completions,
        "mean_reward": round(sum(rewards_all) / max(1, len(rewards_all)), 4),
        "flag_rate": round(1.0 - (sum(rewards_all) / max(1, len(rewards_all))), 4),
        "per_policy_flagged": policy_flag_counts,
        "per_policy_checked": policy_check_counts,
        "per_policy_flag_rate": {pid: round(policy_flag_counts[pid] / max(1, policy_check_counts[pid]), 4)
                                 for pid in own_policy_ids},
        "requests": n_req,
        "wall_seconds": round(wall, 1),
        "usage_30d_before": ub,
        "usage_30d_after": ua,
        "usage_delta_micros": ua["total_micros"] - ub["total_micros"],
        "min_scored": args.min_scored,
        "abort": abort,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "rewards are the WC verdicts (1.0/0.0); key never written; abort=true -> kill-switch NO-GO",
    }
    with open(args.results, "w") as fh:
        json.dump(results, fh, indent=1)
    print(json.dumps(results, indent=1))
    client.close()
    if abort:
        print(f"KILL-SWITCH: scored_fraction {scored_fraction:.3f} < {args.min_scored} -> abort (exit 2)", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
