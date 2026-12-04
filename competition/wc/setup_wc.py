#!/usr/bin/env python
"""Create OUR OWN White Circle policies + environment condition for the WC companion
(ft-hf branch, Halo Competition, 2026-12-04). Key-less output: writes only IDs, never
the API key (read from env WHITECIRCLE_API_KEY, never printed, never written).

This mirrors `scripts/before_training/create_whitecircle_policies.py` of our base
(db5cca3f, source: whitecircle) one-to-one in behaviour — same condition name
``halo-grpo``, same policy create params (content_type="any", applies_to="output",
mode="prod"), same reuse/replace/foreign plan, same rewards-block output — but runs
standalone on the `whitecircle` SDK 0.1.0 (the pin of our base) without importing
`halo` (halo/__init__ pulls torch; the policy tool itself needs only the SDK).

Usage (key comes from the keychain subshell, see run_wc_pipeline.sh):
  WHITECIRCLE_API_KEY=$(security find-generic-password -s halo/whitecircle-api-key -w) \
    python setup_wc.py --environment-id c6663b4d-75ec-43d3-a10b-e918848e4ff3 \
    --policies wc_policies.json --region us --dry-run
  ... same without --dry-run, writes wc_setup.json next to the policies file.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

CONDITION_NAME = "halo-grpo"  # same shared condition name as the halo policy tool
API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"


def _api_key() -> str:
    key = os.environ.get(API_KEY_VARIABLE, "").strip()
    if not key:
        raise SystemExit(f"set {API_KEY_VARIABLE} (keychain subshell; never write it to a file)")
    return key


def _rules(spec: dict, rule_cls) -> list:
    return [
        *(rule_cls.flag(text) for text in spec["flagged_content"]),
        *(rule_cls.allow(text) for text in spec.get("allowed_content", [])),
    ]


def _rule_texts(rules) -> list[tuple[str, str]]:
    return sorted(
        (kind, text)
        for rule in rules
        for kind in ("flagged_content", "allowed_content")
        if (text := getattr(rule, kind))
    )


def sync(client, rule_cls, environment_id: str, sets: dict, *, dry_run: bool) -> dict:
    """Each set's policy ids once ``halo-grpo`` selects exactly the file's policies."""
    conditions = client.conditions.list()
    condition = next((c for c in conditions if c.name == CONDITION_NAME), None)
    borrowed = {pid for c in conditions if c is not condition for pid in c.policy_ids}
    owned = set(condition.policy_ids) - borrowed if condition else set()
    existing = {p.name: p.id for p in client.policies.list()}

    reused, replaced, foreign, created = {}, {}, [], []
    ids: dict[str, str] = {}
    for set_name, entry in sets.items():
        specs = entry if isinstance(entry, list) else [
            {
                "name": f"{entry['checklist']} · {item['name']}",
                "flagged_content": item["flagged_content"],
                "allowed_content": [*item.get("allowed_content", []), *entry.get("allowed_content", [])],
            }
            for item in entry["items"]
        ]
        for spec in specs:
            name = spec["name"]
            pid = existing.get(name)
            if pid is None:
                created.append(name)
                continue
            current = client.policies.get(pid).rules
            if _rule_texts(current) == _rule_texts(_rules(spec, rule_cls)):
                reused[name] = pid
                ids[name] = pid
            elif pid in owned:
                replaced[name] = pid
            else:
                foreign.append(name)
    if foreign:
        raise SystemExit(
            f"policies named {foreign} already exist with other rules; rename them or delete them in White Circle"
        )
    if dry_run:
        return {"dry_run": True, "reused": reused, "replaced": replaced, "created": created}

    stale = set(replaced.values())
    if stale:
        assert condition is not None
        kept = [pid for pid in condition.policy_ids if pid not in stale]
        if kept:
            client.conditions.update(condition.id, policy_ids=kept)
        for pid in stale:
            client.policies.delete(pid)
    for set_name, entry in sets.items():
        specs = entry if isinstance(entry, list) else [
            {
                "name": f"{entry['checklist']} · {item['name']}",
                "flagged_content": item["flagged_content"],
                "allowed_content": [*item.get("allowed_content", []), *entry.get("allowed_content", [])],
            }
            for item in entry["items"]
        ]
        for spec in specs:
            name = spec["name"]
            if name in ids:
                continue
            created_p = client.policies.create(
                name=name,
                rules=_rules(spec, rule_cls),
                content_type="any",
                applies_to="output",
                mode="prod",
            )
            ids[name] = created_p.id
    every_id = list(dict.fromkeys(ids.values()))

    if condition is None:
        cond = client.conditions.create(name=CONDITION_NAME, environment_ids=[environment_id], policy_ids=every_id)
    else:
        env_ids = sorted(set(condition.environment_ids) | {environment_id})
        cond = client.conditions.update(condition.id, policy_ids=every_id, environment_ids=env_ids)
    return {
        "dry_run": False,
        "reused": reused,
        "replaced": replaced,
        "created": created,
        "condition": {"id": cond.id, "name": cond.name, "environment_ids": list(cond.environment_ids)},
        "policies": [{"id": ids[spec["name"]], "name": spec["name"]}
                     for entry in sets.values()
                     for spec in (entry if isinstance(entry, list) else [
                         {"name": f"{entry['checklist']} · {item['name']}"} for item in entry["items"]])],
        "environment_id": environment_id,
    }


def rewards_block(environment_id: str, region: str, policy_ids: list[str], set_name: str) -> str:
    """The ``rewards:`` block `halo run create-whitecircle-policies` would print (source: whitecircle)."""
    lines = [
        "rewards:",
        f"  - source: whitecircle",
        f"    name: {set_name}",
        f"    environment_id: {environment_id}",
    ]
    if region != "us":
        lines.append(f"    region: {region}")
    lines.append("    view: final")
    lines.append("    policies: [" + ", ".join(policy_ids) + "]")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--environment-id", default="c6663b4d-75ec-43d3-a10b-e918848e4ff3")
    ap.add_argument("--policies", default=str(Path(__file__).with_name("wc_policies.json")))
    ap.add_argument("--region", default=os.environ.get("WHITECIRCLE_REGION", "us"), choices=["us", "eu"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).with_name("wc_setup.json")))
    args = ap.parse_args()

    import whitecircle as wc

    key = _api_key()
    with open(args.policies) as fh:
        sets = json.load(fh)
    with wc.WhiteCircle(api_key=key, region=args.region, timeout=60.0) as client:
        outcome = sync(client, wc.Rule, args.environment_id, sets, dry_run=args.dry_run)
        usage = client.billing.usage(period=30)
        usage_msg = {"message_count": usage.message.count, "message_cost_micros": usage.message.cost_micros,
                     "total_micros": usage.total_micros}

    if outcome["dry_run"]:
        print(json.dumps({"plan": outcome, "usage_30d": usage_msg}, indent=1))
        return

    policy_ids = [p["id"] for p in outcome["policies"]]
    doc = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment_id": args.environment_id,
        "region": args.region,
        "condition": outcome["condition"],
        "policies": outcome["policies"],
        "sets": {name: "policies" if isinstance(e, list) else "checklist" for name, e in sets.items()},
        "rewards_block": rewards_block(args.environment_id, args.region, policy_ids, next(iter(sets))),
        "sdk": f"whitecircle=={wc.__version__ if hasattr(wc, '__version__') else '0.1.0'}",
        "mirrors": "scripts/before_training/create_whitecircle_policies.py @ base db5cca3f (source: whitecircle)",
        "usage_30d": usage_msg,
        "note": "no API key material in this file; key came from env WHITECIRCLE_API_KEY only",
    }
    with open(args.out, "w") as fh:
        json.dump(doc, fh, indent=1)
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
