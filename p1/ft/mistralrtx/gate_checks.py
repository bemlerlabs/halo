#!/usr/bin/env python3
"""Pre-commit gates for branch ft-mistral-rtx6000pro (run in the worktree
~/halo-work/wt-mistral-rtx).

  1. Kit-Gate: git diff --quiet <base> HEAD -- scripts/benchmarks/reference/ tests/common/  (rc=0)
  2. Key-Scan over `git show HEAD` (message + full patch): 0 hits on the secret
     pattern set (same families as ~/halo-work/key_scan_staged.sh) + exact-value
     scan against the Keychain keys via subshell (values never printed; only counts).
  3. Manifest: competition/submission.yaml parses (PyYAML), recursive key-set
     == template key-set (git show <base>:competition/submission.yaml, extra.*
     allowed), field types match template types, no quoted numbers,
     base_commit == db5cca3f..., partner_tracks == [] (HF Jobs Compute ist
     deklarationslos — Allowlist-Subset), run.hardware == "RTX 6000 PRO" exakt
     aus dem Enum.
  4. p1/ft/mistralrtx/result.json == manifest result block (root result.json wird
     von der Haupt-Session beim Push aus dieser Datei geschrieben; eigene Dateien
     dieser Session sind auf p1/ft/mistralrtx/** + competition/{submission.yaml,
     SUBMISSION.md} + reviews/IMPL-FT-MISTRAL-RTX-20261207.md beschraenkt).
  5. All changed files < 10 MB.

Usage: python3 gate_checks.py [ref]   (default HEAD)  — exit 0 = all green.
"""
import json
import os
import re
import subprocess
import sys

REPO = "/Users/sanji/halo-work/wt-mistral-rtx"
BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
ALLOWLIST = {"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"}
HW_ENUM = {"H100", "H200", "B200", "B300", "RTX 6000 PRO"}
RESULT_JSON = os.path.join(REPO, "p1", "ft", "mistralrtx", "result.json")

SECRET_PATTERNS = [
    r"hf_[A-Za-z0-9_-]{20,}",
    r"gh[pousr]_[A-Za-z0-9]{20,}",
    r"github_pat_[A-Za-z0-9_]{20,}",
    r"glpat-[A-Za-z0-9_-]{20,}",
    r"sk-or-[A-Za-z0-9_-]{20,}",
    r"sk-[A-Za-z0-9_-]{32,}",
    r"wceu-[A-Za-z0-9_-]{16,}",
    r"wcus-[A-Za-z0-9_-]{16,}",
    r"AKIA[0-9A-Z]{16}",
    r"AIza[A-Za-z0-9_-]{35}",
    r"xox[baprs]-[A-Za-z0-9-]{10,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"eyJ[A-Za-z0-9_-]{20,}",
    r"b10[A-Za-z0-9]{20,}",
    r"(HF_TOKEN|API_KEY|TOKEN|SECRET|PASSWORD)[=:][ \t]*[A-Za-z0-9_+/.-]{24,}",
]

# keychain entries whose exact values are scanned (values loaded in a subshell, never printed)
KEYCHAIN_ENTRIES = [
    "halo/hf-token", "halo/tavily-api-key", "halo/brev-api-key",
    "halo/whitecircle-api-key", "halo/baseten-api-key",
]


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True).stdout


def key_set(d, prefix=""):
    ks = set()
    if isinstance(d, dict):
        for k, v in d.items():
            ks.add(f"{prefix}{k}")
            ks |= key_set(v, f"{prefix}{k}.")
    elif isinstance(d, list):
        for v in d:
            ks |= key_set(v, f"{prefix}[].")
    return ks


def types(d, prefix=""):
    t = {}
    if isinstance(d, dict):
        for k, v in d.items():
            t[f"{prefix}{k}"] = type(v).__name__
            t.update(types(v, f"{prefix}{k}."))
    elif isinstance(d, list):
        for v in d:
            t.update(types(v, f"{prefix}[]."))
    return t


def value_scan(blob: str) -> int:
    """Exact-value scan against Keychain keys. Values are read inside a subshell
    and only counts come back — values are never printed or stored."""
    script = (
        "hits=0; "
        + "; ".join(
            f'v="$(security find-generic-password -s \"{k}\" -w 2>/dev/null)"; '
            f'if [ -n "$v" ] && [ ${{#v}} -ge 8 ]; then n=$(grep -c -F -- "$v" "$1" 2>/dev/null || true); '
            f'echo "{k}: $n"; hits=$((hits+n)); fi; unset v'
            for k in KEYCHAIN_ENTRIES
        )
        + '; echo "VALUE_HITS=$hits"'
    )
    r = subprocess.run(["bash", "-c", script, "_", "/tmp/mistralrtx_gate_blob.txt"],
                       capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("halo/"):
            print("   value-scan", line)
    m = re.search(r"VALUE_HITS=(\d+)", r.stdout)
    return int(m.group(1)) if m else -1


def main() -> int:
    import yaml

    ref = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
    fails = []

    # 1. Kit-Gate
    r = subprocess.run(
        ["git", "-C", REPO, "diff", "--quiet", BASE, ref, "--",
         "scripts/benchmarks/reference/", "tests/common/"],
        capture_output=True, text=True,
    )
    print(f"[{'PASS' if r.returncode == 0 else 'FAIL'}] 1 Kit-Gate rc={r.returncode}")
    if r.returncode != 0:
        fails.append("kit-gate")

    # 2. Key-Scan over git show
    blob = git("show", ref)
    with open("/tmp/mistralrtx_gate_blob.txt", "w") as f:
        f.write(blob)
    hits = []
    for pat in SECRET_PATTERNS:
        for m in re.finditer(pat, blob):
            hits.append((pat, m.group(0)[:24] + "…"))
    vh = value_scan(blob)
    ok_scan = not hits and vh == 0
    print(f"[{'PASS' if ok_scan else 'FAIL'}] 2 Key-Scan pattern_hits={len(hits)} value_hits={vh}")
    if not ok_scan:
        fails.append("key-scan")
        for h in hits[:10]:
            print("   ", h)

    # 3. Manifest checks
    try:
        manifest = yaml.safe_load(open(f"{REPO}/competition/submission.yaml"))
        template = yaml.safe_load(git("show", f"{BASE}:competition/submission.yaml"))
    except Exception as e:
        print(f"[FAIL] 3 manifest parse: {e}")
        return 1
    mk, tk = key_set(manifest), key_set(template)
    extra_mk = {k for k in mk if k.startswith("extra.")}
    missing = sorted(k for k in tk if k not in mk and not k.startswith("extra."))
    # list-item keys (points.[].label, agents.[].name) are not new fields when the
    # parent list key exists in the template
    added = sorted(k for k in mk - tk
                   if k not in extra_mk and not ("[]." in k and k.split("[].")[0].rstrip(".") in tk))
    ok_keys = not missing and not added
    print(f"[{'PASS' if ok_keys else 'FAIL'}] 3a Manifest key-set == template (missing={missing[:5]}, added={added[:5]})")
    if not ok_keys:
        fails.append("manifest-keys")

    mt, tt = types(manifest), types(template)
    type_diffs = []
    for k in tk:
        if k in mt and mt[k] != tt[k] and not k.startswith("extra."):
            if tt[k] != "NoneType":
                type_diffs.append((k, tt[k], mt[k]))
    print(f"[{'PASS' if not type_diffs else 'FAIL'}] 3b Manifest types == template {type_diffs[:5]}")
    if type_diffs:
        fails.append("manifest-types")

    def walk_strings(d, prefix=""):
        out = []
        if isinstance(d, dict):
            for k, v in d.items():
                out += walk_strings(v, f"{prefix}{k}.")
        elif isinstance(d, list):
            for v in d:
                out += walk_strings(v, f"{prefix}[].")
        elif isinstance(d, str):
            out.append((prefix.rstrip("."), d))
        return out

    quoted_nums = [(p, s) for p, s in walk_strings(manifest) if re.fullmatch(r"-?\d+(\.\d+)?", s)]
    print(f"[{'PASS' if not quoted_nums else 'FAIL'}] 3c no quoted numbers {quoted_nums[:3]}")
    if quoted_nums:
        fails.append("quoted-numbers")

    bc = manifest.get("base_commit", "")
    ok_bc = bc == BASE
    print(f"[{'PASS' if ok_bc else 'FAIL'}] 3d base_commit == {BASE[:12]}… ({bc[:12]}…)")
    if not ok_bc:
        fails.append("base_commit")
    pt = manifest.get("partner_tracks", [])
    ok_pt = set(pt) <= ALLOWLIST and pt == []
    print(f"[{'PASS' if ok_pt else 'FAIL'}] 3e partner_tracks == [] (HF Jobs Compute deklarationslos; ⊆ allowlist) got={pt}")
    if not ok_pt:
        fails.append("partner_tracks")
    hw = (manifest.get("run") or {}).get("hardware", "")
    ok_hw = hw in HW_ENUM and hw == "RTX 6000 PRO"
    print(f"[{'PASS' if ok_hw else 'FAIL'}] 3f run.hardware == \"RTX 6000 PRO\" exakt aus Enum (got={hw!r})")
    if not ok_hw:
        fails.append("hardware")

    # 4. result.json (in-dir) == manifest result block
    try:
        rj = json.load(open(RESULT_JSON))
        mres = manifest.get("result", {})
        pairs = [
            ("track", rj.get("track"), manifest.get("track")),
            ("metric", rj.get("metric"), mres.get("metric")),
            ("unit", rj.get("unit"), mres.get("unit")),
            ("baseline", rj.get("baseline"), mres.get("baseline")),
            ("value", rj.get("value"), mres.get("value")),
            ("repeats", rj.get("repeats"), mres.get("repeats")),
            ("seed", rj.get("seed"), mres.get("seed")),
        ]
        pts_m = mres.get("points", [])
        pts_r = rj.get("points", [])
        ok_pts = len(pts_m) == len(pts_r) and all(
            pm.get("label") == pr.get("label") and pm.get("baseline") == pr.get("baseline")
            and pm.get("value") == pr.get("value")
            for pm, pr in zip(pts_m, pts_r))
        diffs = [(k, a, b) for k, a, b in pairs if a != b]
        ok_rj = not diffs and ok_pts
        print(f"[{'PASS' if ok_rj else 'FAIL'}] 4 p1/ft/mistralrtx/result.json == manifest result (diffs={diffs}, points_ok={ok_pts})")
        if not ok_rj:
            fails.append("result.json==manifest")
    except FileNotFoundError:
        print("[FAIL] 4 p1/ft/mistralrtx/result.json fehlt")
        fails.append("result.json")

    # 5. file sizes
    names = git("diff", "--name-only", BASE, ref).split()
    big = []
    for n in names:
        try:
            sz = int(git("cat-file", "-s", f"{ref}:{n}").strip())
        except Exception:
            continue
        if sz >= 10 * 1024 * 1024:
            big.append((n, sz))
    print(f"[{'PASS' if not big else 'FAIL'}] 5 changed files < 10 MB ({len(names)} files, big={big})")
    if big:
        fails.append("file-sizes")

    print("GATE_VERDICT:", "GREEN" if not fails else f"RED ({fails})")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
