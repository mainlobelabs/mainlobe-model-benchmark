#!/usr/bin/env python3
"""analyze_side.py -- none vs repetition_penalty 1.05 on the side-effect suite (results/side.jsonl), 2026-12-06.

  HumanEval+: writes optim/side-he/gen.jsonl (T=1 none, T=2 rep105) and runs the HumanEval+ harness's grade_he.sh (sandboxed,
              no network): pass@1 per arm and discordant pairs.
  MMLU-Pro:   accuracy per arm (last "Answer: X"), paired discordance, length stops.
  AIME:       accuracy per arm (math-verify), reasoning tokens.
  All suites: length stops and degenerate replies per arm.
usage: optim/.venv/bin/python -I analyze_side.py
"""
import json, os, re, subprocess, sys, statistics as st
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mathgrade import correct
from loop_score import degenerate

O = os.path.expandvars("$ML_WORK/optim")
rows = {}
for l in open(f"{O}/results/side.jsonl"):
    x = json.loads(l)
    if x.get("ok") and x["id"] not in rows:
        rows[x["id"]] = x
by = defaultdict(lambda: defaultdict(dict))  # suite -> arm -> key -> row
for x in rows.values():
    key = x["id"].split("-", 2)[2]
    by[x["suite"]][x["arm"]][key] = x


def health(xs):
    xs = list(xs)
    deg = sum(1 for x in xs if degenerate((x.get("reasoning_content") or "") + "\n" + (x.get("content") or "")))
    ln = sum(x.get("finish_reason") == "length" for x in xs)
    rt = [((x.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for x in xs]
    return f"n={len(xs)} length={ln} degenerate={deg} reason-tok median={st.median(rt) if rt else 0:.0f}"


def paired(suite, okf):
    a, b = by[suite]["none"], by[suite]["rep105"]
    keys = sorted(set(a) & set(b))
    na = sum(okf(a[k]) for k in keys); nb = sum(okf(b[k]) for k in keys)
    w = sum(okf(b[k]) and not okf(a[k]) for k in keys); l = sum(okf(a[k]) and not okf(b[k]) for k in keys)
    print(f"  paired n={len(keys)}: none {na} ({100 * na / max(1, len(keys)):.1f}%), rep105 {nb} "
          f"({100 * nb / max(1, len(keys)):.1f}%); rep105 wins {w}, losses {l}")


print("== MMLU-Pro (effort low)")
def mmlu_ok(x):
    m = re.findall(r"Answer:\s*\**\s*\(?([A-J])\b", x.get("content") or "")
    return bool(m) and m[-1] == x["gold"]
for arm in ("none", "rep105"):
    print(f"  {arm:7s} {health(by['mmlu'][arm].values())}")
paired("mmlu", mmlu_ok)

print("== AIME 2025+2026 (effort high, no budget)")
for arm in ("none", "rep105"):
    print(f"  {arm:7s} {health(by['aime'][arm].values())}")
paired("aime", lambda x: x.get("finish_reason") == "stop" and correct(x.get("content"), x["gold"]))

print("== writing (rep105 only here; writing-default.jsonl is the none arm)")
print(f"  rep105  {health(by['writing']['rep105'].values())}")

print("== HumanEval+ (effort low)")
for arm in ("none", "rep105"):
    print(f"  {arm:7s} {health(by['he'][arm].values())}")
od = f"{O}/side-he"
os.makedirs(od, exist_ok=True)
with open(f"{od}/gen.jsonl", "w") as f:
    for arm, T in (("none", 1), ("rep105", 2)):
        for x in by["he"][arm].values():
            u = x.get("usage") or {}
            f.write(json.dumps({"task_id": x["task_id"], "T": T, "content": x.get("content") or "",
                                "finish": x.get("finish_reason"), "ctoks": u.get("completion_tokens"),
                                "wall": x.get("elapsed_s", 0)}) + "\n")
r = subprocess.run(["bash", os.path.expandvars("$ML_EVAL/scripts/grade_he.sh"), od], capture_output=True, text=True)
print("  (T=1 = none, T=2 = rep105)")
print("  " + (r.stdout.strip() or r.stderr.strip()[-800:]).replace("\n", "\n  "))
