#!/usr/bin/env python3
"""analyze_math.py -- accuracy vs thinking budget per effort, from unbudgeted traces + truncated continuations.

usage: optim/.venv/bin/python -I analyze_math.py [EFFORT ...]     (reads optim/results/math-EFFORT.jsonl and
       optim/results/trunc-EFFORT.jsonl when present)
At budget B an item scores its own answer if its reasoning ended within B, else the continuation forced at B.
"inf" = the unbudgeted run as-is (a trace still thinking at 160K scores 0).
"""
import json, os, sys, statistics as st
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mathgrade import correct

R = os.path.expandvars("$ML_WORK/optim/results")
BUDGETS = [2048, 4096, 8192, 16384, 32768, 65536, 131072]


def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def main():
    efforts = sys.argv[1:] or ["off", "low", "high", "xhigh"]
    for e in efforts:
        base = [y for y in load(f"{R}/math-{e}.jsonl") if y.get("ok")]
        if not base:
            continue
        cont = {(y["src"], y["budget"]): y for y in load(f"{R}/trunc-{e}.jsonl") if y.get("ok")}
        rows = []
        for y in base:
            u = y.get("usage") or {}
            L = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            C = u.get("completion_tokens") or 0
            rows.append(dict(y=y, L=L, C=C, ok_inf=correct(y.get("content"), y["gold"]) and y["finish_reason"] == "stop"))
        n = len(rows)
        sets = sorted({r["y"]["set"] for r in rows})
        print(f"\n=== effort {e}: {n} traces; reasoning tokens median {st.median([r['L'] for r in rows]):.0f}, "
              f"p90 {sorted(r['L'] for r in rows)[int(.9 * n) - 1]}, max {max(r['L'] for r in rows)}; "
              f"finish {dict((f, sum(r['y']['finish_reason'] == f for r in rows)) for f in {'stop', 'length'})}")
        hdr = f"{'budget':>8} {'hit%':>6} {'missing':>7} " + " ".join(f"{s:>7}" for s in sets) + f" {'ALL':>7} {'mean tok':>8}"
        print(hdr)
        for B in BUDGETS + ["inf"]:
            acc = defaultdict(list)
            toks, hit, missing = [], 0, 0
            for r in rows:
                y = r["y"]
                if B == "inf" or r["L"] <= B:
                    ok = r["ok_inf"]
                    toks.append(r["C"])
                else:
                    hit += 1
                    c = cont.get((y["id"], B))
                    if c is None:
                        missing += 1
                        ok = False
                    else:
                        ok = correct(c.get("content"), y["gold"])
                        toks.append(B + ((c.get("usage") or {}).get("completion_tokens") or 0))
                acc[y["set"]].append(ok)
                acc["ALL"].append(ok)
            print(f"{str(B):>8} {100 * hit / n:6.1f} {missing:7d} " +
                  " ".join(f"{100 * sum(acc[s]) / len(acc[s]):7.1f}" for s in sets) +
                  f" {100 * sum(acc['ALL']) / n:7.1f} {st.mean(toks) if toks else 0:8.0f}")


if __name__ == "__main__":
    main()
