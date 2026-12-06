#!/usr/bin/env python3
"""Score generate.py replies to the ruler_*.jsonl sets.

    python3 score_ruler.py REPLIES.jsonl [REPLIES_B.jsonl ...]

Per task and length: mean score (niah_multikey: fraction of the 4 values; vt: recall of the 5 chain variables, with
precision against the distractor chains shown separately; cwe: recall of the 10 common words). Only the visible
answer (content) is scored, not the reasoning. Gate (with qa-quant-calibration.md §5/§6): a candidate's per-length
mean must not fall more than one item's worth below the baseline's, and 240K must not collapse relative to 32K.
"""
import json, re, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def score(task, ans, content):
    c = content or ""
    if task == "niah_multikey":
        return sum(v in c for v in ans.values()) / len(ans), None
    if task == "vt":
        found = set(re.findall(r"\b[A-Z]{5}\b", c))
        rec = sum(v in found for v in ans["vars"]) / len(ans["vars"])
        extra = sum(v in found for v in ans["distractors"])
        prec = len(set(ans["vars"]) & found) / max(1, len(set(ans["vars"]) & found) + extra)
        return rec, prec
    if task == "cwe":
        words = set(re.findall(r"[a-z]+", c.lower()))
        return sum(w in words for w in ans["words"]) / len(ans["words"]), None
    raise ValueError(task)


def main():
    sets = {}
    for f in sorted(HERE.glob("ruler_*.jsonl")):
        for l in open(f):
            x = json.loads(l)
            sets[x["id"]] = x
    for path in sys.argv[1:]:
        agg = defaultdict(list)
        prec = defaultdict(list)
        n_len = 0
        for l in open(path):
            r = json.loads(l)
            x = sets.get(r["id"])
            if not x or not r.get("ok"):
                continue
            s, p = score(x["task"], x["answer"], r.get("content"))
            agg[(x["length"], x["task"])].append(s)
            n_len += r.get("finish_reason") == "length"
            if p is not None:
                prec[(x["length"], x["task"])].append(p)
        print(f"== {path}  ({n_len} replies ended at max_tokens)")
        for L in sorted({k[0] for k in agg}):
            row = []
            for t in ("niah_multikey", "vt", "cwe"):
                v = agg.get((L, t), [])
                pv = prec.get((L, t), [])
                row.append(f"{t} {sum(v) / len(v):.2f} (n={len(v)}{', prec %.2f' % (sum(pv) / len(pv)) if pv else ''})" if v else f"{t} -")
            allv = [s for t in ("niah_multikey", "vt", "cwe") for s in agg.get((L, t), [])]
            print(f"  {L // 1024:4d}K  mean {sum(allv) / max(1, len(allv)):.3f} | " + " | ".join(row))


if __name__ == "__main__":
    main()
