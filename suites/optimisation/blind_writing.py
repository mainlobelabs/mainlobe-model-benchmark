#!/usr/bin/env python3
"""blind_writing.py -- blind pairwise files for the writing arms (2026-12-06), default (effort high) vs ARM.

For each comparison and each of two passes (A, and B = every pair's order swapped) writes
optim/judge/<arm>-<pass>.md (prompt + "Response 1"/"Response 2", answers only, no reasoning, no arm names) and
optim/judge/<arm>-key.json (which response is which arm in pass A). The judge never sees the key.
usage: blind_writing.py low off rep105
"""
import json, os, random, sys

O = os.path.expandvars("$ML_WORK/optim")
os.makedirs(f"{O}/judge", exist_ok=True)
prompts = {json.loads(l)["id"]: json.loads(l)["request"]["messages"][0]["content"]
           for l in open(os.path.expandvars("$ML_WORK/h2h/requests/writing.jsonl"))}


def load(arm):
    out = {}
    if arm == "rep105":
        for l in open(f"{O}/results/side.jsonl"):
            x = json.loads(l)
            if x.get("ok") and x["suite"] == "writing":
                out.setdefault((x["pid"], x["seed"]), x)
    else:
        for l in open(f"{O}/results/writing-{arm}.jsonl"):
            x = json.loads(l)
            if x.get("ok"):
                out.setdefault((x["pid"], x["seed"]), x)
    return out


base = load("default")
for arm in sys.argv[1:]:
    other = load(arm)
    keys = sorted(set(base) & set(other))
    rng = random.Random(f"20261206-{arm}")
    key = {}
    passes = {"A": [], "B": []}
    for i, k in enumerate(keys, 1):
        a = (base[k].get("content") or "").strip() or "(no answer)"
        b = (other[k].get("content") or "").strip() or "(no answer)"
        first_default = rng.random() < 0.5
        pid = f"P{i:02d}"
        key[pid] = {"item": f"{k[0]}-s{k[1]}", "A": {"Response 1": "default" if first_default else arm,
                                                    "Response 2": arm if first_default else "default"},
                    "finish": {"default": base[k].get("finish_reason"), arm: other[k].get("finish_reason")}}
        r1, r2 = (a, b) if first_default else (b, a)
        for p, (x1, x2) in (("A", (r1, r2)), ("B", (r2, r1))):
            passes[p].append(f"\n---\n\n## {pid}\n\n### Prompt\n\n{prompts[k[0]]}\n\n### Response 1\n\n{x1}\n\n"
                             f"### Response 2\n\n{x2}\n")
    for p, parts in passes.items():
        open(f"{O}/judge/{arm}-{p}.md", "w").write(
            "# Blind writing comparison\n\nFor each item, two assistants answered the same prompt. Judge only the "
            "answers shown.\n" + "".join(parts))
    json.dump(key, open(f"{O}/judge/{arm}-key.json", "w"), indent=1)
    print(f"{arm}: {len(keys)} pairs -> judge/{arm}-A.md, -B.md ({sum(map(len, passes['A']))} chars)")
