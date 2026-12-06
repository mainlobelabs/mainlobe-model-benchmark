#!/usr/bin/env python3
"""build_writing.py -- the h2h writing prompts (16) under different effort / budget / penalty arms (2026-12-06).

usage: build_writing.py ARM SEEDS OUT.jsonl  [JSON-overrides]
  e.g. build_writing.py high 1,2 optim/requests/writing-high.jsonl '{"reasoning_effort": "high"}'
       build_writing.py high-pp1 1,2 optim/requests/writing-high-pp1.jsonl '{"reasoning_effort": "high", "presence_penalty": 1.0}'
max_tokens 40000 for every arm, so a length stop means thinking ran past the server's 32768 budget + the answer.
Server sampling (T 1.0, top_p 0.95, top_k 20), sent explicitly.
"""
import json, os, sys

H = os.path.expandvars("$ML_WORK")
arm, seeds, outp = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3]
over = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
src = [json.loads(l) for l in open(f"{H}/h2h/requests/writing.jsonl")]
os.makedirs(os.path.dirname(outp), exist_ok=True)
with open(outp, "w") as f:
    for seed in seeds:
        for x in src:
            r = dict(x["request"])
            r.update({"max_tokens": 40000, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": seed})
            r.update(over)
            f.write(json.dumps({"id": f"{x['id']}-{arm}-s{seed}", "pid": x["id"], "arm": arm, "seed": seed,
                                "request": r}, ensure_ascii=False) + "\n")
print(f"{len(src) * len(seeds)} requests -> {outp}")
