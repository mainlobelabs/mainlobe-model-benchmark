#!/usr/bin/env python3
"""build_side.py -- side-effect suite for a repetition-penalty default (2026-12-06): none vs repetition_penalty 1.05.

  he:      HumanEval+ (164, $ML_EVAL/data/humanevalplus), effort low, max_tokens 8192; graded with the HumanEval+ harness's
           he_build.py / he_driver.py (T=1 none, T=2 rep105 -> grade_he.sh's paired wins/losses).
  mmlu:    MMLU-Pro 280 (h2h/requests/mmlu.jsonl prompts), effort low, max_tokens 8192.
  aime:    AIME 2025 + 2026 (60), effort high, no thinking budget, max_tokens 163840.
  writing: the 16 h2h prompts x seeds 1-2 at default effort, max_tokens 40000 (writing-default is the 'none' arm).
All at production sampling (T 1.0, top_p 0.95, top_k 20), seed 1.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_math import problems, SUFFIX, MODEL

H = os.path.expandvars("$ML_WORK")
ARMS = {"none": {}, "rep105": {"repetition_penalty": 1.05}}
SAMP = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 1}
out = open(f"{H}/optim/requests/side.jsonl", "w")
n = 0


def put(id_, meta, req):
    global n
    out.write(json.dumps(dict(meta, id=id_, request=req), ensure_ascii=False) + "\n")
    n += 1


for arm, ov in ARMS.items():
    for p in map(json.loads, open(os.path.expandvars("$ML_EVAL/data/humanevalplus/test.jsonl"))):
        msg = ("Complete the following Python function. Reply with the complete function (including imports it needs) "
               "in a single ```python code block and nothing else.\n\n```python\n" + p["prompt"] + "```")
        put(f"he-{arm}-{p['task_id']}", {"suite": "he", "arm": arm, "task_id": p["task_id"]},
            dict(model=MODEL, messages=[{"role": "user", "content": msg}], max_tokens=8192, reasoning_effort="low",
                 stream=False, **SAMP, **ov))
    for x in map(json.loads, open(f"{H}/h2h/requests/mmlu.jsonl")):
        r = dict(x["request"]); r.update(SAMP); r.update(ov); r["model"] = MODEL
        put(f"mmlu-{arm}-{x['id']}", {"suite": "mmlu", "arm": arm, "gold": x["gold"], "category": x["category"]}, r)
    for setname, pid, q, gold in problems():
        if setname not in ("aime25", "aime26"):
            continue
        put(f"aime-{arm}-{pid}", {"suite": "aime", "arm": arm, "pid": pid, "set": setname, "gold": gold},
            dict(model=MODEL, messages=[{"role": "user", "content": q + SUFFIX}], max_tokens=163840,
                 reasoning_effort="high", thinking_token_budget=-1, stream=False, **SAMP, **ov))
    if arm != "none":
        for seed in (1, 2):
            for x in map(json.loads, open(f"{H}/h2h/requests/writing.jsonl")):
                r = dict(x["request"]); r.update(SAMP); r.update(ov); r.update(max_tokens=40000, seed=seed)
                put(f"writing-{arm}-{x['id']}-s{seed}", {"suite": "writing", "arm": arm, "pid": x["id"], "seed": seed}, r)
out.close()
print(f"{n} requests -> optim/requests/side.jsonl")
