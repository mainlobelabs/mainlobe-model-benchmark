#!/usr/bin/env python3
"""build_math.py -- math requests for the thinking-budget / effort sweep (2026-12-06).

Sets (123 problems): AIME 2025 I+II ($ML_EVAL/data/aime2025), and MathArena's AIME 2026, HMMT Feb 2025,
HMMT Feb 2026 (optim/data-dl, HF datasets-server rows). Production sampling (T 1.0, top_p 0.95, top_k 20), explicit seed,
NO thinking budget (thinking_token_budget -1 overrides the server's 32768), max_tokens 163840, so every trace ends
naturally (or at 160K). Budgets below that are then simulated on the same traces by truncate_cont.py.

usage: build_math.py EFFORT SEEDS OUT.jsonl      e.g. build_math.py xhigh 1,2 optim/requests/math-xhigh.jsonl
"""
import json, os, sys

MODEL = "qwen3.8-flash-next-uncensored-orca-radiance"
H = os.path.expandvars("$ML_WORK/optim")
SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def problems():
    out = []
    for part in ("I", "II"):
        for k, line in enumerate(open(os.path.expandvars(f"$ML_EVAL/data/aime2025/aime2025-{part}.jsonl"))):
            p = json.loads(line)
            out.append(("aime25", f"aime25-{part}-{k + 1:02d}", p["question"], str(p["answer"])))
    for tag, fn in (("aime26", "MathArena_aime_2026"), ("hmmt25", "MathArena_hmmt_feb_2025"),
                    ("hmmt26", "MathArena_hmmt_feb_2026")):
        for r in json.load(open(f"{H}/data-dl/{fn}.json"))["rows"]:
            x = r["row"]
            out.append((tag, f"{tag}-{int(x['problem_idx']):02d}", x["problem"], str(x["answer"])))
    return out


def main():
    effort, seeds, outp = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3]
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    n = 0
    with open(outp, "w") as f:
        for seed in seeds:
            for setname, pid, q, gold in problems():
                req = {"model": MODEL, "messages": [{"role": "user", "content": q + SUFFIX}],
                       "max_tokens": 163840, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": seed,
                       "reasoning_effort": effort, "thinking_token_budget": -1, "stream": False}
                f.write(json.dumps({"id": f"{pid}-{effort}-s{seed}", "pid": pid, "set": setname, "gold": gold,
                                    "effort": effort, "seed": seed, "request": req}, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} requests -> {outp}")


if __name__ == "__main__":
    main()
