#!/usr/bin/env python3
"""truncate_cont.py -- simulate thinking budgets on finished, unbudgeted traces (2026-12-06).

For every ok math reply whose reasoning is longer than budget B, build the raw prompt the server rendered, append the
first B reasoning tokens and the close string (default "</think>", what --thinking-token-budget inserts), and let the
model write the answer (/v1/completions, max_tokens 4096, same sampling and seed). Replies whose reasoning ends before
B need no request: the budget would not have fired.

usage: truncate_cont.py RESULTS.jsonl OUT_REQUESTS.jsonl --requests REQS.jsonl [--budgets 4096,8192,...] [--close "</think>"]
Then run OUT_REQUESTS.jsonl through live_drive.py.
"""
import argparse, json, urllib.request

BASE = "http://127.0.0.1:8088"


def post(p, b):
    req = urllib.request.Request(BASE + p, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("out")
    ap.add_argument("--budgets", default="2048,4096,8192,16384,32768,65536,131072")
    ap.add_argument("--close", default="</think>")
    ap.add_argument("--requests", required=True, help="the requests file the results came from (for the question)")
    a = ap.parse_args()
    question = {}
    for line in open(a.requests):
        x = json.loads(line)
        question[x["id"]] = x["request"]["messages"][-1]["content"]
    budgets = [int(b) for b in a.budgets.split(",")]
    n = 0
    with open(a.out, "w") as fo:
        for line in open(a.results):
            y = json.loads(line)
            if not y.get("ok") or not y.get("reasoning_content"):
                continue
            reason = y["reasoning_content"]
            toks = post("/tokenize", {"content": reason})["tokens"]
            for B in budgets:
                if len(toks) <= B:
                    continue
                head = post("/detokenize", {"tokens": toks[:B]})["content"]
                q = question[y["id"]]
                prompt = (f"<|im_start|>system\nReasoning effort is set to {y['effort']}.<|im_end|>\n<|im_start|>user\n"
                          f"{q}<|im_end|>\n<|im_start|>assistant\n<think>{head}{a.close}")
                body = {"model": "qwen3.8-flash-next-uncensored-orca-radiance", "prompt": prompt, "max_tokens": 4096,
                        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": y["seed"], "stream": False}
                fo.write(json.dumps({"id": f"{y['id']}-B{B}", "src": y["id"], "pid": y["pid"], "set": y["set"],
                                     "gold": y["gold"], "effort": y["effort"], "seed": y["seed"], "budget": B,
                                     "reason_tokens": len(toks), "endpoint": "completions", "request": body},
                                    ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} continuation requests -> {a.out}")


if __name__ == "__main__":
    main()
