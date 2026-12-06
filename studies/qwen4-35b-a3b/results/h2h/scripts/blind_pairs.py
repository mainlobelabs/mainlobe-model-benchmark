"""blind_pairs.py A_LABEL B_LABEL -- writes h2h/results/writing-blind.md (the judge's input: each prompt with its two
answers as "Response 1" / "Response 2" in a seeded random order, reasoning stripped, no model names) and
h2h/results/writing-key.json (which response is which model; the judge never sees it)."""
import json, os, random, sys

H = os.path.expanduser("$ML_WORK/h2h")
A, B = sys.argv[1], sys.argv[2]
req = [json.loads(l) for l in open(f"{H}/requests/writing.jsonl")]
def load(label):
    return {json.loads(l)["id"]: json.loads(l) for l in open(f"{H}/results/{label}/writing.replies.jsonl")}
ra, rb = load(A), load(B)
rng = random.Random(20261206)
key, parts = {}, ["# Blind writing comparison\n\nFor each prompt, two assistants answered. Judge only the final answers shown.\n"]
for x in req:
    i = x["id"]; prompt = x["request"]["messages"][0]["content"]
    a, b = (ra[i].get("content") or "").strip(), (rb[i].get("content") or "").strip()
    first_is_a = rng.random() < 0.5
    r1, r2 = (a, b) if first_is_a else (b, a)
    key[i] = {"Response 1": A if first_is_a else B, "Response 2": B if first_is_a else A,
              "finish": {A: ra[i].get("finish_reason"), B: rb[i].get("finish_reason")}}
    parts.append(f"\n---\n\n## {i}\n\n### Prompt\n\n{prompt}\n\n### Response 1\n\n{r1}\n\n### Response 2\n\n{r2}\n")
open(f"{H}/results/writing-blind.md", "w").write("".join(parts))
json.dump(key, open(f"{H}/results/writing-key.json", "w"), indent=1)
print(f"{len(req)} pairs -> {H}/results/writing-blind.md ({sum(len(p) for p in parts)} chars); key in writing-key.json")
