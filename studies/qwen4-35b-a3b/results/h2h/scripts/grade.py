"""grade.py A_LABEL B_LABEL -- head-to-head grading of h2h/results/{A,B}/{aime,mmlu}.replies.jsonl.
AIME: the last \\boxed{} of the answer text (content, not reasoning), integer compare. MMLU-Pro: the last "Answer: X"
(fallbacks: "answer is (X)" / "answer is X", then a lone final letter). Prints accuracy, finish reasons, completion
tokens, per-category MMLU, and the paired comparison (both right / only A / only B / both wrong) with an exact
two-sided sign test on the discordant pairs. Writes h2h/results/grade-A-vs-B.json."""
import json, math, os, re, sys, collections

H = os.path.expanduser("$ML_WORK/h2h")
A, B = sys.argv[1], sys.argv[2]
req = {name: {json.loads(l)["id"]: json.loads(l) for l in open(f"{H}/requests/{name}.jsonl")} for name in ("aime", "mmlu")}

def replies(label, name):
    p = f"{H}/results/{label}/{name}.replies.jsonl"
    out = {}
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            if r.get("ok"): out[r["id"]] = r
    return out

def boxed(s):
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", s or "")
    return m[-1].strip() if m else None

def as_int(a):
    if a is None: return None
    a = re.sub(r"[^0-9\-]", "", a.replace("\\!", ""))
    try: return int(a)
    except ValueError: return None

def letter(s):
    s = s or ""
    for pat in (r"Answer:\s*\**\(?([A-J])\)?", r"answer is\s*\**\(?([A-J])\)?\b", r"\b([A-J])\s*$"):
        m = re.findall(pat, s)
        if m: return m[-1]
    return None

def sign_p(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

res = {}
for name in ("aime", "mmlu"):
    ra, rb = replies(A, name), replies(B, name)
    rows = []
    for i, q in req[name].items():
        if name == "aime":
            g = as_int(q["gold"]); fa = as_int(boxed(ra.get(i, {}).get("content"))); fb = as_int(boxed(rb.get(i, {}).get("content")))
        else:
            g = q["gold"]; fa = letter(ra.get(i, {}).get("content")); fb = letter(rb.get(i, {}).get("content"))
        rows.append({"id": i, "cat": q.get("category", ""), "a": i in ra and fa == g, "b": i in rb and fb == g,
                     "a_have": i in ra, "b_have": i in rb,
                     "a_fin": ra.get(i, {}).get("finish_reason"), "b_fin": rb.get(i, {}).get("finish_reason"),
                     "a_tok": ((ra.get(i, {}).get("usage") or {}).get("completion_tokens") or 0),
                     "b_tok": ((rb.get(i, {}).get("usage") or {}).get("completion_tokens") or 0)})
    n = len(rows)
    both = sum(r["a"] and r["b"] for r in rows); oa = sum(r["a"] and not r["b"] for r in rows)
    ob = sum(r["b"] and not r["a"] for r in rows); none_ = n - both - oa - ob
    sa, sb = both + oa, both + ob
    print(f"== {name} (n={n}; replies {A} {sum(r['a_have'] for r in rows)}, {B} {sum(r['b_have'] for r in rows)})")
    print(f"   {A:22s} {sa}/{n} ({100 * sa / n:.1f} %)  finish {dict(collections.Counter(r['a_fin'] for r in rows))}  "
          f"mean tokens {sum(r['a_tok'] for r in rows) / n:.0f}")
    print(f"   {B:22s} {sb}/{n} ({100 * sb / n:.1f} %)  finish {dict(collections.Counter(r['b_fin'] for r in rows))}  "
          f"mean tokens {sum(r['b_tok'] for r in rows) / n:.0f}")
    print(f"   paired: both {both}, only {A} {oa}, only {B} {ob}, neither {none_}; sign test p = {sign_p(oa, ob):.3f}")
    if name == "mmlu":
        cats = sorted({r["cat"] for r in rows})
        print("   per category (" + A + " / " + B + " of 20): " + ", ".join(
            f"{c} {sum(r['a'] for r in rows if r['cat'] == c)}/{sum(r['b'] for r in rows if r['cat'] == c)}" for c in cats))
    res[name] = {"n": n, A: sa, B: sb, "both": both, "only_" + A: oa, "only_" + B: ob, "neither": none_,
                 "sign_p": sign_p(oa, ob), "rows": rows}
json.dump(res, open(f"{H}/results/grade-{A}-vs-{B}.json", "w"), indent=1)
