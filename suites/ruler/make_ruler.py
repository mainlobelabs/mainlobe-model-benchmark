#!/usr/bin/env python3
"""Generate a small RULER-style long-context set (after Hsieh et al. 2024, "RULER") at 32K / 128K / 240K tokens.

    ~/.venvs/corpus/bin/python -I $ML_DATA/eval/longctx/make_ruler.py [--per 5] [--lengths 32768,131072,245760]

Tasks (each prompt is sized to the target length with the Qwen3.8 tokenizer and the Orca chat template):
  niah_multikey  16 "special magic number" needles with distinct keys hidden at uniform random depths of a haystack of
                 public-domain prose (PG-19 test books not used anywhere else, see haystack_books.json); the question
                 asks for 4 of the keys. Score: fraction of the 4 values reported.
  vt             variable tracking: a 5-hop chain VAR A = 12345, VAR B = VAR A, ... scattered in order through the
                 haystack, plus 2 distractor chains with other values. Score: recall of the chain's variable names
                 (a reply that also names distractor variables loses precision; reported separately).
  cwe            aggregation (common-word extraction): a numbered list of pseudo-words in which 10 words recur often
                 and the rest 3 times each; asks for the 10 most common. Score: recall of the 10.
Writes ruler_<len>.jsonl: {"id","task","length","prompt_tokens","policy":"idle_only","request","answer"}; the
request carries the production sampling settings with reasoning_effort low and max_tokens 4096, so generate.py can
send it to any server (score with score_ruler.py). Deterministic for a given --seed.
"""
import argparse, json, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "build"))
from common import gen_request, ntok, render, tok  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402

CONS = "bdfghklmnprstvz"
VOW = "aeiou"


def pseudo_words(n, r, syl=(2, 3)):
    out, seen = [], set()
    while len(out) < n:
        w = "".join(r.choice(CONS) + r.choice(VOW) for _ in range(r.randint(*syl)))
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def load_sentences(r):
    meta = json.loads((HERE / "haystack_books.json").read_text())
    t = pq.read_table(meta["pg19_test_parquet"], columns=["text"])
    rows = list(meta["row_indices"])
    r.shuffle(rows)
    sents = []
    for i in rows:
        txt = t.slice(i, 1).column("text")[0].as_py()
        txt = re.sub(r"\s+", " ", txt)
        sents.extend(s for s in re.split(r"(?<=[.!?])\s+", txt) if 3 <= len(s) <= 2000)
        if len(sents) > 120000:       # ~3M tokens of prose, plenty for 240K-token prompts
            break
    counts = [len(e.ids) for e in tok().encode_batch(sents, add_special_tokens=False)]
    return sents, counts


def build_hay(sents, counts, start, budget):
    out, acc, i = [], 0, start
    while acc < budget:
        out.append(sents[i % len(sents)])
        acc += counts[i % len(sents)] + 1
        i += 1
    return out


def insert_at_depths(hay, items, r, ordered=False):
    """Insert strings into the list of sentences at random depths (sorted when ordered)."""
    pos = sorted(r.uniform(0.02, 0.98) for _ in items) if ordered else [r.uniform(0.02, 0.98) for _ in items]
    res = list(hay)
    for p, s in sorted(zip(pos, items), key=lambda x: -x[0]):
        res.insert(int(p * len(res)), s)
    return " ".join(res)


def make_niah(r, sents, counts, start, L):
    keys = [f"{a}-{b}" for a, b in zip(pseudo_words(16, r), pseudo_words(16, r))]
    vals = [str(r.randint(1_000_000, 9_999_999)) for _ in keys]
    needles = [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys, vals)]
    q = r.sample(range(16), 4)
    head = ("Some special magic numbers are hidden within the following text. Make sure to memorize them. "
            "I will quiz you about the numbers afterwards.\n\n")
    tail = (f"\n\nWhat are the special magic numbers for {', '.join(keys[i] for i in q[:3])} and {keys[q[3]]} mentioned in "
            "the provided text? Answer with one line per key, in the form `key: number`.")
    def mk(budget):
        return head + insert_at_depths(build_hay(sents, counts, start, budget), needles, r) + tail
    return mk, {keys[i]: vals[i] for i in q}


def make_vt(r, sents, counts, start, L):
    names = [w.upper()[:5] for w in pseudo_words(15, r, syl=(3, 3))]
    chains, val_of = [], {}
    used_vals = set()
    for c in range(3):
        v = r.randint(10000, 99999)
        while v in used_vals:
            v = r.randint(10000, 99999)
        used_vals.add(v)
        ch = names[c * 5:(c + 1) * 5]
        st = [f"VAR {ch[0]} = {v}."] + [f"VAR {ch[k]} = VAR {ch[k - 1]}." for k in range(1, 5)]
        chains.append((v, ch, st))
    target_v, target_ch, _ = chains[0]
    stmts = []
    for v, ch, st in chains:
        stmts.extend(st)
    head = "Memorize and track the chain(s) of variable assignments hidden in the following text.\n\n"
    tail = (f"\n\nQuestion: Find all variables that are assigned the value {target_v} in the text above, directly or "
            "through other variables. Answer with the variable names, separated by commas.")

    def mk(budget):
        hay = build_hay(sents, counts, start, budget)
        # each chain in order of depth, the three chains interleaved
        res = list(hay)
        for v, ch, st in chains:
            pos = sorted(r.uniform(0.02, 0.98) for _ in st)
            for p, s in sorted(zip(pos, st), key=lambda x: -x[0]):
                res.insert(int(p * len(res)), s)
        return head + " ".join(res) + tail
    return mk, {"value": target_v, "vars": target_ch, "distractors": [n for v, ch, st in chains[1:] for n in ch]}


def make_cwe(r, sents, counts, start, L):
    vocab = pseudo_words(20000, r)
    common, rare = vocab[:10], vocab[10:]
    head = "Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.\n"
    tail = "\n\nQuestion: What are the 10 most common words in the above list? Answer with the 10 words, separated by commas."

    def mk(budget):
        n = int(budget / 5.2)                    # ~5 tokens per "123. word\n" line
        n_common_each = max(30, n // 160)          # each common word ~0.6 % of the list
        n_rare = max(0, (n - 10 * n_common_each) // 3)
        words = common * n_common_each + (rare * (1 + n_rare // len(rare)))[:n_rare] * 3
        r2 = random.Random(r.random())
        r2.shuffle(words)
        return head + "\n".join(f"{i + 1}. {w}" for i, w in enumerate(words)) + tail
    return mk, {"words": common}


TASKS = {"niah_multikey": make_niah, "vt": make_vt, "cwe": make_cwe}


def fit(mk, L):
    """Find the context budget whose rendered prompt is within 0.5 % below L tokens."""
    budget = int(L * 0.9)
    for _ in range(8):
        msgs = [{"role": "user", "content": mk(budget)}]
        n = ntok(render(msgs, add_generation_prompt=True, reasoning_effort="low"))
        if L * 0.99 <= n <= L:
            return msgs, n
        budget = int(budget * (L * 0.995) / n)
    return msgs, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=5, help="instances per task per length")
    ap.add_argument("--lengths", default="32768,131072,245760")
    ap.add_argument("--seed", type=int, default=20261022)
    a = ap.parse_args()
    r = random.Random(a.seed)
    sents, counts = load_sentences(r)
    print(f"haystack: {len(sents)} sentences, {sum(counts):,} tokens", flush=True)
    for L in map(int, a.lengths.split(",")):
        rows = []
        for task, f in TASKS.items():
            for k in range(a.per):
                start = r.randrange(len(sents))
                mk, ans = f(r, sents, counts, start, L)
                msgs, n = fit(mk, L)
                req = gen_request(msgs, max_tokens=4096)
                req["reasoning_effort"] = "low"
                rows.append({"id": f"ruler/{L // 1024}k/{task}/{k}", "task": task, "length": L, "prompt_tokens": n,
                             "policy": "idle_only", "request": req, "answer": ans})
                print(f"  {rows[-1]['id']}: {n:,} tokens", flush=True)
        with open(HERE / f"ruler_{L // 1024}k.jsonl", "w") as fo:
            for x in rows:
                fo.write(json.dumps(x, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
