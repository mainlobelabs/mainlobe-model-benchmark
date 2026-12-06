#!/usr/bin/env python3
"""loop_score.py -- score the loop-repro arms (optim/window/<arm>/longprobe.jsonl), 2026-12-06.

Per arm and prompt: replies, length stops, degenerate replies (a word or a 1-4 word phrase repeated >= 8 times in a row,
in reasoning or answer), and for the CJK prompts the number of stray Latin words in the answer.
usage: loop_score.py ARM_DIR [ARM_DIR ...]
"""
import json, re, sys
from collections import defaultdict
from pathlib import Path

REP = re.compile(r"(\b\S+(?:\s+\S+){0,3}?)(?:\s+\1){7,}")


def degenerate(text):
    if not text:
        return None
    m = REP.search(text)
    return m.group(1)[:30] if m else None


def latin_words(text):
    return len(re.findall(r"(?<![A-Za-z])[A-Za-z]{3,}(?![A-Za-z])", text or ""))


def main():
    for d in map(Path, sys.argv[1:]):
        f = d / "longprobe.jsonl"
        if not f.exists():
            print(f"{d.name}: no results")
            continue
        by = defaultdict(list)
        for l in open(f):
            x = json.loads(l)
            if "pid" in x:
                by[x["pid"]].append(x)
        print(f"\n{d.name}")
        for pid, xs in sorted(by.items()):
            ok = [x for x in xs if x.get("ok")]
            deg = [(x["seed"], degenerate((x.get("reasoning_content") or "") + "\n" + (x.get("content") or ""))) for x in ok]
            ndeg = sum(1 for _, g in deg if g)
            nlen = sum(1 for x in ok if x.get("finish_reason") == "length")
            lat = [latin_words(x.get("content")) for x in ok] if pid.split("-")[2] in ("ja", "zh") else []
            print(f"  {pid:28s} n={len(ok):2d}/{len(xs):2d} degenerate={ndeg:2d} length={nlen:2d}"
                  + (f" latin-words/answer={sum(lat) / max(1, len(lat)):.1f}" if lat else "")
                  + "  " + " ".join(f"s{s}:{g!r}" for s, g in deg if g)[:200])


if __name__ == "__main__":
    main()
