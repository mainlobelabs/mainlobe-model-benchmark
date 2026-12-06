#!/usr/bin/env python3
"""speed_compare.py -- 2026-12-05: compare speedx arms (notes/session/<arm>/speed-<kind>-u<users>-r<rep>.json) to a
baseline arm, cell by cell, with the repeat spread and the load each repeat ran under (session.log lines
"speedx ARM rN: load a b c").

  python3 -I scripts/speed_compare.py [--base a1-sampled] [--md] [ARM ...]     (default: every arm with r-files)

Per arm: total tok/s per kind x users (mean of repeats) and the % against the base; 1-user ms/step and tokens/step;
per-position acceptance at 1 user; the repeat spread (max-min over mean, worst cell) and the load range.
"""
import argparse, glob, json, os, re, statistics as st, sys
from pathlib import Path

SESS = Path(__file__).resolve().parent.parent / "notes/session"
CELLS = [(k, u) for k in ("story", "code") for u in (1, 4, 8)]


def load_arm(arm):
    cells = {}
    for f in sorted(glob.glob(str(SESS / arm / "speed-*-r*.json"))):
        try:
            x = json.load(open(f))
        except Exception:
            continue
        if not x.get("total_tps"):
            continue
        cells.setdefault((x["kind"], x["users"]), []).append(x)
    return cells


def loads():
    out = {}
    try:
        for line in open(SESS / "session.log"):
            m = re.search(r"speedx (\S+) r\d+: load ([\d.]+) ([\d.]+) ([\d.]+)", line)
            if m:
                out.setdefault(m.group(1), []).append(float(m.group(2)))
    except FileNotFoundError:
        pass
    return out


def mean(xs, key):
    v = [x.get(key) for x in xs if x.get(key) is not None]
    return st.mean(v) if v else None


def acc(xs):
    pa = [x.get("pos_accept") or {} for x in xs]
    return [st.mean(float(p.get(str(i), 0)) for p in pa) for i in range(3)] if pa else [0, 0, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="a1-sampled")
    ap.add_argument("--md", action="store_true", help="markdown table")
    ap.add_argument("arms", nargs="*")
    a = ap.parse_args()
    arms = a.arms or sorted({Path(f).parent.name for f in glob.glob(str(SESS / "*/speed-*-r*.json"))})
    data = {arm: load_arm(arm) for arm in arms}
    if a.base not in data:
        data[a.base] = load_arm(a.base)
    base = data[a.base]
    ld = loads()
    hdr = ["arm"] + [f"{k[0]}{u}" for k, u in CELLS] + ["ms/st s1", "t/st s1", "t/st c1", "acc s1", "acc c1", "spread", "load"]
    rows = []
    for arm in arms:
        c = data[arm]
        if not c:
            rows.append([arm] + ["-"] * (len(hdr) - 1)); continue
        r = [arm]
        for cell in CELLS:
            xs = c.get(cell, [])
            t = mean(xs, "total_tps")
            b = mean(base.get(cell, []), "total_tps") if arm != a.base else None
            r.append("-" if t is None else (f"{t:.0f}" if not b else f"{t:.0f} ({(t / b - 1) * 100:+.1f}%)"))
        s1, c1 = c.get(("story", 1), []), c.get(("code", 1), [])
        r.append(f"{mean(s1, 'ms_step'):.2f}" if mean(s1, "ms_step") else "-")
        r.append(f"{mean(s1, 'tok_step_user'):.3f}" if mean(s1, "tok_step_user") else "-")
        r.append(f"{mean(c1, 'tok_step_user'):.3f}" if mean(c1, "tok_step_user") else "-")
        r.append("/".join(f"{v:.2f}" for v in acc(s1)))
        r.append("/".join(f"{v:.2f}" for v in acc(c1)))
        spreads = [(max(v) - min(v)) / st.mean(v) for xs in c.values() if len(xs) > 1
                   for v in [[x["total_tps"] for x in xs]]]
        r.append(f"{max(spreads) * 100:.0f}%" if spreads else "-")
        l = ld.get(arm, [])
        r.append(f"{min(l):.0f}-{max(l):.0f}" if l else "-")
        rows.append(r)
    if a.md:
        print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
        for r in rows: print("| " + " | ".join(r) + " |")
    else:
        w = [max(len(str(x)) for x in col) for col in zip(hdr, *rows)]
        for r in [hdr] + rows: print("  ".join(str(x).ljust(n) for x, n in zip(r, w)))


if __name__ == "__main__":
    sys.exit(main())
