#!/usr/bin/env python3
"""Assistant-token KL against the model's own bf16 output, with document-level bootstrap CIs, from Radiance's KL mode.

    python3 bootstrap.py --ref REF_DIR --a CURRENT.json [--b NEW.json] [--boot 5000] [--out report.json]

REF_DIR is the --kld-record directory of the bf16 reference (its kld.json lists the documents in corpus
order, with tokens and score_from). Each candidate is the --kld-out FILE of a --kld-ref run; FILE.rows holds
[positions, 4] float32 per scored position, in reference order: KL(P_bf16 || Q), NLL_q, NLL_p, top-1 agreement.

The unit of resampling is the document (positions inside a document are correlated). Per candidate it reports
mean / median / p99 / p99.9 KL and top-1, overall and per category, with 95 % percentile-bootstrap CIs of the
mean (a ratio estimator: sum of KL over sum of positions of the resampled documents). With --b it reports the
paired difference B - A on the same resampled documents: a difference is real only if its CI excludes 0.
Standard library only.
"""
import argparse, array, json, random, sys
from collections import defaultdict
from pathlib import Path


def load_rows(path, n_rows):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    if sys.byteorder != "little":
        a.byteswap()
    if len(a) != n_rows * 4:
        sys.exit(f"{path}: {len(a) // 4} rows, the reference has {n_rows}")
    return a


def per_doc(rows, docs):
    out = []
    for d in docs:
        r0, n = d["row0"], d["rows"]
        kl = [rows[(r0 + i) * 4] for i in range(n)]
        t1 = sum(rows[(r0 + i) * 4 + 3] for i in range(n))
        out.append((sum(kl), n, t1, kl))
    return out


def quant(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def summary(pd, idx, boot, rng):
    kls = [k for i in idx for k in pd[i][3]]
    S = sum(pd[i][0] for i in idx); N = sum(pd[i][1] for i in idx); T = sum(pd[i][2] for i in idx)
    bs = []
    for _ in range(boot):
        s = [idx[rng.randrange(len(idx))] for _ in idx]
        bs.append(sum(pd[i][0] for i in s) / max(1, sum(pd[i][1] for i in s)))
    bs.sort()
    return {"docs": len(idx), "positions": N, "mean_kl": S / max(1, N),
            "mean_kl_ci95": [bs[int(0.025 * boot)], bs[int(0.975 * boot) - 1]],
            "median_kl": quant(kls, 0.5), "p99_kl": quant(kls, 0.99), "p999_kl": quant(kls, 0.999),
            "top1": T / max(1, N)}


def paired(pa, pb, idx, boot, rng):
    def stat(s):
        return (sum(pb[i][0] for i in s) - sum(pa[i][0] for i in s)) / max(1, sum(pa[i][1] for i in s))
    d0 = stat(idx)
    bs = sorted(stat([idx[rng.randrange(len(idx))] for _ in idx]) for _ in range(boot))
    lo, hi = bs[int(0.025 * boot)], bs[int(0.975 * boot) - 1]
    return {"delta_mean_kl_b_minus_a": d0, "ci95": [lo, hi], "significant": lo > 0 or hi < 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path)
    ap.add_argument("--index", type=Path, default=Path(__file__).resolve().parent / "index.jsonl")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    meta = json.loads((a.ref / "kld.json").read_text())
    docs, r0 = [], 0
    for d in meta["docs"]:
        n = d["tokens"] - 1 - d["score_from"]
        docs.append({"source": d.get("source", ""), "row0": d.get("row0", r0), "rows": n, "tokens": d["tokens"]})
        r0 += n
    idxf = [json.loads(l) for l in open(a.index)] if a.index.exists() else []
    if idxf and len(idxf) == len(docs):
        off = sum(1 for x, d in zip(idxf, docs) if abs(x["tokens"] - d["tokens"]) > 2)
        if off:
            print(f"note: {off} documents' token counts differ from index.jsonl by >2 (tokenizer drift?)", file=sys.stderr)
    cats = defaultdict(list)
    for i, d in enumerate(docs):
        cats[d["source"].split("/")[0] or "all"].append(i)
    rng = random.Random(1)
    rep = {"reference": str(a.ref), "docs": len(docs), "positions": r0}
    pa = per_doc(load_rows(str(a.a) + ".rows", r0), docs)
    allidx = list(range(len(docs)))
    rep["a"] = {"file": str(a.a), "all": summary(pa, allidx, a.boot, rng),
                "by_category": {c: summary(pa, ix, a.boot, rng) for c, ix in sorted(cats.items())}}
    if a.b:
        pb = per_doc(load_rows(str(a.b) + ".rows", r0), docs)
        rep["b"] = {"file": str(a.b), "all": summary(pb, allidx, a.boot, rng),
                    "by_category": {c: summary(pb, ix, a.boot, rng) for c, ix in sorted(cats.items())}}
        rep["b_minus_a"] = {"all": paired(pa, pb, allidx, a.boot, rng),
                            "by_category": {c: paired(pa, pb, ix, a.boot, rng) for c, ix in sorted(cats.items())}}
    js = json.dumps(rep, indent=1)
    if a.out:
        a.out.write_text(js)
    for k in ("a", "b"):
        if k in rep:
            s = rep[k]["all"]
            print(f"{k}: mean KL {s['mean_kl']:.5f} [{s['mean_kl_ci95'][0]:.5f}, {s['mean_kl_ci95'][1]:.5f}]  "
                  f"median {s['median_kl']:.5f}  p99 {s['p99_kl']:.4f}  p99.9 {s['p999_kl']:.4f}  top-1 {s['top1'] * 100:.2f}%")
            for c, s in rep[k]["by_category"].items():
                print(f"   {c:13s} {s['mean_kl']:.5f} [{s['mean_kl_ci95'][0]:.5f}, {s['mean_kl_ci95'][1]:.5f}]  top-1 {s['top1'] * 100:.2f}%  ({s['docs']} docs, {s['positions']} pos)")
    if "b_minus_a" in rep:
        d = rep["b_minus_a"]["all"]
        print(f"B - A: {d['delta_mean_kl_b_minus_a']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}]"
              f"{'  (significant)' if d['significant'] else '  (within noise)'}")


if __name__ == "__main__":
    main()
