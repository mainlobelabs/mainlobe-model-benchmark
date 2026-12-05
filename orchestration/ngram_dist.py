#!/usr/bin/env python3
"""ngram_dist.py -- magnitude distribution of the PLE n-gram table (bf16) and what a fixed-scale
E4M3 encoding does to it, from a row sample of every shard.

  python3 -I ngram_dist.py <checkpoint dir> [rows_per_shard=20000] [scale ...]

Prints per-shard absmax (whole shard, cheap bit trick), |x| percentiles over the sample, the share
of the sample under E4M3's smallest normal at each candidate scale, and rel_l2 of the E4M3 round
trip at each scale (round to nearest even, saturating at 448).
"""
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def e4m3_grid():
    vals = [0.0]
    for e in range(16):
        for m in range(8):
            if e == 15 and m == 7:
                continue  # NaN
            v = (m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
            vals.append(v)
    return np.array(sorted(set(vals)), dtype=np.float64)


GRID = e4m3_grid()


def e4m3_round(x):
    a = np.minimum(np.abs(x), 448.0)
    i = np.clip(np.searchsorted(GRID, a), 1, len(GRID) - 1)
    lo, hi = GRID[i - 1], GRID[i]
    q = np.where(a - lo <= hi - a, lo, hi)
    return np.sign(x) * q


def main():
    ck = Path(sys.argv[1])
    rows = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    scales = [float(s) for s in sys.argv[3:]]
    idx = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
    names = sorted((k for k in idx if "ngram_embedding.shard_" in k),
                   key=lambda k: int(re.search(r"shard_(\d+)", k).group(1)))
    rng = np.random.default_rng(0)
    sample, amax = [], []
    for name in names:
        path = ck / idx[name]
        hdr, off = header(path)
        info = hdr[name]
        n, d = info["shape"]
        a, _ = info["data_offsets"]
        mm = np.memmap(path, dtype=np.uint16, mode="r", offset=off + a, shape=(n, d))
        bits = mm & 0x7FFF
        amax.append(float((bits.max().astype(np.uint32) << 16).view(np.float32)))
        pick = np.sort(rng.choice(n, size=min(rows, n), replace=False))
        sample.append((mm[pick].astype(np.uint32) << 16).view(np.float32))
    amax = np.array(amax)
    x = np.concatenate(sample).astype(np.float64).ravel()
    ax = np.abs(x)
    print(f"shards {len(names)}, sample {x.size} values")
    print(f"per-shard absmax: min {amax.min():.4g} median {np.median(amax):.4g} max {amax.max():.4g}; "
          f"shards above 0.5: {int((amax > 0.5).sum())}, above 0.1: {int((amax > 0.1).sum())}")
    print("|x| percentiles: " + ", ".join(f"p{p}={np.percentile(ax, p):.3g}" for p in (50, 90, 99, 99.9, 99.99, 100)))
    print(f"rms {np.sqrt(np.mean(x * x)):.4g}; exact zeros {np.mean(x == 0) * 100:.3f}%")
    tmax = float(amax.max())
    cand = scales or [1.99317932128906e-4, tmax / 448, tmax * 1.7 / 448, np.percentile(ax, 99.99) * 1.7 / 448]
    nz = x != 0
    for s in cand:
        q = e4m3_round(x / s) * s
        rel = np.linalg.norm(q - x) / np.linalg.norm(x)
        sub = np.mean(ax[nz] < 2.0 ** -6 * s) * 100
        clip = np.mean(ax > 448 * s) * 100
        print(f"scale {s:.6g}: max repr {448 * s:.4g}, rel_l2 {rel:.5f}, below min normal {sub:.3f}%, clipped {clip:.4f}%")


if __name__ == "__main__":
    main()
