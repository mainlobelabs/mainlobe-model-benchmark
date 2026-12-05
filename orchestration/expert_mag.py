#!/usr/bin/env python3
"""expert_mag.py -- rms and absmax of routed-expert stacks, and the per-64 w4nl scale range they imply
(Hadamard-rotated rows, scale = group absmax / 22, the w4nl top level), against E4M3 under libr4d's fixed
2^-13 second level (normal range 2^-19 .. 448*2^-13 = 2^-4.19).

  python3 -I expert_mag.py <checkpoint dir> <layer> [<layer> ...]
"""
import json, struct, sys
from pathlib import Path
import numpy as np

def header(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; return json.loads(f.read(n)), 8 + n

def fwht128(x):  # rows of length k*128, orthonormal Hadamard per 128 block
    y = x.reshape(-1, 128).astype(np.float64).copy(); h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a, b = y[:, :, 0, :].copy(), y[:, :, 1, :].copy()
        y[:, :, 0, :], y[:, :, 1, :] = a + b, a - b
        y = y.reshape(-1, 128); h *= 2
    return (y / np.sqrt(128)).reshape(x.shape)

ck = Path(sys.argv[1]); idx = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
for L in sys.argv[2:]:
    for proj in ("gate_up_proj", "down_proj"):
        name = f"model.language_model.layers.{L}.mlp.experts.{proj}"
        p = ck / idx[name]
        if not p.exists(): print(f"{name}: shard not downloaded"); continue
        hdr, off = header(p); info = hdr[name]; E, R, K = info["shape"]; a, _ = info["data_offsets"]
        mm = np.memmap(p, dtype=np.uint16, mode="r", offset=off + a, shape=(E, R, K))
        ex = list(range(0, E, max(1, E // 16)))[:16]
        w = np.concatenate([(mm[e].astype(np.uint32) << 16).view(np.float32) for e in ex]).astype(np.float64)
        rot = fwht128(w)
        g = np.abs(rot.reshape(-1, 64)).max(axis=1) / 22.0
        g = g[g > 0]
        lo, hi = np.log2(np.percentile(g, 0.01)), np.log2(g.max())
        print(f"L{L} {proj:12s} {info['shape']} rms {np.sqrt(np.mean(w*w)):.4g} absmax {np.abs(w).max():.4g} "
              f"| per-64 scale 2^{lo:.2f} (p0.01) .. 2^{hi:.2f} (max); E4M3x2^-13 normal 2^-19 .. 2^-4.19")
