#!/usr/bin/env python3
"""tensor_stats.py -- shapes and bf16 absmax of selected tensors in a safetensors checkpoint,
read straight from the file headers with numpy memmaps (no torch, no remote code).

  python3 -I tensor_stats.py <checkpoint dir> [regex ...]

Default regexes: the PLE n-gram shards, the gated-residual mixing matrices of layer 0, one
expert stack, the MTP fc matrices. Prints one line per tensor and, for the n-gram shards, the
table-wide absmax and the E4M3 fixed scale that would map it to 448 with the same 1.7x headroom
the Qwen3.8-Flash-Next recipe kept (absmax * 1.7 / 448).
"""
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

DEFAULT = [
    r"ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$",
    r"layers\.0\.(attn|mlp)_hyper_connection\.input_mix_weight_(down|up)\.weight$",
    r"layers\.0\.mlp\.experts\.(gate_up|down)_proj$",
    r"layers\.0\.mlp\.shared_expert\.\w+\.weight$",
    r"^mtp\.",
    r"ple\.(key_proj|conv1d|norm_\w+)\.weight$|layer_multipliers$",
    r"^lm_head|embed_tokens",
]


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def bf16_absmax(path, off, info):
    a, b = info["data_offsets"]
    mm = np.memmap(path, dtype=np.uint16, mode="r", offset=off + a, shape=((b - a) // 2,))
    m = 0
    step = 1 << 26
    for i in range(0, mm.shape[0], step):
        chunk = mm[i:i + step] & 0x7FFF
        chunk = chunk[chunk < 0x7F80]  # drop inf/nan
        if chunk.size:
            m = max(m, int(chunk.max()))
    return float(np.array([m << 16], dtype=np.uint32).view(np.float32)[0])


def main():
    ck = Path(sys.argv[1])
    pats = [re.compile(p) for p in (sys.argv[2:] or DEFAULT)]
    idx = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
    by_file = {}
    for name, fn in idx.items():
        if any(p.search(name) for p in pats):
            by_file.setdefault(fn, []).append(name)
    ngram_max, ngram_rows = 0.0, 0
    for fn in sorted(by_file):
        path = ck / fn
        if not path.exists():
            print(f"MISSING {fn}", file=sys.stderr)
            continue
        hdr, off = header(path)
        for name in sorted(by_file[fn]):
            info = hdr[name]
            am = bf16_absmax(path, off, info) if info["dtype"] == "BF16" else float("nan")
            print(f"{name}\t{info['dtype']}\t{info['shape']}\tabsmax={am:.6g}")
            if "ngram_embedding" in name:
                ngram_max = max(ngram_max, am)
                ngram_rows += info["shape"][0]
    if ngram_rows:
        print(f"\nNGRAM table rows={ngram_rows} absmax={ngram_max:.6g} "
              f"fixed_scale(1.7x headroom)={ngram_max * 1.7 / 448:.6g} "
              f"(3.8 FN recipe used 1.99317932128906e-4, max representable {448 * 1.99317932128906e-4:.4g})")


if __name__ == "__main__":
    main()
