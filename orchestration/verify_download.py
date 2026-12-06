#!/usr/bin/env python3
"""verify_download.py -- check a downloaded checkpoint against the Hugging Face tree API at a pinned revision.

  python3 -I verify_download.py --repo ORG/NAME --rev COMMIT --dir DIR [--jobs 8]
  e.g. --repo Qwen/Qwen4-35B-A3B --rev 849378c8db0d4537b7c6731738147378729d8920

LFS files: sha256 == the tree's lfs.oid. Small files: git blob sha1 ("blob <size>\\0" + bytes) == oid.
Unauthenticated (public repo). Exit 0 only when every file in the tree is present and matches.
Adapted from $ML_DATA/pipeline/verify_download.py (Orca).
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path



def tree(repo, rev):
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
    data = json.loads(urllib.request.urlopen(url, timeout=60).read())
    return [x for x in data if x.get("type") == "file"]


def digest(job):
    path, lfs = job
    h = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        h.update(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return str(path), h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--skip", action="append", default=[], help="tree paths kept out of the dir (edit.safetensors)")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--rev", required=True, help="commit sha to pin")
    a = ap.parse_args()
    root = Path(a.dir)
    files = tree(a.repo, a.rev)
    (Path(a.dir).parent / f"logs/hf-tree-{a.repo.replace('/', '_')}-{a.rev[:8]}.json").write_text(json.dumps(files, indent=0))
    files = [f for f in files if f["path"] not in set(a.skip)]
    jobs, expect, bad = [], {}, 0
    for f in files:
        p = root / f["path"]
        size = f["lfs"]["size"] if f.get("lfs") else f["size"]
        if not p.exists():
            print(f"MISSING {f['path']}"); bad += 1; continue
        if p.stat().st_size != size:
            print(f"SIZE {f['path']}: {p.stat().st_size} != {size}"); bad += 1; continue
        lfs = bool(f.get("lfs"))
        expect[str(p)] = (f["lfs"]["oid"] if lfs else f["oid"], f["path"])
        jobs.append((p, lfs))
    with ProcessPoolExecutor(a.jobs) as ex:
        for path, hx in ex.map(digest, jobs):
            want, rel = expect[path]
            if hx != want:
                print(f"HASH {rel}: {hx} != {want}"); bad += 1
    print(f"{len(files)} files in tree, {len(jobs)} hashed, {bad} problem(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
