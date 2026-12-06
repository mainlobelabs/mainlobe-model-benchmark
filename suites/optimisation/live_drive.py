#!/usr/bin/env python3
"""live_drive.py -- polite request driver for the Qwen4 optimisation sweeps (2026-12-06).

Unlike $ML_DATA/pipeline/tools/gen_drive.py (test servers only), this one may target production :8088, so it
yields to real traffic:
  * at most --concurrency requests of ours in flight (default 6 of the server's 8 slots);
  * no new dispatch while /stats shows anyone waiting (queued) -- ours or not -- or while running + waiting is at
    --max-busy (default 6 of 8: two slots stay free for real traffic);
  * optim/CONCURRENCY, if present, overrides --concurrency live (re-read every loop);
  * a STOP file (default optim/STOP) halts dispatch; in-flight requests finish.

Input JSONL lines: {"id", "request", "endpoint"?: "chat"|"completions", ...meta}. Meta keys are copied to the output.
Output JSONL lines: meta + {"ok", "finish_reason", "content", "reasoning_content", "usage", "elapsed_s", "error"}.
Resumable: ids already ok in --out are skipped. Standard library only.
"""
import argparse, json, os, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path

EP = {"chat": "/v1/chat/completions", "completions": "/v1/completions"}


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stats(base):
    try:
        with urllib.request.urlopen(base + "/stats", timeout=5) as r:
            return json.loads(r.read())
    except Exception:
        return None


def run_one(base, x, timeout):
    ep = x.get("endpoint", "chat")
    t0 = time.time()
    out = {k: v for k, v in x.items() if k not in ("request",)}
    try:
        r = post(base + EP[ep], x["request"], timeout)
        ch = r["choices"][0]
        if ep == "chat":
            msg = ch.get("message", {})
            out.update(content=msg.get("content"), reasoning_content=msg.get("reasoning_content"),
                       tool_calls=msg.get("tool_calls"))
        else:
            out.update(content=ch.get("text"), reasoning_content=None)
        out.update(ok=True, finish_reason=ch.get("finish_reason"), usage=r.get("usage"))
    except urllib.error.HTTPError as e:
        out.update(ok=False, error=f"HTTP {e.code}: {e.read()[:500].decode(errors='replace')}")
    except Exception as e:  # timeouts, resets
        out.update(ok=False, error=repr(e)[:500])
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8088")
    ap.add_argument("--in", dest="inp", action="append", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=10800)
    ap.add_argument("--stop-file", type=Path, default=Path(os.path.expandvars("$ML_WORK/optim/STOP")))
    ap.add_argument("--max-busy", type=int, default=6)
    ap.add_argument("--conc-file", type=Path, default=Path(os.path.expandvars("$ML_WORK/optim/CONCURRENCY")))
    ap.add_argument("--longest-first", action="store_true", help="dispatch items with larger 'est' first")
    a = ap.parse_args()
    base = a.url.rstrip("/")

    done = set()
    if a.out.exists():
        for line in open(a.out):
            try:
                y = json.loads(line)
            except Exception:
                continue
            if y.get("ok"):
                done.add(y["id"])
    items, seen = [], set()
    for p in a.inp:
        for line in open(p):
            if line.strip():
                x = json.loads(line)
                if x["id"] in seen or x["id"] in done:
                    continue
                seen.add(x["id"])
                items.append(x)
    if a.longest_first:
        items.sort(key=lambda x: -x.get("est", 0))
    print(f"{len(items)} to run, {len(done)} already ok -> {a.out}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    nok = nfail = 0
    t_start = time.time()
    def conc():
        try:
            return max(0, int(a.conc_file.read_text().strip()))
        except Exception:
            return a.concurrency
    with ThreadPoolExecutor(max_workers=16) as ex, open(a.out, "a") as fo:
        pending, it = set(), iter(items)
        exhausted = False
        while True:
            while not exhausted and len(pending) < conc():
                if a.stop_file.exists():
                    print("STOP file present: no new dispatch", flush=True)
                    exhausted = True
                    break
                s = stats(base)
                if s is not None and (s.get("waiting", 0) > 0 or
                                      s.get("running", 0) + s.get("waiting", 0) >= a.max_busy):
                    break  # someone is queued, or the server is near full: let real traffic in first
                x = next(it, None)
                if x is None:
                    exhausted = True
                    break
                pending.add(ex.submit(run_one, base, x, a.timeout))
            if not pending:
                if exhausted:
                    break
                time.sleep(10)  # held back by real traffic with nothing of ours in flight: wait, don't quit
                continue
            fin, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for f in fin:
                y = f.result()
                with lock:
                    fo.write(json.dumps(y, ensure_ascii=False) + "\n")
                    fo.flush()
                if y["ok"]:
                    nok += 1
                else:
                    nfail += 1
                u = y.get("usage") or {}
                print(f"[{int(time.time() - t_start):6d}s] {y['id']} ok={y['ok']} fin={y.get('finish_reason')} "
                      f"ctok={u.get('completion_tokens')} {y['elapsed_s']}s {(y.get('error') or '')[:120]}", flush=True)
    print(f"DONE ok={nok} fail={nfail} in {int(time.time() - t_start)} s", flush=True)


if __name__ == "__main__":
    main()
