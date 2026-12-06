#!/usr/bin/env python3
"""longprobe.py -- long-context probe for a TEST server (GPU window), 2026-12-06.

For each RULER request (ruler_*.jsonl from $ML_DATA/eval/longctx/make_ruler.py):
  1. answer it, streamed: time to first token (prefill), the reply (scored later by score_ruler.py);
  2. decode probe: the same prompt again (a prefix-cache hit) with thinking off, ignore_eos, max_tokens 1024:
     decode tok/s at that context length, one sequence alone.
Output lines: gen_drive-compatible {"id","ok","finish_reason","content","reasoning_content","usage","elapsed_s"} plus
"prompt_tokens","ttft_s","answer_tps","decode_tps","decode_ttft_s".
usage: longprobe.py --url http://127.0.0.1:8092 --model NAME --in ruler_976k.jsonl --out OUT.jsonl [--limit N]
"""
import argparse, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def post(url, body, timeout=1800):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0


def run_batch(a, rows):
    """Rows marked "batch": true -- e.g. the loop repro set: 8 at once, non-streamed, no decode probe."""
    def one(x):
        out = {k: v for k, v in x.items() if k != "request"}
        try:
            r, dt = post(a.url, dict(x["request"], model=a.model))
            ch = r["choices"][0]; m = ch.get("message", {})
            out.update(ok=True, finish_reason=ch.get("finish_reason"), content=m.get("content"),
                       reasoning_content=m.get("reasoning_content"), usage=r.get("usage"), elapsed_s=round(dt, 2))
        except Exception as e:
            out.update(ok=False, error=repr(e)[:400])
        return out
    with ThreadPoolExecutor(8) as ex, open(a.out, "a") as fo:
        for out in ex.map(one, rows):
            fo.write(json.dumps(out, ensure_ascii=False) + "\n")
            fo.flush()
            print(json.dumps({k: out.get(k) for k in ("id", "ok", "finish_reason", "elapsed_s", "error")}), flush=True)


def stream(url, body, timeout=3600):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    content, reasoning, usage, finish = [], [], None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece and ttft is None:
                    ttft = time.time() - t0
                if d.get("content"):
                    content.append(d["content"])
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    total = time.time() - t0
    ntok = (usage or {}).get("completion_tokens") or 0
    tps = (ntok - 1) / (total - ttft) if ttft is not None and ntok > 1 and total > ttft else None
    return dict(content="".join(content), reasoning_content="".join(reasoning), usage=usage, finish_reason=finish,
                ttft_s=ttft, elapsed_s=round(total, 2), tps=tps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-decode", action="store_true")
    a = ap.parse_args()
    if a.url.rstrip("/").endswith(":8088"):
        sys.exit("refusing: :8088 is production")
    rows = [json.loads(l) for l in open(a.inp) if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if rows and all(x.get("batch") for x in rows):
        return run_batch(a, rows)
    with open(a.out, "a") as fo:
        for x in rows:
            req = dict(x["request"], model=a.model)
            out = {"id": x["id"], "task": x.get("task"), "length": x.get("length")}
            try:
                r = stream(a.url, req)
                out.update(ok=True, finish_reason=r["finish_reason"], content=r["content"],
                           reasoning_content=r["reasoning_content"], usage=r["usage"], elapsed_s=r["elapsed_s"],
                           prompt_tokens=(r["usage"] or {}).get("prompt_tokens"), ttft_s=r["ttft_s"], answer_tps=r["tps"])
                if not a.no_decode:
                    d = stream(a.url, dict(req, max_tokens=1024, ignore_eos=True, reasoning_effort="none",
                                           temperature=1.0))
                    out.update(decode_tps=d["tps"], decode_ttft_s=d["ttft_s"],
                               decode_tokens=(d["usage"] or {}).get("completion_tokens"))
            except Exception as e:
                out.update(ok=False, error=repr(e)[:400])
            fo.write(json.dumps(out, ensure_ascii=False) + "\n")
            fo.flush()
            print(json.dumps({k: out.get(k) for k in ("id", "ok", "prompt_tokens", "ttft_s", "answer_tps", "decode_tps",
                                                       "finish_reason", "error")}), flush=True)


if __name__ == "__main__":
    main()
