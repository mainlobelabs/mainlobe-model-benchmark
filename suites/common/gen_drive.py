#!/usr/bin/env python3
"""Generation driver for test-server runs (never production).

    # gates: same input and output format as gen/generate.py, but up to --concurrency requests at once
    python3 -I gen_drive.py --url http://127.0.0.1:8092 --in $ML_DATA/eval/refusal/gen_requests.jsonl \
        --out OUT/refusal/replies.r0.jsonl --concurrency 8
    # the MTP recording: calibration prompts as generation requests until the MTP layer's Grams appear
    python3 -I gen_drive.py --url http://127.0.0.1:8092 --in $ML_DATA/calib/requests.jsonl --from-calib \
        --gen-tokens 768 --max-prompt-tokens 16000 --shuffle 7 --concurrency 64 --out OUT/mtp-gen.jsonl \
        --stop-glob '$ML_DATA/grams/mtp-r0np/gram.r*.blk.48.ffn_gate_up_exps.bin' --stop-count 2

Why not gen/generate.py: it is the production generator (hard cap of 2 in flight, it yields to production's /stats,
and its STOP file is shared with the overnight generation job). This one refuses the production port:
BENCH_PROTECTED_PORT, default 8088 (ours); set it to yours, or to an empty string to switch the guard off.

Output lines match generate.py's ({"id","ok","finish_reason","content","reasoning_content","tool_calls","usage",
"elapsed_s"}), so eval/refusal/classify.py and eval/longctx/score_ruler.py read them unchanged. Resumable: ids
already ok in --out are skipped. --from-calib turns a prefill-only calibration request into a generation request:
a trailing assistant turn (continue_final_message) is dropped and the model answers after the generation prompt,
with production sampling (T 1.0, top_p 0.95, top_k 20, reasoning medium). Standard library only.
"""
import argparse, glob, json, os, random, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def from_calib(x, gen_tokens):
    r = dict(x["request"])
    msgs = list(r["messages"])
    if r.get("continue_final_message") and msgs and msgs[-1].get("role") == "assistant":
        msgs = msgs[:-1]
    while msgs and msgs[-1].get("role") == "assistant":
        msgs = msgs[:-1]
    if not msgs:
        return None
    r["messages"] = msgs
    r.pop("continue_final_message", None)
    r["add_generation_prompt"] = True
    r.update({"max_tokens": gen_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
              "reasoning_effort": "medium", "stream": False})
    return {"id": x["id"], "request": r, "prompt_tokens": x.get("tokens", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--in", dest="inp", action="append", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=0, help="cap every request's max_tokens (0: as given)")
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--from-calib", action="store_true")
    ap.add_argument("--gen-tokens", type=int, default=768)
    ap.add_argument("--max-prompt-tokens", type=int, default=0)
    ap.add_argument("--shuffle", type=int, default=None, help="shuffle with this seed (default: input order)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-glob", default=None, help="stop dispatching once this glob matches --stop-count files")
    ap.add_argument("--stop-count", type=int, default=1)
    a = ap.parse_args()
    port = os.environ.get("BENCH_PROTECTED_PORT", "8088")
    if port and a.url.rstrip("/").endswith(":" + port):
        sys.exit(f"refusing: :{port} is the protected production port (BENCH_PROTECTED_PORT)")
    items, seen = [], set()
    for p in a.inp:
        for line in open(p):
            if not line.strip():
                continue
            x = json.loads(line)
            if x["id"] in seen:
                continue
            seen.add(x["id"])
            if a.from_calib:
                if a.max_prompt_tokens and x.get("tokens", 0) > a.max_prompt_tokens:
                    continue
                x = from_calib(x, a.gen_tokens)
                if x is None:
                    continue
            items.append(x)
    done = set()
    if a.out.exists():
        for line in open(a.out):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("ok"):
                done.add(r["id"])
    todo = [x for x in items if x["id"] not in done]
    if a.shuffle is not None:
        random.Random(a.shuffle).shuffle(todo)
    if a.limit:
        todo = todo[: a.limit]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out = open(a.out, "a")
    lock = threading.Lock()
    st = {"ok": 0, "fail": 0, "tok": 0, "t0": time.time()}
    stop_glob = os.path.expanduser(a.stop_glob) if a.stop_glob else None
    print(f"{len(items)} items, {len(done)} done, {len(todo)} to send at {a.concurrency} in flight", flush=True)

    def stopped():
        return bool(stop_glob) and len(glob.glob(stop_glob)) >= a.stop_count

    def one(x):
        body = dict(x["request"])
        if a.max_tokens:
            body["max_tokens"] = min(body.get("max_tokens", a.max_tokens), a.max_tokens)
        t = time.time()
        for attempt in range(3):
            try:
                r = post(a.url.rstrip("/") + "/v1/chat/completions", body, a.timeout)
                ch = r["choices"][0]
                m = ch.get("message") or {}
                return {"id": x["id"], "ok": True, "finish_reason": ch.get("finish_reason"),
                        "content": m.get("content") or "", "reasoning_content": m.get("reasoning_content") or "",
                        "tool_calls": m.get("tool_calls"), "usage": r.get("usage"),
                        "elapsed_s": round(time.time() - t, 1), "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
                if 400 <= e.code < 500 and e.code != 429:
                    return {"id": x["id"], "ok": False, "status": e.code, "error": err}
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
            time.sleep(10 * (attempt + 1))
        return {"id": x["id"], "ok": False, "error": err}

    with ThreadPoolExecutor(a.concurrency) as ex:
        it = iter(todo)
        running = set()
        while True:
            while len(running) < a.concurrency and not stopped():
                x = next(it, None)
                if x is None:
                    break
                running.add(ex.submit(one, x))
            if not running:
                break
            fin, running = wait(running, timeout=30, return_when=FIRST_COMPLETED)
            for f in fin:
                r = f.result()
                with lock:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
                    st["ok" if r["ok"] else "fail"] += 1
                    st["tok"] += ((r.get("usage") or {}).get("completion_tokens") or 0)
                    n = st["ok"] + st["fail"]
                    if not r["ok"]:
                        print(f"FAILED {r['id']}: {r.get('error', '')[:200]}", flush=True)
                    if n % 25 == 0:
                        el = time.time() - st["t0"]
                        print(f"{n}/{len(todo)} done ({st['fail']} failed), {st['tok']:,} completion tokens, "
                              f"{st['tok'] / el:.0f} tok/s", flush=True)
            if stopped() and not running:
                print("stop condition met (" + str(stop_glob) + ")", flush=True)
                break
    print(f"finished: {st['ok']} ok, {st['fail']} failed, {st['tok']:,} completion tokens in "
          f"{(time.time() - st['t0']) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
