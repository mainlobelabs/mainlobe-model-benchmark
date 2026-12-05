#!/usr/bin/env python3
"""Tier-0 load + measurement against a Radiance (or RefEngine) server.

usage: t0load.py URL MODEL USERS TEMP KIND MAXTOK [LABEL] [--refengine-steps DIR]
  KIND: story | code | essay   (every user gets the SAME prompt text + a per-user nonce at the very start)
Prints one JSON line: wall tok/s, per-request tok/s, and (Radiance) decode steps, ms/step, tokens/step/user and
per-position acceptance from /stats + /metrics deltas; (RefEngine) tokens/step from the patched fnpack steps-*.jsonl.
"""
import json, re, sys, threading, time, urllib.request, glob, os

PROMPTS = {
    "story": "Write a long adventure story about a lighthouse keeper who finds a message in a bottle.",
    "code": "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, type hints, "
            "docstrings and a full pytest test suite.",
    "essay": "Write a long, detailed essay on the history of the printing press.",
}

def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode()

def metrics(base):
    try:
        st = json.loads(get(base + "/stats"))
        m = get(base + "/metrics")
    except Exception:
        return None
    pos = {}
    for kind in ("reached", "accepted"):
        for p, v in re.findall(r'radiance:draft_position_%s_total\{[^}]*position="(\d+)"\} ([\d.e+]+)' % kind, m):
            pos.setdefault(int(p), {})[kind] = float(v)
    return {"steps": st.get("steps_decode", 0), "ns": st.get("step_ns_decode", 0), "pos": pos}

def one(base, model, prompt, temp, maxtok, out, i):
    body = {"model": model, "max_tokens": maxtok, "temperature": temp, "top_p": 0.95, "top_k": 20,
            "ignore_eos": True, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": f"[{i}-{time.time_ns()}] {prompt}"}]}
    if temp == 0:
        body.pop("top_p"); body.pop("top_k")
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    out[i] = (d["usage"]["completion_tokens"], time.time() - t0)

def main():
    a = sys.argv[1:]
    psteps = None
    if "--refengine-steps" in a:
        k = a.index("--refengine-steps"); psteps = a[k + 1]; del a[k:k + 2]
    base, model, users, temp, kind, maxtok = a[0], a[1], int(a[2]), float(a[3]), a[4], int(a[5])
    label = a[6] if len(a) > 6 else ""
    before = metrics(base) if not psteps else None
    t_start = time.time()
    out = {}
    th = [threading.Thread(target=one, args=(base, model, PROMPTS[kind], temp, maxtok, out, i)) for i in range(users)]
    for t in th: t.start()
    for t in th: t.join()
    wall = time.time() - t_start
    toks = sum(v[0] for v in out.values())
    res = {"label": label, "users": users, "temp": temp, "kind": kind, "tokens": toks, "wall_s": round(wall, 2),
           "total_tps": round(toks / wall, 1), "per_req_tps": round(sum(v[0] / v[1] for v in out.values()) / users, 1)}
    if psteps:
        rows = []
        for f in glob.glob(os.path.join(psteps, "steps-*.jsonl"))[:1]:
            for l in open(f):
                r = json.loads(l)
                if t_start <= r["t"] <= t_start + wall and r["n_reqs"] == users and r.get("out_tokens"):
                    rows.append(r)
        if rows:
            res["steps"] = len(rows)
            res["ms_step"] = round(sum(r["gpu_ms"] for r in rows) / len(rows), 2)
            res["tok_step_user"] = round(sum(r["out_tokens"] for r in rows) / len(rows) / users, 3)
    else:
        after = metrics(base)
        if before and after:
            ds = after["steps"] - before["steps"]; dns = after["ns"] - before["ns"]
            res["steps"] = ds
            res["ms_step"] = round(dns / ds / 1e6, 2) if ds else None
            res["tok_step_user"] = round(toks / ds / users, 3) if ds else None
            acc = {}
            for p in after["pos"]:
                r = after["pos"][p].get("reached", 0) - before["pos"].get(p, {}).get("reached", 0)
                c = after["pos"][p].get("accepted", 0) - before["pos"].get(p, {}).get("accepted", 0)
                if r > 0: acc[p] = round(c / r, 3)
            res["pos_accept"] = acc
    print(json.dumps(res), flush=True)

if __name__ == "__main__":
    main()
