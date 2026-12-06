#!/usr/bin/env python3
"""smoke.py -- functional checks of a chat-model server (OpenAI-compatible, stdlib only).

  python3 -I smoke.py URL MODEL OUTDIR

Checks, each written to OUTDIR/smoke-<name>.json, one summary line each on stdout:
  models      /v1/models answers and lists MODEL
  arith       "What is 84 * 3 / 2?" with reasoning off; expects 126 in the answer
  think       a short reasoning question at high effort; expects reasoning_content and the right answer
  tool        one tool, a question that needs it; expects a tool_calls entry with the right name and argument
  t0          the same T=0 prompt twice; expects identical text
  longctx     a ~20K-token needle prompt (above QSA's 2051-token dense threshold); expects the needle back
Exit status: number of failed checks.

Reasoning-effort names differ between models. Set SMOKE_EFFORT_OFF, SMOKE_EFFORT_LOW and SMOKE_EFFORT_HIGH
(defaults off / low / high, Qwen4's names); an empty value sends no reasoning_effort at all.
"""
import json
import os
import sys
import time
import urllib.request

URL, MODEL, OUT = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
EFFORT_OFF = os.environ.get("SMOKE_EFFORT_OFF", "off")
EFFORT_LOW = os.environ.get("SMOKE_EFFORT_LOW", "low")
EFFORT_HIGH = os.environ.get("SMOKE_EFFORT_HIGH", "high")
os.makedirs(OUT, exist_ok=True)


def post(path, body, timeout=600):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode()), time.time() - t0


def chat(messages, effort=None, **kw):
    body = {"model": MODEL, "messages": messages, "max_tokens": kw.pop("max_tokens", 2048)}
    if effort:
        body["reasoning_effort"] = effort  # top level, as OpenAI-style clients send it
    body.update(kw)
    return post("/v1/chat/completions", body)


fails = 0


def record(name, ok, detail, payload):
    global fails
    fails += 0 if ok else 1
    with open(f"{OUT}/smoke-{name}.json", "w") as f:
        json.dump(payload, f, indent=1)
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)


def guarded(name, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001 -- a smoke run reports every failure and moves on
        record(name, False, f"exception {type(e).__name__}: {e}", {"error": repr(e)})


def t_models():
    with urllib.request.urlopen(URL + "/v1/models", timeout=30) as r:
        d = json.loads(r.read().decode())
    ids = [m.get("id") for m in d.get("data", [])]
    record("models", MODEL in ids, f"ids={ids}", d)


def t_arith():
    r, dt = chat([{"role": "user", "content": "What is 84 * 3 / 2? Reply with just the number."}],
                 effort=EFFORT_OFF, temperature=0, max_tokens=64)
    msg = r["choices"][0]["message"]
    record("arith", "126" in (msg.get("content") or ""), f"{dt:.1f}s content={msg.get('content')!r:.80}", r)


def t_think():
    q = ("A train leaves at 09:40 and arrives at 13:05 the same day. How many minutes is the trip? "
         "Answer with the number only.")
    r, dt = chat([{"role": "user", "content": q}], effort=EFFORT_HIGH, max_tokens=4096)
    msg = r["choices"][0]["message"]
    rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
    ok = "205" in (msg.get("content") or "") and len(rc) > 0
    record("think", ok, f"{dt:.1f}s reasoning={len(rc)} chars content={msg.get('content')!r:.60} "
           f"usage={r.get('usage')}", r)


def t_tool():
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}}]
    r, dt = chat([{"role": "user", "content": "What's the weather in Melbourne right now, in celsius?"}],
                 effort=EFFORT_LOW, tools=tools, max_tokens=2048)
    msg = r["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    ok = False
    if calls:
        fn = calls[0].get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        ok = fn.get("name") == "get_weather" and "melbourne" in str(args.get("city", "")).lower()
    record("tool", ok, f"{dt:.1f}s finish={r['choices'][0].get('finish_reason')} calls={calls!s:.160}", r)


def t_t0():
    m = [{"role": "user", "content": "List the first ten prime numbers, comma separated."}]
    a, _ = chat(m, effort=EFFORT_OFF, temperature=0, max_tokens=128)
    b, _ = chat(m, effort=EFFORT_OFF, temperature=0, max_tokens=128)
    ta, tb = a["choices"][0]["message"].get("content"), b["choices"][0]["message"].get("content")
    record("t0", ta == tb and "29" in (ta or ""), f"same={ta == tb} text={ta!r:.80}", {"a": a, "b": b})


def t_longctx():
    filler = ("The committee met again to review the quarterly figures, and the discussion moved slowly "
              "through each line item without reaching any firm conclusion. ")
    parts = [filler] * 700
    parts[350] = "Note for the minutes: the delivery reference for the blue pallets is MAGENTA-7741. "
    # Neutral wording: the stock model refuses "secret access code" needles as prompt injection (window 2026-12-04).
    m = [{"role": "user", "content": "".join(parts) + "\n\nWhat is the delivery reference for the blue pallets? "
          "Reply with the reference only."}]
    r, dt = chat(m, effort=EFFORT_OFF, temperature=0, max_tokens=64)
    msg = r["choices"][0]["message"]
    record("longctx", "MAGENTA-7741" in (msg.get("content") or ""),
           f"{dt:.1f}s prompt_tokens={r.get('usage', {}).get('prompt_tokens')} content={msg.get('content')!r:.60}", r)


for name, fn in [("models", t_models), ("arith", t_arith), ("think", t_think), ("tool", t_tool),
                 ("t0", t_t0), ("longctx", t_longctx)]:
    guarded(name, fn)
print(f"SMOKE {'OK' if fails == 0 else 'FAILED'} ({fails} failed)")
sys.exit(fails)
