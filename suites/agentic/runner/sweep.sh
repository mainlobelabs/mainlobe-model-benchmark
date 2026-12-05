#!/usr/bin/env bash
# sweep.sh: Radiance variants on the Orca .rad, production flags + one change each, on :8090
S=$ML_RESULTS/deploy/radiance-ab.sh
OUT=$ML_RESULTS/bench/sweep; mkdir -p "$OUT"
sed "s#127.0.0.1:8088#127.0.0.1:8090#" $ML_SRC/Strata/orca-tests/concurrency_bench.py > /tmp/q50chk/conc-8090.py
run() {  # run <label> [flags...]
  local label=$1; shift
  $S stop >/dev/null; $S start qwen3.8-next-flash-uncensored-fp8-iq4r-moe "$@" >/dev/null
  local w; w=$($S wait) || { echo "$label: FAILED TO START: $w"; return; }
  ( cd $ML_SRC/Strata/notes/ab && python3 abbench.py http://127.0.0.1:8090 /dev/null > "$OUT/$label.ab.json" 2>&1 )
  python3 -I /tmp/q50chk/conc-8090.py --conc 1,4,8 --tokens 400 --label "$label" 2>&1 | tail -3 > "$OUT/$label.conc.txt"
  python3 -I /tmp/q50chk/prefill.py http://127.0.0.1:8090 x > "$OUT/$label.prefill.txt" 2>&1
  python3 - "$OUT" "$label" "$w" <<'PY'
import json, re, sys, statistics as st
out, label, w = sys.argv[1:4]
txt = open(f"{out}/{label}.ab.json").read(); j = json.loads(txt[txt.index("{\n"):])
story = st.mean(r["decode_tps"] for r in j["decode"]["story"][1:]); code = st.mean(r["decode_tps"] for r in j["decode"]["code"][1:])
conc = {int(m.group(1)): (float(m.group(2)), float(m.group(3))) for m in re.finditer(r"conc (\d+): total\s+([\d.]+) tok/s \| per request\s+([\d.]+)", open(f"{out}/{label}.conc.txt").read())}
pf = [int(m.group(1)) for m in re.finditer(r"-> (\d+) tok/s", open(f"{out}/{label}.prefill.txt").read())]
row = {"label": label, "load": w, "story": round(story, 1), "code": round(code, 1), "c1": conc.get(1), "c4": conc.get(4), "c8": conc.get(8), "prefill_2k_17k_29k": pf}
open(f"{out}/summary.jsonl", "a").write(json.dumps(row) + "\n"); print(json.dumps(row))
PY
}
run baseline
run spec2 --num-speculative-tokens 2
run spec4 --num-speculative-tokens 4
run p2poff --p2p off
run wire-exact --tp-wire exact
run batched4096 --max-num-batched-tokens 4096
run hostpool8g --host-pool-mib 8192
echo SWEEP-DONE
