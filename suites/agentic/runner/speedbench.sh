#!/usr/bin/env bash
# speedbench.sh <label> <base-url>: the same speed + quality checks for every variant, into $ML_RESULTS/bench/
label=$1; url=$2; OUT=$ML_RESULTS/bench; mkdir -p "$OUT"
port=${url##*:}
( cd $ML_SRC/Strata/notes/ab && python3 abbench.py "$url" /dev/null > "$OUT/$label.json" 2>&1 )
sed "s#127.0.0.1:8088#127.0.0.1:$port#" $ML_SRC/Strata/orca-tests/concurrency_bench.py > /tmp/q50chk/conc-$port.py
python3 -I /tmp/q50chk/conc-$port.py --conc 1,2,4,8 --tokens 400 --label "$label" 2>&1 | tail -4 > "$OUT/$label.conc.txt"
python3 -I /tmp/q50chk/quality.py "$url" > "$OUT/$label.quality.txt" 2>&1
echo "== $label"
grep -E 'run [24]|prompt (2k|29k)' "$OUT/$label.json" | sed -E 's/([0-9]+\.[0-9])[0-9]+/\1/g'
cat "$OUT/$label.conc.txt"; grep -E 'reasoning:|tool call:|refusal' "$OUT/$label.quality.txt" | cut -c1-120
