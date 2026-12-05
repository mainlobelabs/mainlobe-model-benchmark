#!/usr/bin/env bash
# convert-up25.sh -- 2026-12-05: Qwen4-35B-A3B -> RAD2 with UPSTREAM radiance v2.5.0's converter (image
# radiance-mainlobe:up25-build, built from tag v2.5.0 e96d7d3f by scripts/build-chain.sh), for the fork-vs-upstream
# speed A/B. Upstream's own recipe (extracted from the tag into recipes/up25-*), round-to-nearest, the same formats as our
# q4m-w4rtn/w4gptq (w4nl64 experts, int8 trunk, E4M3 hc/MTP fc, fixed-scale n-gram, u2 draft head); int8 KV, which is
# what upstream's catalogue has for gqa 8 at the 4-token page (docs/QWEN4-35B.md). CPU only, capped, no network, no GPU.
#
#   scripts/convert-up25.sh                -> rad/up25-w4rtn/up25-w4rtn.rad
#   PLAN=1 scripts/convert-up25.sh         --plan-only
set -uo pipefail
export PATH="$PATH:/snap/bin"
Q=$ML_WORK; SRC=$Q/hf-bf16; TOK=$SRC/tokenizer-compat/tokenizer.json
IMG="${IMG:-radiance-mainlobe:up25-build}"
REC=$Q/recipes/up25-qwen4moe35b-w4nl64-i8-hc8m-v2.recipe
D=$Q/rad/up25-w4rtn; OUT=$D/up25-w4rtn.rad; LOG=$Q/logs/convert.up25-w4rtn.log
mkdir -p "$D"
EXTRA=(-o "$OUT"); [ "${PLAN:-0}" = 1 ] && { EXTRA=(-o /dev/null --plan-only); LOG=$Q/logs/convert.plan-up25-w4rtn.log; }
[ "${PLAN:-0}" = 1 ] || [ ! -e "$OUT" ] || { echo "$OUT exists" >&2; exit 1; }
t0=$(date +%s)
echo "[$(date '+%F %T')] rad-convert (up25): $SRC -> ${EXTRA[*]}" | tee -a "$Q/logs/convert.log"
docker run --rm --name q4m-convert-up25 --network none --cpus "${CPUS:-24}" --memory "${MEM:-96g}" --memory-swap "${MEM:-96g}" \
  --cpu-shares 2 --user "$(id -u):$(id -g)" -v "$SRC:$SRC:ro" -v "$Q/rad:$Q/rad" -v "$REC:$REC:ro" \
  -e OMP_NUM_THREADS="${CPUS:-24}" -e RADIANCE_HOME=/build/radiance_home \
  "$IMG" nice -n 19 ionice -c3 /build/bin/rad-convert --home /build/radiance_home "$SRC" --cpu --max-spec 3 \
  --kernels libr4d:libavx:libref --kv-cache-dtype i8 --tokenizer "$TOK" --recipe "$REC" --max-ctx 262144 "${EXTRA[@]}" -v \
  > "$LOG" 2>&1
st=$?; dt=$(( $(date +%s) - t0 ))
echo "[$(date '+%F %T')] rad-convert (up25): exit $st after $((dt / 60)) min $((dt % 60)) s (log $LOG)" | tee -a "$Q/logs/convert.log"
[ $st = 0 ] || { [ "${PLAN:-0}" = 1 ] || rm -f "$OUT"; exit $st; }
[ "${PLAN:-0}" = 1 ] || { cp "$REC" "$D/"; echo "up25-w4rtn -> $OUT ($(du -h "$OUT" | cut -f1))" | tee -a "$Q/logs/convert.log"; }
