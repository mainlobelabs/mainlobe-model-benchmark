#!/usr/bin/env bash
# convert-up25-abl-w5.sh -- DRAFT (2026-12-05). The abliterated Qwen4-35B-A3B -> RAD2 with UPSTREAM radiance v2.5.0's
# converter (radiance-mainlobe:up25-build), GPTQ'd into five-bit w5nl64 experts on the fork's stock Grams: the upstream
# twin of rad/abl-w5gptq. scripts/convert-up25.sh with the abl source, this folder's recipe and CALIB mounted.
# CPU only, capped, no network, no GPU devices.
#
#   deploy/upstream/convert-up25-abl-w5.sh           -> rad/up25-abl-w5gptq/up25-abl-w5gptq.rad  (~46.3 GB, ~90 min)
#   PLAN=1 deploy/upstream/convert-up25-abl-w5.sh    --plan-only (seconds): recipe + kernels check, writes nothing
#
# --kv-cache-dtype i8: the cache width rad-convert plans at takes bf16 | i8 only (tools/rad_convert.cpp:447, 687-691),
# and upstream serves no E4M3 cache for qwen4exp anyway (core/engine_bringup.cpp:1369-1380).
set -uo pipefail
export PATH="$PATH:/snap/bin"
Q=$ML_WORK; SRC=$Q/hf-abl-openuncensored; TOK=$SRC/tokenizer-compat/tokenizer.json
CALIB=${CALIB:-$Q/grams/q4m-w4rtn}
IMG="${IMG:-radiance-mainlobe:up25-build}"
REC=$Q/deploy/upstream/up25-abl-w5nl64gptq-i8-hc8m.recipe
D=$Q/rad/up25-abl-w5gptq; OUT=$D/up25-abl-w5gptq.rad; LOG=$Q/logs/convert.up25-abl-w5gptq.log
[ -f "$SRC/config.json" ] && [ -f "$TOK" ] || { echo "no checkpoint/tokenizer at $SRC" >&2; exit 1; }
[ "$(find "$CALIB" -maxdepth 1 -name 'gram.r*.bin' | wc -l)" -ge 10400 ] || { echo "CALIB $CALIB: fewer than 10400 Grams" >&2; exit 1; }
EXTRA=(-o "$OUT"); [ "${PLAN:-0}" = 1 ] && { EXTRA=(-o /dev/null --plan-only); LOG=$Q/logs/convert.plan-up25-abl-w5gptq.log; }
if [ "${PLAN:-0}" != 1 ]; then
  [ ! -e "$OUT" ] || { echo "$OUT exists" >&2; exit 1; }
  # 43.00 GiB of weights = 46,263,795,712 bytes for the fork's identical container; keep 8 GB spare after it.
  avail=$(df --output=avail -B1 "$Q/rad" | tail -1)
  [ "$avail" -gt $(( 54 * 1000 ** 3 )) ] || { echo "only $((avail / 1000 ** 3)) GB free; need ~54 GB (46.3 GB container + spare)" >&2; exit 1; }
  mkdir -p "$D"
fi
t0=$(date +%s)
echo "[$(date '+%F %T')] rad-convert (up25 abl w5): $SRC -> ${EXTRA[*]} (CALIB $CALIB)" | tee -a "$Q/logs/convert.log"
docker run --rm --name q4m-convert-up25-abl --network none --cpus "${CPUS:-24}" --memory "${MEM:-96g}" --memory-swap "${MEM:-96g}" \
  --cpu-shares 2 --user "$(id -u):$(id -g)" -v "$SRC:$SRC:ro" -v "$Q/rad:$Q/rad" -v "$REC:$REC:ro" -v "$CALIB:$CALIB:ro" \
  -e OMP_NUM_THREADS="${CPUS:-24}" -e RADIANCE_HOME=/build/radiance_home -e CALIB="$CALIB" \
  "$IMG" nice -n 19 ionice -c3 /build/bin/rad-convert --home /build/radiance_home "$SRC" --cpu --max-spec 3 \
  --kernels libr4d:libavx:libref --kv-cache-dtype i8 --tokenizer "$TOK" --recipe "$REC" --max-ctx 262144 "${EXTRA[@]}" -v \
  > "$LOG" 2>&1
st=$?; dt=$(( $(date +%s) - t0 ))
echo "[$(date '+%F %T')] rad-convert (up25 abl w5): exit $st after $((dt / 60)) min $((dt % 60)) s (log $LOG)" | tee -a "$Q/logs/convert.log"
[ $st = 0 ] || { [ "${PLAN:-0}" = 1 ] || rm -f "$OUT"; exit $st; }
if [ "${PLAN:-0}" != 1 ]; then
  cp "$REC" "$D/"
  echo "up25-abl-w5gptq -> $OUT ($(du -h "$OUT" | cut -f1)); gptq misses: $(grep -c 'no calibration for' "$LOG")" | tee -a "$Q/logs/convert.log"
fi
