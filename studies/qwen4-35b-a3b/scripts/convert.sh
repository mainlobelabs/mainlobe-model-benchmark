#!/usr/bin/env bash
# convert.sh -- Qwen4-35B-A3B -> .rad, CPU only (production keeps serving). Same pattern as
# $ML_DATA/pipeline/convert-recipe.sh: rad-convert inside the converter image, CPU/memory capped,
# no network, no GPU devices, nice 19 / ionice idle. Reads the HF checkpoint read-only.
#
#   scripts/convert.sh fp8x       recipes/q4m-fp8x-i8-hc8m.recipe        -> rad/q4m-fp8x/q4m-fp8x.rad
#   scripts/convert.sh w4rtn      recipes/q4m-w4nl64rtn-i8-hc8m.recipe   -> rad/q4m-w4rtn/q4m-w4rtn.rad
#   scripts/convert.sh bf16       no recipe (KL reference / Gram recording) -> rad/q4m-bf16/q4m-bf16.rad
#   CALIB=DIR scripts/convert.sh w4gptq   recipes/q4m-w4nl64gptq-i8-hc8m.recipe (GPTQ on DIR's Grams) -> rad/q4m-w4gptq/
#   CALIB=DIR scripts/convert.sh w5gptq   recipes/q4m-w5nl64gptq-i8-hc8m.recipe (five-bit w5nl codebook) -> rad/q4m-w5gptq/
#   scripts/convert.sh fp8x-ngbf16  fp8x with the n-gram table kept bf16 (diagnostic) -> rad/q4m-fp8x-ngbf16/
#   scripts/convert.sh plan V     --plan-only for V (fp8x | w4rtn | w4gptq): checks the recipe against the kernels
#
#   SRC=DIR TAG=NAME ...          another checkpoint of this architecture (the abliterated one): outputs rad/NAME-V/NAME-V.rad
#
# The recipes carry @NGRAM_SCALE@; set NGRAM_SCALE (measured with scripts/tensor_stats.py) or the run refuses.
# Env: IMG (radiance-mainlobe:q4m-build), CPUS (24), MEM (96g), EXTRA (more rad-convert flags).
set -uo pipefail
export PATH="$PATH:/snap/bin"
Q=$ML_WORK
SRC="${SRC:-$Q/hf-bf16}"
TAG="${TAG:-q4m}"
TOK=$SRC/tokenizer-compat/tokenizer.json
IMG="${IMG:-radiance-mainlobe:q4m-build}"
# The context bound declare runs at. The checkpoint says 1048576, at which the QSA score plane (rows x ctx/4) is
# 8 GiB at the default 8192 rows and qwen4exp refuses; production serves 262144 (--max-model-len).
MAXCTX="${MAXCTX:-262144}"
LOGDIR=$Q/logs; mkdir -p "$LOGDIR" "$Q/rad"
ts() { date +%F_%T; }
log() { echo "[$(ts)] $*" | tee -a "$LOGDIR/convert.log"; }
die() { log "FATAL: $*"; exit 1; }

[ -f "$SRC/config.json" ] || die "no checkpoint at $SRC"
[ -f "$TOK" ] || die "no $TOK"
n=$(ls "$SRC"/model-*-of-00033.safetensors 2>/dev/null | wc -l)
[ "$n" = 33 ] || die "checkpoint incomplete: $n of 33 shards"

recipe_for() {  # $1 = variant -> path of the scale-filled recipe
  local r
  case "$1" in
    fp8x)  r=$Q/recipes/q4m-fp8x-i8-hc8m.recipe ;;
    w4rtn) r=$Q/recipes/q4m-w4nl64rtn-i8-hc8m.recipe ;;
    w4gptq) r=$Q/recipes/q4m-w4nl64gptq-i8-hc8m.recipe
            [ -n "${CALIB:-}" ] && [ -d "$CALIB" ] || die "w4gptq needs CALIB=<Gram directory>" ;;
    w5gptq) r=$Q/recipes/q4m-w5nl64gptq-i8-hc8m.recipe
            [ -n "${CALIB:-}" ] && [ -d "$CALIB" ] || die "w5gptq needs CALIB=<Gram directory>" ;;
    fp8x-ngbf16) r=$Q/recipes/q4m-fp8x-ngbf16-i8-hc8m.recipe ;;
    *) die "unknown variant $1" ;;
  esac
  # 2^-7, bf16-exact: measured 2026-12-04 (notes/ngram-dist.txt). The table's absmax is 2.297 (3.8 FN: 0.0547),
  # every shard 1.38-2.30, rms 0.246; fixed scales from absmax/448 to 1.7x that all give rel_l2 0.0264 (3.8 FN's
  # plateau), none clipped. 3.8 FN's 1.993e-4 would clip 71.7% of the table (rel_l2 0.736).
  NGRAM_SCALE="${NGRAM_SCALE:-0.0078125}"
  local out=$Q/rad/.recipes/$TAG-$(basename "$r"); mkdir -p "$(dirname "$out")"
  sed "s/@NGRAM_SCALE@/$NGRAM_SCALE/" "$r" > "$out"
  grep -q '@NGRAM_SCALE@' "$out" && die "scale not substituted"
  echo "$out"
}

CAL_ARGS=(); [ -n "${CALIB:-}" ] && CAL_ARGS=(-v "$CALIB:$CALIB:ro" -e "CALIB=$CALIB")

rc() {  # $1 = label, rest = rad-convert args
  local label="$1"; shift
  local t0; t0=$(date +%s)
  log "rad-convert [$label] ($IMG): $*"
  docker run --rm --name "q4m-convert-$label" --network none \
    --cpus "${CPUS:-24}" --memory "${MEM:-96g}" --memory-swap "${MEM:-96g}" --cpu-shares 2 \
    --user "$(id -u):$(id -g)" -v "$SRC:$SRC:ro" -v "$Q/rad:$Q/rad" "${CAL_ARGS[@]}" \
    -e "OMP_NUM_THREADS=${CPUS:-24}" \
    "$IMG" nice -n 19 ionice -c3 /build/bin/rad-convert --home /build/radiance_home "$@" \
    > "$LOGDIR/convert.$label.log" 2>&1
  local st=$? dt=$(( $(date +%s) - t0 ))
  log "rad-convert [$label]: exit $st after $((dt / 60)) min $((dt % 60)) s (log $LOGDIR/convert.$label.log)"
  return $st
}

V="${1:-}"; shift || true
case "$V" in
  fp8x|w4rtn|w4gptq|w5gptq|fp8x-ngbf16)
    rec=$(recipe_for "$V") || exit 1
    d=$Q/rad/$TAG-$V; mkdir -p "$d"; out=$d/$TAG-$V.rad
    [ -e "$out" ] && die "$out exists; move it aside first"
    rc "$TAG-$V" "$SRC" -o "$out" --tokenizer "$TOK" --recipe "$rec" --max-ctx "$MAXCTX" -v ${EXTRA:-} || { rm -f "$out"; die "$V convert failed"; }
    cp "$rec" "$d/" && log "$V -> $out ($(du -h "$out" | cut -f1))" ;;
  bf16)
    d=$Q/rad/$TAG-bf16; mkdir -p "$d"; out=$d/$TAG-bf16.rad
    [ -e "$out" ] && die "$out exists; move it aside first"
    rc "$TAG-bf16" "$SRC" -o "$out" --tokenizer "$TOK" --max-ctx "$MAXCTX" -v ${EXTRA:-} || { rm -f "$out"; die "bf16 convert failed"; }
    log "bf16 -> $out ($(du -h "$out" | cut -f1))" ;;
  plan)
    W="${1:?plan needs a variant}"
    rec=$(recipe_for "$W") || exit 1
    rc "plan-$TAG-$W" "$SRC" -o /dev/null --tokenizer "$TOK" --recipe "$rec" --max-ctx "$MAXCTX" --plan-only -v ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
