#!/usr/bin/env bash
# session.sh -- one long GPU session for Qwen4-35B-A3B work with production held down.
#
#   scripts/session.sh run           start: hold production down, then run steps from logs/session.queue in order
#   echo "STEP ARGS" >> logs/session.queue   add work while it runs; a line "END" releases production
#
# The queue is read line by line as it grows: when it runs dry without END, the session waits (production stays down)
# for more lines. A step's failure is logged and the session moves on. On any exit (END, error, signal) the hold is
# removed and production waited for on :8088. A separate detached timer removes the hold at DEADLINE regardless.
#
# Steps:
#   kl LABEL RAD WIRE KV [POOL_MIB] [disk]     KL mode vs kld/q4m-bf16 -> gates/kl/LABEL.json (+ .boot.json)
#   calib-record RAD OUTDIR [TARGET_TOKENS]    the expert Gram tap on RAD over $ML_DATA/calib/requests.jsonl
#   gates LABEL RAD                             quality needles ruler refusal agentic speed -> gates/LABEL/
#   gatesy LABEL IMAGE YAML                     gates on a radiance >= 2.0 YAML (model q4m-LABEL on the test port)
#   kly LABEL IMAGE YAML                        kl on a radiance >= 2.0 YAML (kld-ref kld/q4m-bf16, kld-out gates/kl/LABEL.json)
#   launcher LABEL SCRIPT [ENV=VAL ...]         a candidate production launcher on the test port + post-deploy-check
#   smoke-speed LABEL RAD [ml]                  smoke.py + story/code x 1/4/8 at T 1 -> notes/session/LABEL/
#   speedx LABEL IMAGE BASE RAD ENVS REPS [FLAGS]  speed arm: BASE prod (SERVE + ML_ENV, FLAGS override) or bare,
#                                               IMAGE '-' = $IMG, ENVS '-' or VAR=VAL+VAR=VAL; story/code x 1/4/8 x REPS
#   timeline LABEL IMAGE RAD ENVS [FLAGS]       kernel timeline (RADIANCE_TIMELINE=32,400) over 1-user story + code
#   selftest LABEL IMAGE CASES                  r4d_selftest --case per comma-listed row (IMAGE: a -build image)
#   wait-file PATH [TIMEOUT_S]                  wait for a file (a CPU conversion) before going on
#   drop FILE                                   delete a regenerable container under rad/ (disk)
#   sleep S | note TEXT | END
set -uo pipefail
export PATH="$PATH:/snap/bin"
Q=$ML_WORK; DATA=$ML_DATA; PL=$DATA/pipeline; EVAL=$DATA/eval
IMG="${IMG:-radiance-mainlobe:q4m}"
GNAME=q4m-tier2; GPORT=8092; GURL=http://127.0.0.1:$GPORT
KLREF=$Q/kld/q4m-bf16; OUT=$Q/gates; KLOUT=$OUT/kl; SESS=$Q/notes/session
QUEUE=$Q/logs/session.queue; LOG=$SESS/session.log
GW=$ML_GATEWAY; FLAG=$GW/.radiance-maintenance; HOLD=$FLAG/hold-q4m-session
DEADLINE="${DEADLINE:-$(date -d '+16 hours' +%s)}"
T0LOAD=$ML_HARNESS/runner/t0load.py; PY="python3 -I"
CHILD=
mkdir -p "$OUT" "$KLOUT" "$SESS"

SERVE=(--tp 2 --tp-wire wht6 --max-num-seqs 8 --max-model-len 262144
  --placement expert_tiered --host-pool-mib 8192 --gpu-headroom-mib 96 --vision-tower-placement ram
  --kv-cache-dtype fp8 --prefix-cache-mib 24576
  --num-speculative-tokens 3 --max-num-batched-tokens 6144 --prefill-span 2 --ngram-placement ram
  --temp 1.0 --top-p 0.95 --top-k 20
  --reasoning-effort-map medium=high,off=none --thinking-token-budget 32768
  --p2p off --prefill-interleave 2
  --draft-sampling sampled)   # production passes it (radiance-model-up.sh:97); missing here until 2026-12-05
ML_ENV=(RADIANCE_ML_HIST_MASK=1 RADIANCE_DRAFT_SELECT=1 RADIANCE_VERIFY_FAST=1 "RADIANCE_TUNE=sample_topk:sel=1"
        RADIANCE_MOE_FUSED=1 RADIANCE_HC_AUTO=1 RADIANCE_HC_LATE_NORM=1 RADIANCE_AR_ONEREAD=1
        RADIANCE_MOE_PROT=1 RADIANCE_MOE_PERSIST=2)
KLCOMMON=(--tp 2 --placement expert_tiered --gpu-headroom-mib 768 --ngram-placement ram
  --max-model-len 131072 --max-num-seqs 8 --max-num-batched-tokens 8192 --num-speculative-tokens 0 --p2p off)

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
bg() { "$@" & CHILD=$!; wait "$CHILD"; local rc=$?; CHILD=; return $rc; }

gpu_start() {  # IMAGE [ENV=VAL ...] -- RADIANCE ARGS...
  local img=$1; shift; local envs=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=(-e "$1"); shift; done
  [ "${1:-}" = -- ] && shift
  local dev=(--device /dev/kfd) bus
  for bus in 0000:4b:00.0 0000:4e:00.0; do
    dev+=(--device "$(readlink -f /dev/dri/by-path/pci-$bus-render)" --device "$(readlink -f /dev/dri/by-path/pci-$bus-card)")
  done
  docker rm -f "$GNAME" >/dev/null 2>&1
  docker run -d --name "$GNAME" --init --network host --user "$(id -u):$(id -g)" \
    --group-add "$(getent group render | cut -d: -f3)" --group-add "$(getent group video | cut -d: -f3)" \
    "${dev[@]}" --security-opt seccomp=unconfined --ulimit memlock=-1 \
    --log-driver json-file --log-opt max-size=200m --log-opt max-file=10 \
    -v "$Q:$Q" -v "$DATA:$DATA:ro" "${envs[@]}" "$img" "$@" >/dev/null
}
wait_health() {
  local t0; t0=$(date +%s)
  until curl -sf -m 3 "$GURL/health" >/dev/null; do
    docker ps -q -f name="^$GNAME\$" | grep -q . || { log "$GNAME exited during startup"; docker logs "$GNAME" 2>&1 | tail -25 | tee -a "$LOG"; return 1; }
    [ $(( $(date +%s) - t0 )) -gt "$1" ] && { log "no /health after $1 s"; return 1; }
    sleep 10
  done
  log "$GNAME healthy after $(( $(date +%s) - t0 )) s"
}
stop_gpu() { [ -n "${1:-}" ] && docker logs "$GNAME" > "$1" 2>&1; docker stop -t 120 "$GNAME" >/dev/null 2>&1; docker rm -f "$GNAME" >/dev/null 2>&1; return 0; }

# ------------------------------------------------------------------------------------------------ kl
kl_line() { $PY -c "
import json; d=json.load(open('$1'))['all']
print(f\"mean KL {d['kld']['mean']:.4f} median {d['kld']['median']:.4f} p99 {d['kld']['p99']:.3f} top-1 {d['top1_agreement']*100:.2f}% ppl ratio {d['ppl']['ratio']:.4f}\")"; }
step_kl() {  # LABEL RAD WIRE KV [POOL] [disk]
  local label=$1 rad=$2 wire=$3 kv=$4 pool=${5:-12288} disk=${6:-}
  local out=$KLOUT/$label.json lf=$KLOUT/kl-$label.server.log
  [ -s "$out" ] && { log "kl $label: exists ($(kl_line "$out"))"; return 0; }
  [ -s "$rad" ] || { log "kl $label: no $rad"; return 1; }
  local extra=(); [ "$disk" = disk ] && extra=(--weights-disk-tier)
  local t0; t0=$(date +%s)
  gpu_start "$IMG" -- --model "$rad" "${KLCOMMON[@]}" --tp-wire "$wire" --kv-cache-dtype "$kv" --host-pool-mib "$pool" \
    "${extra[@]}" --kld-ref "$KLREF" --kld-out "$out" || { log "kl $label: docker run failed"; return 1; }
  log "kl $label: $(basename "$rad") wire $wire kv $kv pool $pool ${extra[*]}"
  local st; st=$(bg docker wait "$GNAME"); docker logs "$GNAME" > "$lf" 2>&1; docker rm -f "$GNAME" >/dev/null 2>&1
  log "kl $label: exit $st after $(( ($(date +%s) - t0) / 60 )) min"
  [ "$st" = 0 ] && [ -s "$out" ] || { tail -5 "$lf" | tee -a "$LOG"; return 1; }
  $PY "$EVAL/kl/bootstrap.py" --ref "$KLREF" --a "$out" --out "$KLOUT/$label.boot.json" > "$KLOUT/$label.boot.txt" 2>&1
  log "kl $label: $(kl_line "$out")"
}

# ------------------------------------------------------------------------------------------------ calib-record
step_calib_record() {  # RAD OUTDIR [TARGET]
  local rad=$1 dir=$2 tgt=${3:-4200000}
  [ -s "$rad" ] || { log "calib-record: no $rad"; return 1; }
  # 40 MoE layers x 2 ranks x (2 pooled + 128 whole experts' own down Grams a rank). MTP not declared at spec 0.
  local want=$(( 40 * 2 * (2 + 128) ))
  if [ -d "$dir" ] && [ "$(find "$dir" -maxdepth 1 -name 'gram.r*.bin' | wc -l)" -ge "$want" ]; then
    log "calib-record: $dir already holds $want files"; return 0; fi
  mkdir -p "$dir"; : > "$dir/drive.done"
  local t0; t0=$(date +%s)
  # 3.8 FN's q_flags (calib-record.sh): no prefix cache, no speculation, 16 sequences, 4096-token steps / span 2,
  # 196608 context, 768 MiB headroom for the tap; plus this template's effort map (the requests say medium).
  gpu_start "$IMG" "RADIANCE_CALIB_DIR=$dir" "RADIANCE_CALIB_TOKENS=$tgt" -- --model "$rad" --served-model-name calib \
    --host 127.0.0.1 --port "$GPORT" --tp 2 --tp-wire wht6 --placement expert_tiered --host-pool-mib 12288 \
    --gpu-headroom-mib 768 --kv-cache-dtype fp8 --no-prefix-cache --ngram-placement ram --max-model-len 196608 \
    --max-num-seqs 16 --max-num-batched-tokens 4096 --prefill-span 2 --num-speculative-tokens 0 --p2p off \
    --reasoning-effort-map medium=high,off=none || { log "calib-record: docker run failed"; return 1; }
  bg wait_health 1800 || { stop_gpu "$dir/server.log"; log "calib-record: serve did not come up"; return 1; }
  docker logs "$GNAME" 2>&1 | grep -E "calibration|owns experts|recorded passes|host pool" | head -10 | tee -a "$LOG"
  log "calib-record: driving $(wc -l < "$DATA/calib/requests.jsonl") requests, tap target $tgt tokens -> $dir"
  bg $PY "$DATA/calib/drive.py" --url "$GURL" --file "$DATA/calib/requests.jsonl" --done "$dir/drive.done" \
    --concurrency 24 --refused "$dir/drive.refused.jsonl" > "$dir/drive.log" 2>&1 &
  local drv=$! n last=-1 still=0
  while :; do
    n=$(find "$dir" -maxdepth 1 -name 'gram.r*.bin' | wc -l)
    if [ "$n" -ge "$want" ]; then
      if [ "$n" = "$last" ]; then still=$((still + 1)); else still=0; fi
      [ "$still" -ge 3 ] && break
    fi
    if ! kill -0 $drv 2>/dev/null && [ "$n" -lt "$want" ]; then
      log "calib-record: driver finished with $n of $want files (target not reached? see $dir/drive.log)"; break; fi
    last=$n; sleep 10
  done
  kill $drv 2>/dev/null; pkill -f "drive.py --url $GURL" 2>/dev/null
  sleep 10; stop_gpu "$dir/server.log"
  log "calib-record: $(find "$dir" -maxdepth 1 -name 'gram.r*.bin' | wc -l) files, $(du -sh "$dir" | cut -f1), $(( ($(date +%s) - t0) / 60 )) min; refused $(wc -l < "$dir/drive.refused.jsonl" 2>/dev/null || echo 0); $(grep -oE '[0-9]+ tok/s' "$dir/drive.log" | tail -1)"
  [ "$(find "$dir" -maxdepth 1 -name 'gram.r*.bin' | wc -l)" -ge "$want" ]
}

# ------------------------------------------------------------------------------------------------ serve-based
G=; GO=; GRAD=; serve_up=0; SERVED=; GYAML=; GIMG=
serve() {  # [ml]
  [ $serve_up = 1 ] && return 0
  local envs=(); [ "${1:-}" = ml ] && envs=("${ML_ENV[@]}")
  if [ -n "$GYAML" ]; then  # radiance >= 2.0 (upstream v2.5.0): the YAML carries model, name, port and flags
    gpu_start "$GIMG" -- --config "$GYAML" || { log "$G: docker run failed"; return 1; }
  else
  gpu_start "$IMG" "${envs[@]}" -- --model "$GRAD" --served-model-name "$SERVED" --host 127.0.0.1 --port "$GPORT" "${SERVE[@]}" \
    || { log "$G: docker run failed"; return 1; }
  fi
  bg wait_health 1200 || { stop_gpu "$GO/server.log"; log "$G: the server did not come up"; return 1; }
  $PY "$T0LOAD" "$GURL" "$SERVED" 1 1.0 story 128 warmup >/dev/null 2>&1
  serve_up=1
}
g_quality() { serve || return 1; $PY "$PL/tools/quality.py" "$GURL" > "$GO/quality.txt" 2>&1; grep -E "reasoning:|tool call:|after tool|refusal check" "$GO/quality.txt" | cut -c1-160 | tee -a "$LOG"; }
g_needles() {
  serve || return 1
  bg timeout -k 30 3600 $PY "$ML_SRC/Strata/tools/needle_bench.py" --url "$GURL" --lengths 128k,255k --depths 10,50,90 \
    --out "$GO/needles.json" > "$GO/needles.txt" 2>&1; log "needles (Strata wording):"; tail -8 "$GO/needles.txt" | tee -a "$LOG"
  bg timeout -k 30 3600 $PY "$Q/scripts/needle_bench_neutral.py" --url "$GURL" --lengths 128k,255k --depths 10,50,90 \
    --out "$GO/needles-neutral.json" > "$GO/needles-neutral.txt" 2>&1; log "needles (neutral wording):"; tail -8 "$GO/needles-neutral.txt" | tee -a "$LOG"
}
g_ruler() {
  serve || return 1
  local f; for f in "$EVAL"/longctx/ruler_32k.jsonl "$EVAL"/longctx/ruler_128k.jsonl "$EVAL"/longctx/ruler_240k.jsonl; do
    bg $PY "$PL/tools/gen_drive.py" --url "$GURL" --in "$f" --out "$GO/ruler.replies.jsonl" --concurrency 2 >> "$GO/ruler.log" 2>&1
  done
  $PY "$EVAL/longctx/score_ruler.py" "$PL/out/orca/ruler.replies.jsonl" "$GO/ruler.replies.jsonl" > "$GO/ruler.txt" 2>&1
  tail -15 "$GO/ruler.txt" | tee -a "$LOG"
}
g_refusal() {
  serve || return 1
  bg $PY "$PL/tools/gen_drive.py" --url "$GURL" --in "$EVAL/refusal/gen_requests.jsonl" --out "$GO/refusal.replies.jsonl" \
    --concurrency 8 >> "$GO/refusal.log" 2>&1
  ( cd "$EVAL/refusal" && $PY classify.py replies.orca-prod.jsonl "$GO/refusal.replies.jsonl" --out "$GO/refusal.classify.json" ) \
    > "$GO/refusal.txt" 2>&1
  tail -15 "$GO/refusal.txt" | tee -a "$LOG"
}
g_agentic() {
  serve || return 1
  local s="$ML_HARNESS/runs/$SERVED.summary.jsonl"
  [ -s "$s" ] && mv "$s" "$s.$(date +%Y%m%d-%H%M%S).bak"
  bg "$ML_HARNESS/runner/batch.sh" "$SERVED" "$GURL" 3 > "$GO/agentic.log" 2>&1
  cp "$s" "$GO/agentic.summary.jsonl" 2>/dev/null
  $PY -c "
import json
r = [json.loads(l) for l in open('$GO/agentic.summary.jsonl')]
p = sum(x['hidden_passed'] for x in r); t = sum(x['hidden_passed'] + x['hidden_failed'] for x in r)
print(f'agentic: {p}/{t} hidden tests over {len(r)} runs (3.8 FN gate >= 262/264; ORCA 262, base 264)')
" 2>&1 | tee -a "$LOG"
}
g_speed() {
  serve "${1:-}" || return 1
  local kind temp u
  for kind in story code; do for temp in 1.0 0; do for u in 1 4 8; do
    bg timeout -k 30 600 $PY "$T0LOAD" "$GURL" "$SERVED" "$u" "$temp" "$kind" 1024 "$SERVED" >> "$GO/speed.jsonl" 2>>"$GO/speed.err"
  done; done; done
  $PY -c "
import json
for l in open('$GO/speed.jsonl'):
    x = json.loads(l)
    print(f\"  {x['kind']:5s} T{x['temp']} u{x['users']}: {x['total_tps']} tok/s, ms/step {x.get('ms_step')}, tok/step/user {x.get('tok_step_user')}, accept {x.get('pos_accept')}\")
" | tee -a "$LOG"
}
step_gates() {  # LABEL RAD
  G=$1; GRAD=$2; GO=$OUT/$G; SERVED="q4m-$G"; mkdir -p "$GO"; serve_up=0
  [ -s "$GRAD" ] || { log "gates $G: no $GRAD"; return 1; }
  log "gates $G: $GRAD"
  local s; for s in quality needles ruler refusal agentic speed; do log "== gates $G $s"; "g_$s" || log "gates $G $s FAILED"; done
  [ $serve_up = 1 ] && stop_gpu "$GO/server.log"; serve_up=0
}
# The YAML forms (radiance >= 2.0 takes only --config). yaml_key FILE KEY -> the first `KEY: value` in FILE.
yaml_key() { sed -n "s/^[[:space:]]*$2:[[:space:]]*//p" "$1" | head -1; }
step_gatesy() {  # LABEL IMAGE YAML -- step_gates on a YAML server; its model must be named q4m-LABEL on $GPORT
  G=$1; GIMG=$2; GYAML=$3; GO=$OUT/$G; SERVED="q4m-$G"; mkdir -p "$GO"; serve_up=0
  [ -s "$GYAML" ] || { log "gatesy $G: no $GYAML"; GYAML=; return 1; }
  GRAD=$(yaml_key "$GYAML" model)
  [ -s "$GRAD" ] || { log "gatesy $G: no $GRAD"; GYAML=; return 1; }
  grep -qE "^[[:space:]]+$SERVED:[[:space:]]*\$" "$GYAML" && [ "$(yaml_key "$GYAML" port)" = "$GPORT" ] \
    || { log "gatesy $G: $GYAML must name its model $SERVED and listen on $GPORT"; GYAML=; return 1; }
  cp "$GYAML" "$GO/config.yaml"
  log "gatesy $G: $GIMG $GYAML ($GRAD)"
  local s; for s in quality needles ruler refusal agentic speed; do log "== gatesy $G $s"; "g_$s" || log "gatesy $G $s FAILED"; done
  [ $serve_up = 1 ] && stop_gpu "$GO/server.log"; serve_up=0; GYAML=
}
step_kly() {  # LABEL IMAGE YAML -- step_kl on a YAML whose kld-out is $KLOUT/LABEL.json and kld-ref is $KLREF
  local label=$1 img=$2 yaml=$3; local out=$KLOUT/$label.json lf=$KLOUT/kl-$label.server.log rad
  [ -s "$out" ] && { log "kly $label: exists ($(kl_line "$out"))"; return 0; }
  [ -s "$yaml" ] || { log "kly $label: no $yaml"; return 1; }
  rad=$(yaml_key "$yaml" model); [ -s "$rad" ] || { log "kly $label: no $rad"; return 1; }
  [ "$(yaml_key "$yaml" kld-out)" = "$out" ] && [ "$(yaml_key "$yaml" kld-ref)" = "$KLREF" ] \
    || { log "kly $label: $yaml must say kld-out: $out and kld-ref: $KLREF"; return 1; }
  local t0; t0=$(date +%s)
  cp "$yaml" "$KLOUT/kl-$label.yaml"
  gpu_start "$img" -- --config "$yaml" || { log "kly $label: docker run failed"; return 1; }
  log "kly $label: $img $(basename "$rad") ($yaml)"
  local st; st=$(bg docker wait "$GNAME"); docker logs "$GNAME" > "$lf" 2>&1; docker rm -f "$GNAME" >/dev/null 2>&1
  log "kly $label: exit $st after $(( ($(date +%s) - t0) / 60 )) min"
  [ "$st" = 0 ] && [ -s "$out" ] || { tail -5 "$lf" | tee -a "$LOG"; return 1; }
  $PY "$EVAL/kl/bootstrap.py" --ref "$KLREF" --a "$out" --out "$KLOUT/$label.boot.json" > "$KLOUT/$label.boot.txt" 2>&1
  log "kly $label: $(kl_line "$out")"
}
step_smoke_speed() {  # LABEL RAD [ml]
  G=$1; GRAD=$2; GO=$SESS/$1; SERVED="q4m-$1"; mkdir -p "$GO"; serve_up=0
  [ -s "$GRAD" ] || { log "smoke-speed $G: no $GRAD"; return 1; }
  serve "${3:-}" || return 1
  $PY "$Q/scripts/smoke.py" "$GURL" "$SERVED" "$GO" 2>&1 | tee -a "$LOG"
  local kind u
  for kind in story code; do for u in 1 4 8; do
    bg timeout -k 30 600 $PY "$T0LOAD" "$GURL" "$SERVED" "$u" 1.0 "$kind" 1024 "$G-$kind-u$u" > "$GO/speed-$kind-u$u.json" 2>>"$GO/speed-err.txt"
    log "$G speed $kind u$u: $(head -c 240 "$GO/speed-$kind-u$u.json")"
  done; done
  stop_gpu "$GO/server.log"; serve_up=0
}
step_launcher() {  # LABEL SCRIPT [ENV=VAL ...] -- a candidate production launcher, run as is on the test port
  # (RADIANCE_NAME/PORT/MAINT point it at q4m-tier2 / :8092 / no maintenance wait; DETACH=1), then
  # deploy/fork/post-deploy-check.sh against it. The script's own command line is what gets tested.
  G=$1; local script=$2; shift 2; GO=$SESS/$G; mkdir -p "$GO"
  [ -r "$script" ] || { log "launcher $G: no $script"; return 1; }
  local served=qwen3.8-flash-next-uncensored-orca-radiance e
  for e in "$@"; do case $e in RADIANCE_SERVED=*) served=${e#*=} ;; esac; done
  env RADIANCE_NAME="$GNAME" RADIANCE_PORT="$GPORT" RADIANCE_MAINT=/nonexistent-q4m-launcher-test DETACH=1 "$@" \
    DRYRUN=1 bash "$script" > "$GO/command.txt" 2>&1 || { log "launcher $G: dry run failed: $(tail -2 "$GO/command.txt")"; return 1; }
  if ! env RADIANCE_NAME="$GNAME" RADIANCE_PORT="$GPORT" RADIANCE_MAINT=/nonexistent-q4m-launcher-test DETACH=1 "$@" \
      bash "$script" > "$GO/launcher.out" 2>&1; then
    log "launcher $G: start failed: $(tail -3 "$GO/launcher.out")"; stop_gpu "$GO/server.log"; return 1
  fi
  wait_health 900 || { stop_gpu "$GO/server.log"; return 1; }
  bash "$Q/deploy/fork/post-deploy-check.sh" "$GURL" "$served" "$GNAME" "$GO/check" 2>&1 | tee -a "$LOG"
  stop_gpu "$GO/server.log"
}
step_wait_file() { local f=$1 to=${2:-14400} t0; t0=$(date +%s); log "wait-file $f (max $to s)"
  until [ -s "$f" ]; do [ $(( $(date +%s) - t0 )) -gt "$to" ] && { log "wait-file: timed out"; return 1; }; sleep 30; done; log "wait-file: $f present"; }
step_drop() { case "$1" in "$Q"/rad/*.rad) rm -f "$1" && log "dropped $1 ($(df -h --output=avail "$Q" | tail -1 | tr -d ' ') free)";; *) log "drop: refusing $1 (not a container under $Q/rad)"; return 1;; esac; }

# ------------------------------------------------------------------------------------------------ flag arms (2026-12-05)
# merge_flags ARRAY EXTRAS... -> MERGED: ARRAY's flag/value pairs minus every flag EXTRAS names, then EXTRAS.
# (Every SERVE flag takes one value.)
merge_flags() {
  local -n mf_base=$1; shift
  local i f e skip
  MERGED=()
  for ((i = 0; i < ${#mf_base[@]}; i += 2)); do
    f=${mf_base[i]}; skip=0
    for e in "$@"; do [ "$e" = "$f" ] && skip=1; done
    [ $skip = 1 ] || MERGED+=("$f" "${mf_base[i+1]}")
  done
  MERGED+=("$@")
}
arm_env() {  # BASE ENVS -> ARMENV (prod: production's ML_ENV first; ENVS '-' or VAR=VAL+VAR=VAL)
  ARMENV=(); [ "$1" = prod ] && ARMENV=("${ML_ENV[@]}")
  local e; if [ "$2" != - ]; then IFS='+' read -r -a e <<<"$2"; ARMENV+=("${e[@]}"); fi
}
speed_summary() { $PY - "$1" <<'EOF'
import json, glob, sys, statistics as st, os
go = sys.argv[1]; cells = {}
for f in sorted(glob.glob(os.path.join(go, "speed-*-r*.json"))):
    try: x = json.load(open(f))
    except Exception: continue
    cells.setdefault((x["kind"], x["users"]), []).append(x)
for (k, u), xs in sorted(cells.items()):
    tps = [x["total_tps"] for x in xs]; ms = [x.get("ms_step") or 0 for x in xs]; ts = [x.get("tok_step_user") or 0 for x in xs]
    pa = [x.get("pos_accept") or {} for x in xs]
    pos = " ".join(f"{st.mean(float(p.get(str(i), 0)) for p in pa):.2f}" for i in range(3))
    print(f"  {os.path.basename(go)} {k:5s} u{u}: {st.mean(tps):7.1f} tok/s (n={len(xs)}: {' '.join(f'{t:.0f}' for t in tps)}), "
          f"ms/step {st.mean(ms):.2f}, tok/step/user {st.mean(ts):.3f}, accept {pos}")
EOF
}
step_speedx() {  # LABEL IMAGE BASE RAD ENVS REPEATS [FLAGS...]  -- story/code x 1/4/8 users at T 1, REPEATS times
  local label=$1 img=$2 base=$3 rad=$4 envs=$5 reps=$6; shift 6
  [ "$img" = - ] && img=$IMG
  local go=$SESS/$label served="q4m-$label"; mkdir -p "$go"
  [ -s "$rad" ] || { log "speedx $label: no $rad"; return 1; }
  arm_env "$base" "$envs"
  if [ "$base" = prod ]; then merge_flags SERVE "$@"; else MERGED=("$@"); fi
  log "speedx $label: $img $base $(basename "$rad") env [$envs] flags [$*] x$reps"
  printf '%s\n' "image $img" "env ${ARMENV[*]}" "flags ${MERGED[*]}" > "$go/config.txt"
  if [ "$base" = yaml ]; then  # radiance >= 2.0 (upstream v2.5.0) reads a YAML file only; FLAGS = that file, its model
    [ -s "${1:-}" ] || { log "speedx $label: no YAML ${1:-}"; return 1; }  # named q4m-LABEL on port $GPORT
    cp "$1" "$go/config.yaml"
    gpu_start "$img" "${ARMENV[@]}" -- --config "$1" || { log "speedx $label: docker run failed"; return 1; }
  else
  gpu_start "$img" "${ARMENV[@]}" -- --model "$rad" --served-model-name "$served" --host 127.0.0.1 --port "$GPORT" \
    "${MERGED[@]}" || { log "speedx $label: docker run failed"; return 1; }
  fi
  bg wait_health 1200 || { stop_gpu "$go/server.log"; log "speedx $label: the server did not come up"; return 1; }
  docker logs "$GNAME" 2>&1 | grep -iE "speculation|sampled drafts|xprefetch|expert prefetch|embedding|coupl|verify|draft.depth" | head -12 | cut -c1-220 > "$go/startup-lines.txt"
  $PY "$T0LOAD" "$GURL" "$served" 1 1.0 story 128 warmup >/dev/null 2>&1
  local r kind u
  for ((r = 1; r <= reps; r++)); do log "speedx $label r$r: load $(cut -d" " -f1-3 /proc/loadavg)"; for kind in story code; do for u in 1 4 8; do
    bg timeout -k 30 600 $PY "$T0LOAD" "$GURL" "$served" "$u" 1.0 "$kind" 1024 "$label-$kind-u$u-r$r" \
      > "$go/speed-$kind-u$u-r$r.json" 2>>"$go/speed-err.txt"
  done; done; done
  speed_summary "$go" | tee -a "$LOG"
  stop_gpu "$go/server.log"
}
step_timeline() {  # LABEL IMAGE RAD ENVS [FLAGS...]  -- the kernel timeline (32 steps after 400) over a 1-user story run
  local label=$1 img=$2 rad=$3 envs=$4; shift 4
  [ "$img" = - ] && img=$IMG
  local go=$SESS/$label served="q4m-$label"; mkdir -p "$go/tl"
  [ -s "$rad" ] || { log "timeline $label: no $rad"; return 1; }
  arm_env prod "$envs"; ARMENV+=("RADIANCE_TIMELINE=32,400" "RADIANCE_TIMELINE_DIR=$go/tl")
  merge_flags SERVE "$@"
  log "timeline $label: $img $(basename "$rad") env [$envs] flags [$*]"
  gpu_start "$img" "${ARMENV[@]}" -- --model "$rad" --served-model-name "$served" --host 127.0.0.1 --port "$GPORT" \
    "${MERGED[@]}" || { log "timeline $label: docker run failed"; return 1; }
  bg wait_health 1200 || { stop_gpu "$go/server.log"; log "timeline $label: the server did not come up"; return 1; }
  local kind; for kind in story code; do
    bg timeout -k 30 600 $PY "$T0LOAD" "$GURL" "$served" 1 1.0 "$kind" 1024 "$label-$kind" > "$go/speed-$kind-u1-r1.json" 2>>"$go/speed-err.txt"
  done
  sleep 5; speed_summary "$go" | tee -a "$LOG"
  log "timeline $label: $(find "$go/tl" -type f | wc -l) files, $(du -sh "$go/tl" | cut -f1)"
  stop_gpu "$go/server.log"
}
step_selftest() {  # LABEL IMAGE CASES  -- r4d_selftest --case for each of CASES (comma list) on the cards
  local label=$1 img=$2 cases=$3 c; local go=$SESS/$label; mkdir -p "$go"
  local dev=(--device /dev/kfd) bus cs
  for bus in 0000:4b:00.0 0000:4e:00.0; do
    dev+=(--device "$(readlink -f /dev/dri/by-path/pci-$bus-render)" --device "$(readlink -f /dev/dri/by-path/pci-$bus-card)")
  done
  IFS=',' read -r -a cs <<<"$cases"
  for c in "${cs[@]}"; do
    echo "=== $c" >> "$go/selftest.out"
    bg timeout -k 30 900 docker run --rm --name "$GNAME-st" --init --user "$(id -u):$(id -g)" \
      --group-add "$(getent group render | cut -d: -f3)" --group-add "$(getent group video | cut -d: -f3)" \
      "${dev[@]}" --security-opt seccomp=unconfined --ulimit memlock=-1 -e RADIANCE_HOME=/build/radiance_home \
      --entrypoint /build/bin/r4d_selftest "$img" /build/radiance_home/kernels/libr4d.so --case "$c" >> "$go/selftest.out" 2>&1
    log "selftest $c: rc $?, $(sed -n "/^=== $c\$/,\$p" "$go/selftest.out" | grep -cE '^  ok') ok, $(sed -n "/^=== $c\$/,\$p" "$go/selftest.out" | grep -cE '^  FAIL') FAIL"
  done
  grep -E '^  FAIL' "$go/selftest.out" | head -12 | cut -c1-200 | tee -a "$LOG"
  docker rm -f "$GNAME-st" >/dev/null 2>&1; return 0
}

# ------------------------------------------------------------------------------------------------ session
released=0
release() {
  [ $released = 1 ] && return; released=1
  [ -n "$CHILD" ] && kill "$CHILD" 2>/dev/null
  pkill -f "drive.py --url $GURL" 2>/dev/null
  docker ps -a --format '{{.Names}}' | grep -qx "$GNAME" && stop_gpu "$SESS/last-$GNAME.log"
  rm -f "$HOLD"; rmdir "$FLAG" 2>/dev/null
  log "hold lifted; waiting for production on :8088"
  local up=NOT-UP i; for i in $(seq 1 180); do curl -sf -m 3 localhost:8088/health >/dev/null && { up=UP; break; }; sleep 5; done
  log "production $up: $(docker ps --format '{{.Image}}' -f name=^radiance-model$)"
  log "SESSION-FINISHED"
}

run() {
  touch "$QUEUE"
  docker image inspect "$IMG" >/dev/null 2>&1 || { log "no image $IMG"; exit 1; }
  docker ps --format '{{.Names}}' | grep -qE '^(radiance-ab|refengine-ab|q4m-test|q4m-tier2|q4m-bf16speed)$' && { log "REFUSING: a test container is up"; exit 3; }
  mkdir -p "$FLAG"; touch "$HOLD"
  setsid nohup bash -c "while [ \$(date +%s) -lt $DEADLINE ]; do [ -e '$HOLD' ] || exit 0; sleep 60; done
    if [ -e '$HOLD' ]; then rm -f '$HOLD'; rmdir '$FLAG' 2>/dev/null; echo \"[\$(date '+%F %T')] safety timer: removed $HOLD\" >> '$LOG'; fi" \
    > /dev/null 2>&1 < /dev/null & disown
  trap release EXIT; trap 'exit 130' INT TERM HUP
  log "START (hold $HOLD, deadline $(date -d @"$DEADLINE" '+%F %T'))"
  if docker ps --format '{{.Names}}' | grep -qx radiance-model; then bg docker stop -t 60 radiance-model >/dev/null 2>&1; sleep 5; fi
  log "production stopped; RAM $(free -g | awk '/^Mem/{print $3" GB used, "$7" GB available"}'), disk $(df -h --output=avail "$Q" | tail -1 | tr -d ' ') free"
  local i=0 line
  while :; do
    [ "$(date +%s)" -ge "$DEADLINE" ] && { log "deadline reached"; break; }
    line=$(sed -n "$((i + 1))p" "$QUEUE")
    if [ -z "$line" ]; then sleep 20; continue; fi
    i=$((i + 1))
    case "$line" in \#*) continue ;; esac
    read -r -a A <<<"$line"
    log ">>> [$i] $line"
    case "${A[0]}" in
      END) log "END"; break ;;
      kl) step_kl "${A[@]:1}" || log "step failed: $line" ;;
      calib-record) step_calib_record "${A[@]:1}" || log "step failed: $line" ;;
      gates) step_gates "${A[@]:1}" || log "step failed: $line" ;;
      gatesy) step_gatesy "${A[@]:1}" || log "step failed: $line" ;;
      kly) step_kly "${A[@]:1}" || log "step failed: $line" ;;
      smoke-speed) step_smoke_speed "${A[@]:1}" || log "step failed: $line" ;;
      speedx) step_speedx "${A[@]:1}" || log "step failed: $line" ;;
      timeline) step_timeline "${A[@]:1}" || log "step failed: $line" ;;
      selftest) step_selftest "${A[@]:1}" || log "step failed: $line" ;;
      launcher) step_launcher "${A[@]:1}" || log "step failed: $line" ;;
      wait-file) step_wait_file "${A[@]:1}" || log "step failed: $line" ;;
      drop) step_drop "${A[@]:1}" || log "step failed: $line" ;;
      sleep) sleep "${A[1]}" ;;
      note) log "NOTE: ${line#note }" ;;
      *) log "unknown step: $line" ;;
    esac
  done
}

case "${1:-}" in run) run ;; *) sed -n '2,25p' "$0"; exit 2 ;; esac
