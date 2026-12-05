#!/usr/bin/env bash
# window.sh -- Qwen4-35B-A3B test window on the two R9700s. TAKES PRODUCTION DOWN: run only on owner go-ahead.
#
#   scripts/window.sh --plan          print what would run; nothing changes
#   scripts/window.sh                 the window: arms in $ARMS (default "fp8x-plain fp8x-ml")
#
# Same mechanics as $ML_RESULTS/*-window.sh: the maintenance flag + a hold file make the
# production launcher wait, `docker stop radiance-model`, then the test container on :8092; on exit (normal, error,
# Ctrl-C, or the watchdog) the test container is removed, the hold lifted, and production waited for on :8088.
#
# Arms (each: start, wait for /health, smoke checks, speed cells, stop):
#   fp8x-plain   q4m-fp8x.rad, no MAINLOBE switches (the most generic paths: bring-up)
#   fp8x-ml      q4m-fp8x.rad with production's MAINLOBE switches (radiance-model-up.sh MLENV)
#   w4rtn-plain  q4m-w4rtn.rad, no switches
#   w4rtn-ml     q4m-w4rtn.rad with production's switches
# Env: ARMS, IMG (radiance-mainlobe:q4m), MAXDOWN (seconds, default 4500), KV (fp8 | bf16, default fp8), SPEED (1|0).
set -uo pipefail
export PATH="$PATH:/snap/bin"
Q=$ML_WORK
IMG="${IMG:-radiance-mainlobe:q4m}"
ARMS="${ARMS:-fp8x-plain fp8x-ml}"
MAXDOWN="${MAXDOWN:-4500}"
KV="${KV:-fp8}"
SPEED="${SPEED:-1}"
GW=$ML_GATEWAY; FLAG=$GW/.radiance-maintenance; HOLD=$FLAG/hold-q4m
GNAME=q4m-test; GPORT=8092; GURL=http://127.0.0.1:$GPORT; SERVED=qwen4-35b-a3b
RUN=$Q/notes/window-$(date +%Y%m%d-%H%M); LOG=$RUN/window.log
T0LOAD=$ML_HARNESS/runner/t0load.py
PLAN=0; T_DOWN=; WD=; CHILD=

ML_ENV=(RADIANCE_ML_HIST_MASK=1 RADIANCE_DRAFT_SELECT=1 RADIANCE_VERIFY_FAST=1 "RADIANCE_TUNE=sample_topk:sel=1"
        RADIANCE_MOE_FUSED=1 RADIANCE_HC_AUTO=1 RADIANCE_HC_LATE_NORM=1 RADIANCE_AR_ONEREAD=1
        RADIANCE_MOE_PROT=1 RADIANCE_MOE_PERSIST=2)
# Production's serve flags (radiance-model-up.sh, 2026-12) with this model's changes. Effort: this template takes
# xhigh|high|low|off and defaults to high. No --reasoning-effort default: the server applies it even when a request
# only says enable_thinking=false, and this template raises on false+high. medium=high maps what OpenAI-style
# clients send; off=none turns thinking off (the server's enable_thinking=true + off would raise). KV per $KV
# (fp8_v4/k6_v4 have no gqa-8 rows).
FLAGS=(--tp 2 --tp-wire wht6 --max-num-seqs 8 --max-model-len 262144
  --placement expert_tiered --host-pool-mib 8192 --gpu-headroom-mib 96 --vision-tower-placement ram
  --kv-cache-dtype "$KV" --prefix-cache-mib 24576
  --num-speculative-tokens 3 --max-num-batched-tokens 6144 --prefill-span 2
  --ngram-placement ram
  --temp 1.0 --top-p 0.95 --top-k 20
  --reasoning-effort-map medium=high,off=none --thinking-token-budget 32768
  --p2p off --prefill-interleave 2)

log() { local m="[$(date '+%F %T')] $*"; if [ "$PLAN" = 1 ]; then echo "$m"; else echo "$m" | tee -a "$LOG"; fi; }
bg() { "$@" & CHILD=$!; wait "$CHILD"; local rc=$?; CHILD=; return $rc; }
over_budget() { [ -n "$T_DOWN" ] && [ $(( $(date +%s) - T_DOWN )) -gt "$MAXDOWN" ]; }

gpu_dev() {
  DEV=(--device /dev/kfd)
  for bus in 0000:4b:00.0 0000:4e:00.0; do
    DEV+=(--device "$(readlink -f /dev/dri/by-path/pci-$bus-render)" --device "$(readlink -f /dev/dri/by-path/pci-$bus-card)")
  done
}

wait_health() {  # $1 = timeout s
  local t0; t0=$(date +%s)
  until curl -sf -m 3 "$GURL/health" >/dev/null; do
    docker ps -q -f name="^$GNAME\$" | grep -q . || { log "$GNAME exited during startup"; return 1; }
    [ $(( $(date +%s) - t0 )) -gt "$1" ] && { log "no /health after $1 s"; return 1; }
    sleep 10
  done
  log "$GNAME healthy after $(( $(date +%s) - t0 )) s"
}

stop_test() {  # $1 = arm dir
  docker ps -a --format '{{.Names}}' | grep -qx "$GNAME" || return 0
  docker logs "$GNAME" > "$1/server.log" 2>&1
  docker stop -t 60 "$GNAME" >/dev/null 2>&1; docker rm -f "$GNAME" >/dev/null 2>&1
}

arm() {  # NAME
  local name=$1 var=${1%%-*} mode=${1#*-} O=$RUN/$1
  local rad=$Q/rad/q4m-$var/q4m-$var.rad envs=()
  [ "$mode" = ml ] && envs=("${ML_ENV[@]}")
  log "ARM $name: $IMG $(basename "$rad") ${envs[*]:-(no switches)}"
  [ "$PLAN" = 1 ] && { log "  flags: ${FLAGS[*]}"; return 0; }
  over_budget && { log "ARM $name skipped: down longer than $MAXDOWN s"; return 1; }
  [ -s "$rad" ] || { log "ARM $name skipped: no $rad"; return 1; }
  mkdir -p "$O"; printf '%s\n' "$IMG" "$rad" "${envs[*]:-}" "${FLAGS[*]}" > "$O/flags.txt"
  local e=(); for x in "${envs[@]}"; do e+=(-e "$x"); done
  gpu_dev
  docker run -d --name "$GNAME" --init --network host --user "$(id -u):$(id -g)" \
    --group-add "$(getent group render | cut -d: -f3)" --group-add "$(getent group video | cut -d: -f3)" \
    "${DEV[@]}" --security-opt seccomp=unconfined --ulimit memlock=-1 "${e[@]}" \
    -v "$(dirname "$rad"):/models:ro" "$IMG" \
    --model "/models/$(basename "$rad")" --served-model-name "$SERVED" --host 127.0.0.1 --port "$GPORT" \
    "${FLAGS[@]}" > "$O/docker-run.txt" 2>&1 || { log "ARM $name: docker run failed: $(tail -2 "$O/docker-run.txt")"; return 1; }
  if ! bg wait_health 1200; then stop_test "$O"; log "ARM $name: did not come up; tail:"; tail -25 "$O/server.log" | tee -a "$LOG"; return 1; fi
  docker logs "$GNAME" 2>&1 | grep -E 'RADIANCE_|MAINLOBE|routed|expert|kv cache|placement|refus|fallback|resident|VRAM|speculation' | head -60 > "$O/startup-notes.txt"
  rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'Used' > "$O/vram.txt"
  log "ARM $name: smoke"
  python3 -I "$Q/scripts/smoke.py" "$GURL" "$SERVED" "$O" 2>&1 | tee -a "$LOG"
  if [ "$SPEED" = 1 ] && [ -f "$T0LOAD" ]; then
    local kind u
    for kind in story code; do for u in 1 4 8; do
      over_budget && break 2
      timeout -k 30 600 python3 -I "$T0LOAD" "$GURL" "$SERVED" "$u" 1.0 "$kind" 1024 "$name-$kind-u$u" \
        > "$O/speed-$kind-u$u.json" 2>>"$O/speed-err.txt"
      log "ARM $name speed $kind u$u: $(head -c 300 "$O/speed-$kind-u$u.json")"
    done; done
  fi
  stop_test "$O"
  log "ARM $name done"
}

finished=0
finish() {
  [ $finished = 1 ] && return; finished=1
  [ -n "$CHILD" ] && kill "$CHILD" 2>/dev/null
  [ -n "$WD" ] && kill "$WD" 2>/dev/null
  stop_test "$RUN/last"
  rm -f "$HOLD"; rmdir "$FLAG" 2>/dev/null
  log "hold lifted; waiting for production on :8088"
  local up=NOT-UP i; for i in $(seq 1 180); do curl -sf -m 3 localhost:8088/health >/dev/null && { up=UP; break; }; sleep 5; done
  log "production $up: $(docker ps --format '{{.Image}}' -f name=^radiance-model$) ($(( $(date +%s) - ${T_DOWN:-$(date +%s)} )) s down)"
  log "Q4M-WINDOW-FINISHED"
}

main() {
  case "${1:-}" in --plan) PLAN=1 ;; "") ;; *) sed -n '2,18p' "$0"; return 2 ;; esac
  if [ "$PLAN" = 1 ]; then
    log "PLAN (nothing runs): arms $ARMS; image $IMG; KV $KV; max down $MAXDOWN s; hold $HOLD"
  else
    mkdir -p "$RUN/last"; log "START arms: $ARMS"
    docker image inspect "$IMG" >/dev/null 2>&1 || { log "no image $IMG; nothing changed"; return 1; }
    local busy; busy=$(docker ps --format '{{.Names}}' | grep -E '^(radiance-ab|refengine-ab|mainlobe-(speed|tier2|.*-job)|q4m-test)$' || true)
    [ -n "$busy" ] && { log "REFUSING: GPU containers up: $busy; nothing changed"; return 3; }
    ls "$FLAG"/hold-* >/dev/null 2>&1 && { log "REFUSING: another hold exists: $(ls "$FLAG"/hold-*); nothing changed"; return 3; }
    log "RAM $(free -g | awk '/^Mem/{print $3" GB used, "$7" GB available"}')"
    trap finish EXIT; trap 'exit 130' INT TERM HUP
    mkdir -p "$FLAG"; touch "$HOLD"
    bg docker stop -t 60 radiance-model >/dev/null 2>&1; sleep 5
    T_DOWN=$(date +%s); log "production stopped"
    ( trap 'kill $S 2>/dev/null; exit 0' TERM; sleep $(( MAXDOWN + 600 )) & S=$!; wait $S
      echo "[$(date '+%F %T')] watchdog: ending the window" >> "$LOG"; kill -TERM $$ 2>/dev/null ) & WD=$!
  fi
  local a; for a in $ARMS; do arm "$a"; done
  log "window done"
}

main "$@"; exit
