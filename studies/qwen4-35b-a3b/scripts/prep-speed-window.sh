#!/usr/bin/env bash
# prep-speed-window.sh -- 2026-12-05: CPU side of the speed window.
#   1. waits for build-chain.sh's up25-build image, then converts Qwen4 with upstream's converter (convert-up25.sh;
#      plan first);
#   2. waits for CHAIN-DONE with all four images OK (q4m2-build, q4m2, up25-build, up25);
#   3. writes logs/speed-window.READY and starts window-gpu.sh on logs/session.queue.speed-window, which waits for the
#      shared GPU token (a peer session hands it over when messaged), then runs the window.
# If something fails, nothing starts on the GPUs. Log: logs/prep-speed-window.log
set -uo pipefail
export PATH="$PATH:/snap/bin"
Q=$ML_WORK; L=$Q/logs/prep-speed-window.log; C=$Q/logs/build-chain.log
log() { echo "[$(date '+%F %T')] $*" >> "$L"; }
log "start"
until grep -qE "OK up25-build|CHAIN-DONE" "$C" 2>/dev/null; do sleep 30; done
if grep -q "OK up25-build" "$C"; then
  PLAN=1 "$Q/scripts/convert-up25.sh" >> "$L" 2>&1 && log "up25 plan ok" || { log "up25 plan FAILED (logs/convert.plan-up25-w4rtn.log)"; }
  "$Q/scripts/convert-up25.sh" >> "$L" 2>&1 && log "up25-w4rtn converted" || log "up25-w4rtn conversion FAILED (logs/convert.up25-w4rtn.log)"
else log "up25-build never built: no upstream container"; fi
until grep -q "CHAIN-DONE" "$C" 2>/dev/null; do sleep 30; done
ok=1; for t in q4m2-build q4m2 up25-build up25; do grep -q "OK $t\$" "$C" || { log "image $t missing"; ok=0; }; done
up=1; [ -s "$Q/rad/up25-w4rtn/up25-w4rtn.rad" ] || up=0
if ! grep -q "OK q4m2\$" "$C" || ! grep -q "OK q4m2-build\$" "$C"; then
  log "the port images are missing: window NOT armed"; exit 1; fi
if [ $ok = 0 ] || [ $up = 0 ]; then
  log "upstream not ready (images ok=$ok, container=$up): dropping the u* arms from the queue"
  grep -v "radiance-mainlobe:up25 " "$Q/logs/session.queue.speed-window" > "$Q/logs/session.queue.speed-window.tmp" \
    && mv "$Q/logs/session.queue.speed-window.tmp" "$Q/logs/session.queue.speed-window"
fi
date > "$Q/logs/speed-window.READY"
log "READY; starting window-gpu.sh (waits for the GPU token)"
setsid nohup "$Q/scripts/window-gpu.sh" "$Q/logs/session.queue.speed-window" > /dev/null 2>&1 < /dev/null & disown
log "armed"
