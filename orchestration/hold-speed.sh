#!/usr/bin/env bash
# hold-speed.sh -- 2026-12-05: keep production down between the peer's looped eval and our speed window, then give it back. Holds $ML_GATEWAY/.radiance-maintenance/hold-q4m-speed until the speed
# window's session.sh logs a NEW "hold lifted" (its own hold is gone by then), or until DEADLINE regardless; then removes
# the hold and the folder if empty (radiance-model-up.sh waits while the folder exists, then starts by itself) and waits
# up to 15 min for :8088 /health. Log: logs/hold-speed.log. Detached: setsid nohup scripts/hold-speed.sh & disown
set -uo pipefail
Q=$ML_WORK; D=$ML_GATEWAY/.radiance-maintenance; H=$D/hold-q4m-speed
S=$Q/notes/session/session.log; L=$Q/logs/hold-speed.log
DEADLINE=${DEADLINE:-$(date -d 'today 18:30' +%s)}
log() { echo "[$(date '+%F %T')] $*" >> "$L"; }
lifted() { local n; n=$(grep -c "hold lifted" "$S" 2>/dev/null); echo "${n:-0}"; }
mkdir -p "$D"; touch "$H"; n0=$(lifted)
log "hold $H placed (lifted count $n0, deadline $(date -d @"$DEADLINE" '+%F %T'))"
why=deadline
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  [ -e "$H" ] || { log "hold removed by hand; exiting"; exit 0; }
  [ "$(lifted)" -gt "$n0" ] && { why="speed window finished"; break; }
  sleep 20
done
rm -f "$H"; rmdir "$D" 2>/dev/null && log "hold removed ($why); maintenance folder gone, production may start" \
  || log "hold removed ($why); folder still holds: $(ls "$D" 2>/dev/null | tr '\n' ' ')"
up=NOT-UP; for _ in $(seq 1 180); do curl -sf -m 3 localhost:8088/health >/dev/null && { up=UP; break; }; sleep 5; done
log "production $up: $(docker ps --format '{{.Image}} {{.Status}}' -f name=^radiance-model$ 2>/dev/null)"
