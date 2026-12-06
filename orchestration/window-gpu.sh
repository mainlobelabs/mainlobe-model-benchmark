#!/usr/bin/env bash
# window-gpu.sh QUEUEFILE -- 2026-12-05: run a session.sh window under the shared GPU turn token agreed with the
# a peer session ($ML_GATEWAY/.radiance-maintenance/gpu-owner; a file in that directory also keeps production
# down). Waits until there is no token, takes it atomically (set -C), swaps QUEUEFILE in as logs/session.queue (the
# previous queue is kept beside it), runs scripts/session.sh run, and drops the token as soon as session.log shows a new
# "hold lifted" (the cards are free then; session.sh's 15-minute :8088 poll touches no GPU).
# Detached: setsid nohup scripts/window-gpu.sh logs/session.queue.<name> > /dev/null 2>&1 < /dev/null & disown
set -uo pipefail
export PATH="$PATH:/snap/bin"
Q=$ML_WORK; D=$ML_GATEWAY/.radiance-maintenance; TOKEN=$D/gpu-owner
QF=${1:?queue file}; L=$Q/logs/window-gpu.log; S=$Q/notes/session/session.log
NAME="qwen4-35b-a3b window $(basename "$QF") $(date '+%F %T')"
log() { echo "[$(date '+%F %T')] $*" >> "$L"; }
lifted() { local n; n=$(grep -c "hold lifted" "$S" 2>/dev/null); echo "${n:-0}"; }
[ -s "$QF" ] || { log "no queue $QF"; exit 1; }
mkdir -p "$D"
log "waiting for the GPU token (now: $(cat "$TOKEN" 2>/dev/null || echo none))"
until ( set -C; echo "$NAME" > "$TOKEN" ) 2>/dev/null; do sleep 20; done
log "token taken: $NAME"
n0=$(lifted)
[ -e "$Q/logs/session.queue" ] && cp "$Q/logs/session.queue" "$Q/logs/session.queue.prev-$(date +%Y%m%d-%H%M%S)"
cp "$QF" "$Q/logs/session.queue"
cd "$Q" || exit 1
scripts/session.sh run > "$Q/logs/session-$(basename "$QF").out" 2>&1 &
spid=$!
log "session.sh started (pid $spid), queue $(wc -l < "$Q/logs/session.queue") lines"
while kill -0 "$spid" 2>/dev/null && [ "$(lifted)" -le "$n0" ]; do sleep 15; done
if grep -qF "$NAME" "$TOKEN" 2>/dev/null; then rm -f "$TOKEN"; log "token released ($( [ "$(lifted)" -gt "$n0" ] && echo 'hold lifted' || echo 'session ended'))"; fi
# session.sh's own `rmdir` fails while the token is still inside; the launcher waits while the folder EXISTS (even empty),
# so remove it here if nothing else is left in it (2026-12-05: production sat waiting 14:39-14:40 for want of this).
rmdir "$D" 2>/dev/null && log "maintenance folder removed (production may start)"
wait "$spid"; log "session.sh exited rc $?"
