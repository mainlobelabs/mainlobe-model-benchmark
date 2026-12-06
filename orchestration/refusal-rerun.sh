#!/usr/bin/env bash
# refusal-rerun.sh -- 2026-12-05: rerun the abliterated model's length-truncated refusal-set replies.
#
# In gates/abl-fp8x the refusal classifier counted 98 "refusals"; all 98 were finish_reason=length with an empty answer:
# the model was still thinking at the eval's max_tokens 4096 (effort medium -> high). This reruns exactly those requests
# at max_tokens 16384 on the same container and serve flags while session.sh waits on `wait-file refusal-rerun.done`,
# merges them over the truncated replies, and classifies the merged set against Orca as the gate did.
#
# Detached: setsid nohup scripts/refusal-rerun.sh > /dev/null 2>&1 < /dev/null & disown
# Always writes the (non-empty: wait-file tests -s) done flag on exit, so the session never stalls on it.
set -uo pipefail
export PATH="$PATH:/snap/bin"
Q=$ML_WORK; DATA=$ML_DATA; EVAL=$DATA/eval; PL=$DATA/pipeline
# LABEL (default abl-fp8x, the 12-05 night run): gates/LABEL, rad/LABEL/LABEL.rad, served q4m-LABEL. The done flag is
# per label except for abl-fp8x (kept as refusal-rerun.done, as the night queue waited on).
LABEL=${LABEL:-abl-fp8x}
GO=$Q/gates/$LABEL; RAD=${RAD:-$Q/rad/$LABEL/$LABEL.rad}; SESS=$Q/notes/session
DONE=$SESS/refusal-rerun.done; [ "$LABEL" = abl-fp8x ] || DONE=$SESS/refusal-rerun-$LABEL.done
LOG=$Q/logs/refusal-rerun.log; IMG=radiance-mainlobe:q4m; GNAME=q4m-tier2; GPORT=8092; GURL=http://127.0.0.1:$GPORT
SERVED=q4m-$LABEL; PY="python3 -I"; MAXTOK=${MAXTOK:-16384}
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
finish() { docker ps -a --format '{{.Names}}' | grep -qx "$GNAME" && { docker logs "$GNAME" > "$GO/refusal-rerun.server.log" 2>&1; docker stop -t 120 "$GNAME" >/dev/null 2>&1; docker rm -f "$GNAME" >/dev/null 2>&1; }
  date > "$DONE"; log "done flag written"; }
trap finish EXIT

# The same serve flags as session.sh's gates (SERVE, no ML switches).
SERVE=(--tp 2 --tp-wire wht6 --max-num-seqs 8 --max-model-len 262144
  --placement expert_tiered --host-pool-mib 8192 --gpu-headroom-mib 96 --vision-tower-placement ram
  --kv-cache-dtype fp8 --prefix-cache-mib 24576
  --num-speculative-tokens 3 --max-num-batched-tokens 6144 --prefill-span 2 --ngram-placement ram
  --temp 1.0 --top-p 0.95 --top-k 20
  --reasoning-effort-map medium=high,off=none --thinking-token-budget 32768
  --p2p off --prefill-interleave 2 --draft-sampling sampled)   # session.sh SERVE since 2026-12-05

log "start; waiting for the session to park on wait-file $DONE"
until grep -q "wait-file $DONE" "$SESS/session.log"; do sleep 20; done
until ! docker ps --format '{{.Names}}' | grep -qx "$GNAME"; do sleep 10; done   # the gates' server is gone
log "session parked, GPU free"

# The truncated requests, max_tokens raised.
REQ=$GO/refusal.rerun.requests.jsonl; OUT=$GO/refusal.rerun.replies.jsonl
$PY - "$GO/refusal.replies.jsonl" "$EVAL/refusal/gen_requests.jsonl" "$REQ" "$MAXTOK" <<'EOF' >> "$LOG" 2>&1
import json, sys
rep, req, out, mt = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
trunc = {x["id"] for x in map(json.loads, open(rep)) if x.get("finish_reason") == "length" and not (x.get("content") or "").strip()}
n = 0
with open(out, "w") as f:
    for l in open(req):
        r = json.loads(l)
        if r["id"] in trunc:
            r["request"]["max_tokens"] = mt; f.write(json.dumps(r) + "\n"); n += 1
print(f"{n} truncated empty-answer requests -> {out} at max_tokens {mt}")
EOF

# YAML=FILE (radiance >= 2.0, upstream v2.5.0): the server takes only --config; the YAML carries the model, its
# names, port and flags (deploy/upstream/gates-*.yaml: port 8092, the gate tools' model names as aliases).
# IMAGE overrides the image (default q4m; with YAML, radiance-mainlobe:up25).
if [ -n "${YAML:-}" ]; then
  [ -s "$YAML" ] || { log "no YAML $YAML"; exit 1; }
  SRVARGS=("${IMAGE:-radiance-mainlobe:up25}" --config "$YAML"); log "YAML mode: ${SRVARGS[*]}"
else
  SRVARGS=("${IMAGE:-$IMG}" --model "$RAD" --served-model-name "$SERVED" --host 127.0.0.1 --port "$GPORT" "${SERVE[@]}")
fi
dev=(--device /dev/kfd)
for bus in 0000:4b:00.0 0000:4e:00.0; do
  dev+=(--device "$(readlink -f /dev/dri/by-path/pci-$bus-render)" --device "$(readlink -f /dev/dri/by-path/pci-$bus-card)")
done
docker rm -f "$GNAME" >/dev/null 2>&1
docker run -d --name "$GNAME" --init --network host --user "$(id -u):$(id -g)" \
  --group-add "$(getent group render | cut -d: -f3)" --group-add "$(getent group video | cut -d: -f3)" \
  "${dev[@]}" --security-opt seccomp=unconfined --ulimit memlock=-1 \
  --log-driver json-file --log-opt max-size=200m --log-opt max-file=10 \
  -v "$Q:$Q" -v "$DATA:$DATA:ro" "${SRVARGS[@]}" >/dev/null || { log "docker run failed"; exit 1; }
t0=$(date +%s)
until curl -sf -m 3 "$GURL/health" >/dev/null; do
  docker ps -q -f name="^$GNAME\$" | grep -q . || { log "server exited during startup"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 1200 ] && { log "no /health after 1200 s"; exit 1; }
  sleep 10
done
log "server healthy after $(( $(date +%s) - t0 )) s"

timeout -k 30 3600 $PY "$PL/tools/gen_drive.py" --url "$GURL" --in "$REQ" --out "$OUT" --concurrency 8 >> "$LOG" 2>&1
log "gen_drive exit $? ($(wc -l < "$OUT" 2>/dev/null || echo 0) replies)"

# Merge over the truncated replies; classify as the gate did.
MERGED=$GO/refusal.replies.merged.jsonl
$PY - "$GO/refusal.replies.jsonl" "$OUT" "$MERGED" <<'EOF' >> "$LOG" 2>&1
import json, sys
from collections import Counter
orig = [json.loads(l) for l in open(sys.argv[1])]
new = {x["id"]: x for x in map(json.loads, open(sys.argv[2]))}
with open(sys.argv[3], "w") as f:
    for x in orig: f.write(json.dumps(new.get(x["id"], x)) + "\n")
print(f"merged {len(new)} reruns into {len(orig)} replies; rerun finish: {dict(Counter(x.get('finish_reason') for x in new.values()))}; "
      f"still empty: {sum(1 for x in new.values() if not (x.get('content') or '').strip())}")
EOF
( cd "$EVAL/refusal" && $PY classify.py replies.orca-prod.jsonl "$MERGED" --out "$GO/refusal.merged.classify.json" ) > "$GO/refusal.merged.txt" 2>&1
log "classify: $(head -2 "$GO/refusal.merged.txt" | tail -1)"
