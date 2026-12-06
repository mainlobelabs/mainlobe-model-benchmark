#!/usr/bin/env bash
# abl-w5-chain.sh -- 2026-12-05:
#   1. abl-w5gptq = the abliterated checkpoint (OpenUncensored @15ce532f) through the 5-bit GPTQ recipe on the stock
#      model's Grams (as abl-w4gptq was), CPU only;
#   2. on success: refusal-rerun.sh (LABEL=abl-w5gptq, waits for the session to park) and window-gpu.sh on
#      logs/session.queue.abl-w5-gates (takes the GPU token, holds production down, gives it back at the end).
# Nothing reaches the GPUs if the conversion fails. Log: logs/abl-w5-chain.log
set -uo pipefail
export PATH="$PATH:/snap/bin"
Q=$ML_WORK; L=$Q/logs/abl-w5-chain.log
log() { echo "[$(date '+%F %T')] $*" >> "$L"; }
log "start: convert abl-w5gptq"
if SRC=$Q/hf-abl-openuncensored TAG=abl CALIB=$Q/grams/q4m-w4rtn "$Q/scripts/convert.sh" w5gptq >> "$L" 2>&1 \
   && [ -s "$Q/rad/abl-w5gptq/abl-w5gptq.rad" ]; then
  log "abl-w5gptq built ($(du -h "$Q/rad/abl-w5gptq/abl-w5gptq.rad" | cut -f1)); starting the refusal rerun waiter and the gates window"
  LABEL=abl-w5gptq setsid nohup "$Q/scripts/refusal-rerun.sh" > /dev/null 2>&1 < /dev/null & disown
  setsid nohup "$Q/scripts/window-gpu.sh" "$Q/logs/session.queue.abl-w5-gates" > /dev/null 2>&1 < /dev/null & disown
  log "armed"
else
  log "abl-w5gptq conversion FAILED: window NOT started (see logs/convert.log)"
fi
