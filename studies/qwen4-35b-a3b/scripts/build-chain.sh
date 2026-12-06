#!/bin/sh
# build-chain.sh -- 2026-12-05: the images for the next Qwen4 window, one after another on the capped builder.
#   q4m2-build / q4m2   qwen4moe/port @ 2a9301fe (RADIANCE_ML_DRAFT_DENSE + gqa8 bs4 selftests); r4d_selftest is in -build
#   up25-build / up25   upstream radiance v2.5.0 (e96d7d3f) for the fork-vs-upstream A/B (ffmpeg fetch retried once)
# Log: logs/build-chain.log, one log per image: logs/build-<tag>.log
cd "$ML_REPO" || exit 1
L=$ML_WORK/logs
b() {  # REV TAG [STAGE]
  echo "[$(date '+%F %T')] start $2 from $1${3:+ (stage $3)}" >> "$L/build-chain.log"
  if mainlobe/build-image.sh -r "$1" -T "$2" ${3:+--target $3} > "$L/build-$2.log" 2>&1; then
    echo "[$(date '+%F %T')] OK $2" >> "$L/build-chain.log"
  else echo "[$(date '+%F %T')] FAILED $2 (see build-$2.log)" >> "$L/build-chain.log"; return 1; fi
}
b qwen4moe/port q4m2-build build && b qwen4moe/port q4m2
b v2.5.0 up25-build build || { sleep 60; b v2.5.0 up25-build build; } && b v2.5.0 up25
echo "[$(date '+%F %T')] CHAIN-DONE" >> "$L/build-chain.log"
