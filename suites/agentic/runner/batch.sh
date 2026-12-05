#!/usr/bin/env bash
# batch.sh <label> <base-url> <runs> [tasks...]: sequential runs, one JSON summary line each in runs/<label>.summary.jsonl
label=$1; base=$2; runs=$3; shift 3; tasks=("${@:-ledger sheet}")
AB=${AB_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; mkdir -p "$AB/runs"
[ $# -eq 0 ] && tasks=(ledger sheet)
for n in $(seq 1 "$runs"); do for t in "${tasks[@]}"; do
  "$AB/runner/run.sh" "$label" "$t" "$n" "$base" | tail -1 | tee -a "$AB/runs/$label.summary.jsonl"
done; done
echo BATCH-DONE
