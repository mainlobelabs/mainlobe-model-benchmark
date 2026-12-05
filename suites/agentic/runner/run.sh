#!/usr/bin/env bash
# One agentic A/B run: headless Claude Code (--bare: no hooks, CLAUDE.md, plugins or MCP) driving a local model
# through its Anthropic /v1/messages API, inside a throwaway container. Then the hidden tests grade the result.
#   run.sh <label> <task> <run-number> [base-url]      e.g. run.sh orca ledger 1 http://127.0.0.1:8088
# Results: $ML_HARNESS/runs/<label>-<task>-<n>/ : work/ (the agent's files), transcript.jsonl, grade.txt, meta.json
set -uo pipefail
label=$1; task=$2; n=$3; base=${4:-http://127.0.0.1:8088}
AB=${AB_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # suites/agentic (runner/, tasks/, runs/)
T=$AB/tasks/$task
R=$AB/runs/$label-$task-$n
[ -d "$T/starter" ] || { echo "no task $task"; exit 1; }
rm -rf "$R"; mkdir -p "$R/work" "$R/home"
cp -r "$T/starter/." "$R/work/"
prompt=$(cat "$R/work/PROMPT.txt"); rm -f "$R/work/PROMPT.txt"
CLAUDE_BIN=$(readlink -f "$HOME/.local/bin/claude")
start=$(date +%s)
# The agent's shell runs as this uid in the container; the work dir is the only host path it can write.
timeout 3600 docker run --rm --network host --user "$(id -u):$(id -g)" \
  -v "$R/work:/work" -w /work -v "$R/home:/home/agent" -v "$CLAUDE_BIN:/usr/local/bin/claude:ro" \
  -e HOME=/home/agent -e ANTHROPIC_BASE_URL="$base" -e ANTHROPIC_API_KEY=local-ab \
  -e ANTHROPIC_MODEL="${AB_MODEL:-flashnext}" -e ANTHROPIC_SMALL_FAST_MODEL="${AB_MODEL:-flashnext}" -e ANTHROPIC_DEFAULT_HAIKU_MODEL="${AB_MODEL:-flashnext}" \
  -e DISABLE_TELEMETRY=1 -e DISABLE_AUTOUPDATER=1 -e CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 -e DISABLE_ERROR_REPORTING=1 \
  -e API_TIMEOUT_MS=1800000 \
  ab-agent:py312 claude -p "$prompt" --bare --output-format stream-json --verbose \
    --dangerously-skip-permissions --no-session-persistence --model "${AB_MODEL:-flashnext}" ${AB_EFFORT:+--effort "$AB_EFFORT"} \
  > "$R/transcript.jsonl" 2> "$R/claude.stderr"
rc=$?
end=$(date +%s)
# grade: the hidden tests, against the agent's work dir (a copy, so the tests can't be seen or changed by the agent)
mkdir -p "$R/grade"; cp -r "$R/work/." "$R/grade/"; mkdir -p "$R/grade/_hidden"; cp "$T/hidden/"*.py "$R/grade/_hidden/"
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$R/grade:/g" -w /g -e HOME=/tmp ab-agent:py312 \
  sh -c 'timeout 600 python -m pytest -q -p no:cacheprovider _hidden 2>&1 | tail -3' > "$R/grade.txt" 2>&1
visible=$(docker run --rm --network none --user "$(id -u):$(id -g)" -v "$R/grade:/g" -w /g -e HOME=/tmp ab-agent:py312 \
  sh -c 'timeout 300 python -m pytest -q -p no:cacheprovider tests/test_basic.py 2>&1 | tail -1')
python3 - "$R" "$label" "$task" "$n" "$rc" "$((end - start))" "$visible" <<'PY'
import json, re, sys, pathlib
R, label, task, n, rc, secs, visible = sys.argv[1:8]
R = pathlib.Path(R)
turns = tool_uses = think_chars = text_chars = 0; result = {}
for line in (R / "transcript.jsonl").read_text(errors="replace").splitlines():
    try: ev = json.loads(line)
    except Exception: continue
    if ev.get("type") == "assistant":
        turns += 1
        for b in ev.get("message", {}).get("content", []):
            if b.get("type") == "tool_use": tool_uses += 1
            elif b.get("type") == "thinking": think_chars += len(b.get("thinking") or "")
            elif b.get("type") == "text": text_chars += len(b.get("text") or "")
    elif ev.get("type") == "result":
        result = ev
g = (R / "grade.txt").read_text()
passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", g)) else 0
failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", g)) else 0
errors = int(m.group(1)) if (m := re.search(r"(\d+) error", g)) else 0
own_tests = len([p for p in (R / "work").rglob("test_*.py") if p.name != "test_basic.py"])
meta = {"label": label, "task": task, "run": int(n), "exit": int(rc), "wall_s": int(secs),
        "assistant_messages": turns, "tool_uses": tool_uses, "thinking_chars": think_chars, "text_chars": text_chars,
        "num_turns": result.get("num_turns"), "result_subtype": result.get("subtype"), "is_error": result.get("is_error"),
        "usage": result.get("usage"), "hidden_passed": passed, "hidden_failed": failed + errors,
        "visible": visible.strip(), "own_test_files": own_tests,
        "final_message": (result.get("result") or "")[-400:]}
(R / "meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps({k: meta[k] for k in ("label", "task", "run", "wall_s", "num_turns", "tool_uses", "thinking_chars", "hidden_passed", "hidden_failed", "visible", "own_test_files", "result_subtype")}))
PY
