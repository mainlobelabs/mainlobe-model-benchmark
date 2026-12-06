# Optimisation suite

The scripts behind the [optimisation study](../../studies/qwen4-35b-a3b/results/optimisation/README.md). Standard-library Python except where
noted. They read three environment variables: `ML_WORK` (working directory: requests, results), `ML_EVAL` (evaluation
data, e.g. AIME 2025) and `ML_DATA` (the PG-19 parquet used for long-output prompts).

| Script | What it does |
|---|---|
| `live_drive.py` | Sends a JSONL of requests to an OpenAI-compatible server and records replies. Polite to a live server: at most a few requests in flight (live-adjustable via a `CONCURRENCY` file), no dispatch while `/stats` shows anyone queued or the server near full, a `STOP` file halts it. Resumable. |
| `build_math.py` | AIME 2025/2026 and HMMT Feb 2025/2026 requests at one effort, with no thinking budget (`thinking_token_budget: -1`). |
| `truncate_cont.py` | Simulates thinking budgets on finished traces: cuts each trace at budget B, closes the think block and asks for the answer (`/v1/completions`). |
| `analyze_math.py` | Accuracy against thinking budget per effort, from traces plus continuations. Needs `math-verify`. |
| `mathgrade.py` | Last `\boxed{}` against the gold answer, with symbolic equivalence via `math-verify`. |
| `build_writing.py` | The 16 writing prompts under an effort, budget or penalty arm. |
| `blind_writing.py` | Blind pairwise judge files (two passes, order swapped) and their keys. |
| `loop_score.py` | Counts degenerate replies (a word or short phrase repeated 8+ times) and stray Latin words in CJK answers. |
| `build_side.py` / `analyze_side.py` | A sampling change's side effects: HumanEval+, MMLU-Pro, AIME and writing, paired. |
| `build_longout.py` | Long-output tasks (novella, manual, program, JSON, translation). Needs `pyarrow`. |
| `longprobe.py` | Long-context probe for a test server: time to first token, the reply, and decode speed at that length. |

Typical run: build requests, send them with `live_drive.py`, then analyse:

```sh
export ML_WORK=$PWD/work ML_EVAL=$PWD/eval
python3 build_math.py xhigh 1,2 $ML_WORK/optim/requests/math-xhigh.jsonl
python3 live_drive.py --url http://127.0.0.1:8088 --in $ML_WORK/optim/requests/math-xhigh.jsonl \
    --out $ML_WORK/optim/results/math-xhigh.jsonl
python3 truncate_cont.py $ML_WORK/optim/results/math-xhigh.jsonl $ML_WORK/optim/requests/trunc-xhigh.jsonl \
    --requests $ML_WORK/optim/requests/math-xhigh.jsonl
python3 live_drive.py --in $ML_WORK/optim/requests/trunc-xhigh.jsonl --out $ML_WORK/optim/results/trunc-xhigh.jsonl
python3 analyze_math.py xhigh
```
