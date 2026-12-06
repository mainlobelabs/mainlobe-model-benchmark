# Optimisation study (2026-12-06): thinking budget, output length, effort, context, memory

Five questions about the deployed model (Qwen4-35B-A3B abliterated, 5-bit GPTQ, on mainlobe), answered by measurement.
Quality and token counts were measured against the live server with a polite driver
([suites/optimisation/live_drive.py](../../../../suites/optimisation/live_drive.py): it never takes more than a few of the
server's eight slots and yields whenever real traffic queues). Context and memory arms ran in a GPU window
([window.md](window.md)). Speeds are at a 210 W power cap. Scripts: [suites/optimisation/](../../../../suites/optimisation/).

## 1. Thinking budget: 32K is too low, 64K captures most of the gain

The same unbudgeted reasoning traces, cut at each budget (a forced `</think>`, then the model answers), on AIME 2025,
AIME 2026, HMMT Feb 2025 and HMMT Feb 2026 (123 problems; xhigh with 2 seeds). AIME 2026 scoring ~96 % suggests the
problems are in the training data, so read the shape of the curve, not the level.

| Budget | low: % of problems past the budget | low: accuracy | xhigh: % past | xhigh: accuracy |
|---|---|---|---|---|
| 8K | 33 | 70.7 | 43 | 67.8 |
| 16K | 24 | 77.2 | 28 | 77.6 |
| **32K** | 14 | **81.3** | 16 | **84.9** |
| **64K** | 7 | **88.6** | 8 | **89.8** |
| 128K | 2 | 89.4 | 2 | 91.8 |
| none (160K cap) | 0 | 89.4 | 0 | 91.0 |

Long thinking is productive: traces that ran past 32K and finished were right 82-85 % of the time, and the ones still
thinking at 160K are explorations of the hardest problems (every line distinct), not loops. A budget only helps
clients whose `max_tokens` exceeds it; thinking counts against `max_tokens`, and a reply cut while thinking comes back
empty with `finish_reason: "length"`. Outputs: [budget-curves.txt](budget-curves.txt).

## 2. Output length: no server-side limit to raise

The server caps nothing beyond the context window. At effort low the model wrote a 13,045-word novella (asked for 15K),
a 21,082-word operations manual (asked for 12K), 400 valid JSON records with distinct names, and a 3,080-line program,
with no degeneration in any of them. The program failed its own tests on three integration bugs (a nested `"""`, a
dictionary lookup, a signature mismatch): at this length, one-shot correctness is the limit, not output length.

## 3. Effort levels: low for writing, high for agents and reasoning

| | off | low | high (default) | xhigh |
|---|---|---|---|---|
| writing: reasoning tokens, median / max | 0 / 0 | 212 / 24,140 | 604 / 32,769 | 663 / 11,520 |
| writing: failed replies (length or loop), of 32 | 0 | 0 | 3 | 0 |
| writing: wall time, median | 3 s | 7 s | 12 s | 11 s |
| writing: blind judge vs high (both orders, 32 pairs) | 11 vs 17.5 (3.5 ties) | 12.5 vs 14 (5.5 ties) | | |
| agentic coding (264 hidden tests) | | 260 | 263 | |
| agentic: thinking characters per run | | ~227K | ~225K | |
| hard math, no budget (123 problems) | 43.9 % | 89.4 % | 95.1 % | 90.7 % (2 seeds) |
| hard math: mean tokens | 2.8K | 18.4K | 19.1K | 19.8K |

- Low writes as well as high, with a third of the thinking, half the wall time and no failures. Off is a little worse.
- Agents gain nothing from low: they think as much, and Claude Code does send the effort.
- On hard problems low thinks almost as long as high and scores ~6 points lower; xhigh is no better than high.
- On this engine a server-wide default effort level conflicts with clients that send `enable_thinking: false` without
  an effort (the chat template rejects the pair with a 400), so effort is best set per client.

Judge files: [judge/](judge/) (blind inputs are not included; verdicts and keys are).

## 4. Context: 512K at no cost; 1M works but decodes slowly

| Configuration | Short-context tok/s, prose (1-4-8 users) / code | KV capacity | Time to first token | Decode at that length | RULER |
|---|---|---|---|---|---|
| 262K (before) | 204-553-770 / 264-696-1004 | 2.1M tokens | 24.5 s at 245K | 209 tok/s | 1.00 |
| 512K | 208-550-883 / 266-690-1054 | 3.0M | 57 s at 510K | 175-215 | 1.00 (n=6) |
| 1M | 202-560-879 / 224-694-1042 | 2.8M | 135 s at 994K | 90-97 | 0.93 (n=3) |

512K needs `--max-num-batched-tokens 4096` (the sparse-attention score buffer is capped at 2 GiB); the 262K settings
refuse anything above ~350K. At 1M the sparse-attention top-k select leaves its fast path past 131,072 blocks
(~512K tokens), so decode at that length is ~2.2x slower, and every stream sharing a batch with such a sequence pays
it. Qwen's only multi-needle long-context data (for the sibling Qwen3.8-Flash-Next) falls from 93 at 256K to ~26 at 1M.

## 5. Memory: a smaller host pool frees 16 GiB; nothing on the host slows decode

`--host-pool-mib 64` (from 8192) leaves speed unchanged and returns ~16 GiB of pinned host RAM. Every expert is already
in VRAM; the n-gram table (~6 us a step) and the token embedding (~13 us; moving it to VRAM measured no gain) are not
on the critical path.

## Found along the way: a repetition loop in Japanese translation

One prompt (translate a short English paragraph into Japanese) degenerates in 8-14 % of replies at effort high: the
model slips an English connective ("despite") into the Japanese, then repeats it until the token limit. It is the
model, not the engine: the rate is the same with speculative decoding off and with an exact all-reduce wire, and the
stock (non-abliterated) 5-bit container loops too (5/64 against 9/64 for the abliterated one). A thinking budget does
not stop it; the loop moves into the answer.

| Arm (64 seeds) | Degenerate | Hit the cap | Empty answer |
|---|---|---|---|
| no penalty | 8 | 7 | 7 |
| `repetition_penalty 1.05` | 0 | 0 | 0 |
| `presence_penalty 0.5` | 7 | 4 | 3 |
| DRY (0.8, 1.75, 2) | 0 | 2 (long, rambling) | 0 |

The repetition penalty fixes the loop but costs reasoning when always on: MMLU-Pro 84.3 → 80.0 % (7 wins, 19 losses,
p ≈ 0.03), AIME 2025+2026 59 → 56 of 60, HumanEval+ 91.5 → 90.2 % (noise). So use it per request for translation, not
as a default. Outputs: [loop-mitigation.txt](loop-mitigation.txt), [side-effects.txt](side-effects.txt).

## What we deployed

`--host-pool-mib 64`, `--max-model-len 524288`, `--max-num-batched-tokens 4096`, `--live-kv-admit 2700000` and
`--thinking-token-budget 65536`. Production came back in 58 s with smoke tests passing and speed on the gated numbers
(205 / 263 tok/s at one user).
