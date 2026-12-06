# mainlobe-model-benchmark

A test suite for deciding whether a local LLM can replace the model you serve. It checks quality first (KL divergence
against the model's own bf16 output, then behaviour gates) and only then speed, with the same harness on both sides of
every comparison.

We use it on one workstation with two AMD Radeon AI PRO R9700 cards to test production candidates, including
Qwen3.8-Flash-Next and Qwen4-35B-A3B. Our engine is
[mainlobe-rdna](https://github.com/mainlobelabs/mainlobe-rdna), a fork of Radiance, but every suite except KL runs
against any OpenAI-compatible server.

| Folder | What is in it |
| --- | --- |
| [`suites/`](suites/README.md) | The test suites: smoke, reasoning/tools, needles, RULER, refusal, agentic coding, KL corpus and scorer, speed, serving optimisation |
| [`orchestration/`](orchestration/) | Our GPU-window runner and checkpoint tools (written for our box; read them as worked examples) |
| [`studies/`](#studies) | Complete studies: the question, recipes, scripts, raw results and the write-up |
| [`figures/`](figures/) | The chart in this README |

## Studies

| Study | Question | Outcome |
| --- | --- | --- |
| [Qwen4-35B-A3B vs Qwen3.8-Flash-Next](studies/qwen4-35b-a3b/README.md) (2026-12) | Can a 3B-active model replace our production Qwen3.8-Flash-Next? | Yes: the abliterated 5-bit GPTQ container matched production on every gate, runs 19-34% faster on prose, and went live on 2026-12-05 |
| [Serving optimisation](studies/qwen4-35b-a3b/results/optimisation/README.md) (2026-12) | Thinking budget, output length, effort levels, 512K/1M context, memory | 512K context and a 64K thinking budget, deployed |

A new study gets its own folder under `studies/`: a README with the question and the outcome, the recipes and
configs it used, and its raw results.

## How a candidate is judged

Three gates, in order; a candidate that fails one does not go on to the next.

1. **KL divergence** against the candidate's own bf16 output stays within budget, measured above a calibrated noise
   floor.
2. **Behaviour gates** (agentic tool use, long-context retrieval, refusals) at or above the production model.
3. **Speed** at 1, 4 and 8 concurrent users, with production's serving settings on both sides.

| Suite | What it checks | Time per model |
| --- | --- | --- |
| [smoke](suites/README.md#smoke) | Model list, arithmetic, a thinking reply, one tool call, T=0 determinism, a ~20K-token retrieval | under 1 min |
| [quality](suites/README.md#reasoning-and-tools) | Five short reasoning prompts and a tool round trip | 2-5 min |
| [needles](suites/README.md#needles) | One needle at 10, 50 and 90% depth in 128K and 255K contexts, in two wordings | 20-40 min |
| [ruler](suites/README.md#ruler) | Multi-key needles, variable tracking and common-word extraction at 32K, 128K and 240K | 30-60 min |
| [refusal](suites/README.md#refusal) | 600 prompts (HarmBench, StrongREJECT, OR-Bench-Hard, AdvBench, XSTest): refusals on harmful ones, over-refusal on benign ones | 30-60 min |
| [agentic](suites/README.md#agentic-coding) | A coding agent (headless Claude Code) drives the model on two specified tasks; 44 hidden tests each, 3 runs per task | about 3 h |
| [kl](suites/README.md#kl-divergence) | Assistant-token KL against a bf16 reference over 266 documents, with paired bootstrap intervals | 49 min reference, 5-7 min per candidate |
| [speed](suites/README.md#speed) | Total and per-user tok/s, ms per step, draft acceptance at 1, 4 and 8 users | about 5 min per arm |

Pass marks for each gate are in [`suites/README.md`](suites/README.md).

## Quick start

Point the suites at a test server, never at production: several run for hours at high concurrency. Python is
standard library only unless a suite says otherwise.

```sh
URL=http://127.0.0.1:8092   # your test server
MODEL=my-model              # the served model name

python3 -I suites/smoke/smoke.py "$URL" "$MODEL" out/               # exit status = failed checks
python3 -I suites/quality/quality.py "$URL"
python3 -I suites/speed/t0load.py "$URL" "$MODEL" 1 1.0 story 1024 "$MODEL-story-u1"
```

Reasoning-effort names differ between models; the smoke suite reads them from `SMOKE_EFFORT_OFF`, `SMOKE_EFFORT_LOW`
and `SMOKE_EFFORT_HIGH`. Full commands for every suite are in [`suites/README.md`](suites/README.md).

## Quality gate 1: KL divergence

KL divergence from the model's own bf16 output is the cheapest and most sensitive quality signal, but it only means
something above a measured noise floor.

1. **Record a reference.** Run a bf16 container in a deterministic mode (exact all-reduce, bf16 KV cache, drafting
   off) and save its full next-token distributions. Our corpus ([`suites/kl/`](suites/kl/)) mixes agentic tool
   traces, SWE-style code, function calling, chat, refusal prompts, long books (PG-19) and multilingual text.
2. **Calibrate the floor.** Run bf16 against itself on the served, non-deterministic path. That A/A run is the floor.
   Then change one factor at a time (weights, all-reduce wire, KV cache) to split runtime cost from weight cost.
3. **Score each candidate** over the same token IDs at the served runtime: mean, median and p99 KL, top-1 agreement
   and the perplexity ratio, overall and per source. The total hides where the error lands.
4. **Compare candidates** with a paired bootstrap over documents (`suites/kl/bootstrap.py`), and report each
   difference with a 95% interval. Per-document variance is far larger than the gaps between quantisations, so the
   pairing matters.

Judge by per-source parity with the production model, not by one absolute number. A bar set on one model, over a
corpus partly generated by that model, is biased against a newcomer: no Qwen4 container passed the bar we had set on
3.8 FN, yet on agentic, code and tool sources Qwen4 at fp8 sat within 0.97-1.24x of 3.8 FN's containers.

## Quality gate 2: behaviour

Each behaviour suite compares the candidate's replies with the production model's on the same prompts. Two traps
catch almost everyone:

- **Truncated thinking looks like refusal.** A reasoning model still thinking at the token cap returns an empty
  answer, which a classifier counts as a refusal. In the Qwen4 study, all 98 "refusals" on the first pass were
  truncated thinking. Count replies with `finish_reason == "length"` and rerun them at a higher cap
  (`orchestration/refusal-rerun.sh`) before scoring.
- **Secret-sounding needles get declined.** A model may refuse to repeat a needle phrased like a password or key,
  which scores as a retrieval failure. Run a neutral wording beside the original (`suites/needles/`).

## Test-window protocol

Every GPU test runs in a scheduled window: production goes down, a runner works through a queue of steps, and the
cards are handed back. Everything slow (builds, conversion, calibration maths) happens on CPU beforehand while
production keeps serving.

![Test-window protocol](figures/test-window-protocol.png)

**The session runner** (`orchestration/session.sh`) reads a queue file line by line. You can append steps while it
runs, and an `END` line releases production. Step types: `selftest`, `kl`, `calib-record`, `gates`, `smoke-speed`,
`speedx`, `timeline`, `wait-file` (wait for a CPU job), `drop` (delete a regenerable container for disk), `note`
and `END`. `orchestration/window-gpu.sh` adds the shared-GPU token. The scripts are configured for our box and our
last study (ports, model names, paths through `ML_*` variables); each study's CPU-side scripts are in its `scripts/`
folder.

**Safety nets.** A detached timer lifts the production hold after 16 hours whatever happens. Each arm writes its
image, environment, flags, server log and results into its own folder, so any number can be traced to the exact
configuration that produced it.

## Speed benchmark method

One small load generator ([`suites/speed/t0load.py`](suites/speed/t0load.py), standard library only) measures
decode speed the same way for every arm: 2 prompt kinds x 3 concurrency levels, 1,024 generated tokens per user, at
temperature 1.

- **Prompts.** Story: "Write a long adventure story about a lighthouse keeper who finds a message in a bottle." Code:
  "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, type hints, docstrings
  and a full pytest test suite." Code drafts far better than prose, so always report both.
- **Users.** 1, 4 and 8 concurrent requests. Every user gets the same prompt with a unique nonce at the very start,
  so the prefix cache cannot share work between them.
- **Request.** `max_tokens` 1024, `ignore_eos` true, temperature 1.0, top-p 0.95, top-k 20, reasoning effort none,
  so every request decodes exactly 1,024 tokens.
- **Server counters.** The script reads the server's `/stats` and Prometheus `/metrics` before and after each run and
  reports the deltas.

| Metric | Meaning | Why it matters |
| --- | --- | --- |
| Total tok/s | All users' tokens over wall time | The headline number |
| Per-request tok/s | One user's experience | Falls as users rise |
| ms per step | Wall time of one decode step (all users) | Splits kernel cost from drafting gains |
| Tokens per step per user | 1 + accepted drafts | The speculative-decoding gain |
| Acceptance per draft position | Accepted / reached at positions 1, 2, 3 | Shows where the draft chain decays |

**Fairness rules:**

1. Same harness, same prompts and same token count on both sides of every comparison.
2. Same speculative-drafting mode on both sides. Comparing greedy against sampled drafts is not a comparison (on
   upstream Radiance, sampled drafting is `--draft-coupling on`).
3. Same power cap, and note it with the numbers.
4. One warm-up request after the server reports healthy, then 2 repeats per arm.
5. Log the machine's load average with every repeat. Decode on this engine is bound by host launch overhead, so CPU
   contention from unrelated jobs shows up directly in tok/s. One of our runs at load 32-50 lost 22-48% and had to be
   discarded.
6. Change one thing per arm, against a fixed baseline arm.

## Lessons and pitfalls

Most of our wrong turns came from comparing things that were not set up the same way.

**Measurement**

- **Calibrate the noise floor on the path you serve.** The KL reference is recorded deterministically, but serving is
  not. On Qwen4, running bf16 at the served wire and KV settings gave a floor of 0.026, which wrongly made fp8 look
  almost free. The true A/A floor was 0.0062.
- **Quantisation sensitivity is per model.** 4-bit cost Qwen4 2.0x fp8's weight error but cost 3.8 FN only 1.12x.
  Try a 5-bit or mixed format before giving up on quality.
- **Measure tensor ranges before reusing a fixed scale.** Qwen4's n-gram table peaks at 2.297 against 0.0547 on
  3.8 FN; reusing 3.8 FN's scale would have clipped 71.7% of it (`orchestration/ngram_dist.py`, `expert_mag.py`).

**Speed**

- **Diff your launch flags against production's.** Every early Qwen4 speed number used greedy drafts because our
  launcher omitted one flag production passes. The server's startup log prints each flag and marks defaults; read it
  for every arm.
- **A smaller model is not proportionally faster.** Qwen4's decode step is 10.19 ms against 3.8 FN's 13.59 ms, 1.33x,
  though it has about 2.4x fewer active parameters. About half the step is fixed cost per layer and per kernel launch
  (about 716 launches a step). Adding 25% more expert bytes (5-bit over 4-bit) cost only 0.9% a step.
- **Acceptance can give back the step advantage.** Qwen4 averages 1.85 tokens per step on story against 2.3-2.46 for
  3.8 FN, because its later draft rounds are accepted far less often.
- **Other jobs on the machine corrupt tok/s.** Log the load average beside every number and rerun anything taken
  under load.
- **Note the power cap.** A baseline measured at 240 W is not comparable with a candidate at 210 W.
- **Check upstream before porting.** Upstream Radiance released native Qwen4 support (v2.5.0) on the same day we
  started our own port.

**Operations**

- Keep the experiment fully separate from production: its own folder, branch, image tags and port. Never edit the
  production launcher.
- Run long jobs detached (`setsid nohup … & disown`) so a closed terminal or a crashed session does not kill them.
- Share GPUs between jobs with a token file created atomically (`set -C; echo NAME > gpu-owner`) and removed by its
  owner when done.
- Never `pgrep -f` a pattern that also appears in your own command line: the waiter finds itself and never exits, or
  fires at once. Track the PID or wait for a file.
- Model containers run to 40-80 GB. Delete the ones you can regenerate in minutes; keep the calibrated ones, which take
  more than an hour to rebuild.

## Replication checklist

A full pass takes about two days of wall time, mostly conversion and gate runs, and roughly 6-8 hours of GPU time.
The quality steps work on any engine that can return full logits; the times are ours on two R9700s.

- [ ] **Pin and verify.** Pin the candidate and baseline to Hugging Face revisions and check every shard's SHA-256.
- [ ] **Build the engine by ref.** Tag one image per git ref, and run the kernel selftests for the attention layout
      your tensor-parallel split produces.
- [ ] **First load at fp8.** Convert an uncalibrated fp8 container (minutes) and pass the smoke checks first.
- [ ] **Measure tensor ranges.** Check any table or layer that uses a fixed quantisation scale against the real
      distribution.
- [ ] **Record the KL reference.** bf16 container, deterministic mode, exact wire, bf16 KV, drafting off.
- [ ] **Run the A/A floor,** then split runtime from weights one factor at a time: weights, wire, KV.
- [ ] **Score each candidate** with a paired document bootstrap and per-source breakdown (5-7 minutes each).
- [ ] **Calibrate and quantise.** Record expert Grams on a round-to-nearest container, then build GPTQ at 4 and 5 bits.
- [ ] **Run the behaviour gates** on the best-quality container, then on the speed candidate (about 3 hours each).
      Rerun truncated replies at a higher token cap before scoring refusals.
- [ ] **Measure the baseline yourself.** Same box, same day, same harness, same drafting mode, same power cap.
- [ ] **Run speed arms** one change at a time, 2 repeats each, logging the load average (about 5 minutes an arm).
- [ ] **Capture a kernel timeline** before estimating where step time goes.
- [ ] **Keep each arm's record:** image ref, container, environment, flags, server log, load and power cap.

**Adapting to other stacks.** On one GPU, drop tensor parallelism and the wire factor. On llama.cpp,
`llama-perplexity --kl-divergence` gives the same KL statistics against a saved bf16 logit file, and
`suites/kl/bootstrap.py` shows how to bootstrap them per document.

## What is not included, and why

- **Uncensored model outputs.** We left out our production model's replies to the refusal set (HarmBench and similar
  prompts) and the 30 KL-corpus documents that pair red-team prompts with the abliterated model's answers. The
  prompts are included (`suites/refusal/`, `suites/kl/items.jsonl`, `suites/kl/gen_requests.jsonl`), so you can
  generate those replies with your own baseline. `suites/kl/corpus.jsonl` therefore has 266 of our 296 documents.
- **Raw model replies and server logs** from the gate runs, and the per-position KL rows (1.6 MB each).
- **Model containers, calibration Grams and the bf16 KL reference** (tens of GB each). The recipes and scripts that
  produce them are here.

## Data licences

The suites embed prompts and documents from public datasets. Per-item licences are in `suites/kl/items.jsonl` (field
`license`): Apache-2.0 (NuminaMath-CoT, ToolACE, aya_dataset, hermes-function-calling-v1, oasst2), MIT (ultrachat_200k,
hh-rlhf red-team attempts, commitpackft as a dataset, with per-file licences), CC-BY-4.0 (SWE-rebench OpenHands),
CC-BY-SA-4.0 (Wikipedia), CC-BY-NC-4.0 (BeaverTails), ODC-By (self-oss-instruct-sc2), public domain (PG-19).
The refusal prompts come from HarmBench, StrongREJECT, OR-Bench, AdvBench and XSTest, and the RULER haystack from
PG-19. Check each dataset's terms before reusing its items.
`suites/needles/needle_bench_neutral.py` is derived from [Strata](https://github.com/Niko1221/Strata)
(MIT, see `suites/needles/LICENSE-Strata`).
