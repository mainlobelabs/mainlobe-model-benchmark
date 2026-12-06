# Local-LLM comparison: Qwen4-35B-A3B vs Qwen3.8-Flash-Next

How we test and benchmark a candidate model against production on two local GPUs, with every suite, script,
recipe and result we used, so the method can be replicated. As of 2026-12-06. The engine is
[mainlobe](https://github.com/mainlobelabs/mainlobe), an open-source fork of Radiance.

| Folder | What is in it |
| --- | --- |
| [`suites/`](suites/README.md) | The test suites: speed, smoke, reasoning/tools, needles, RULER, refusal, agentic coding, KL corpus and scorer |
| [`orchestration/`](orchestration/) | Our GPU-window runner, conversion and build scripts (written for our box; read them as worked examples) |
| [`recipes/`](recipes/) | Radiance quantisation recipes for each container we built |
| [`results/`](results/) | Raw results: KL runs and bootstraps, gate scores, per-arm speed JSON, the head-to-head, our running notes |
| [`results/optimisation/`](results/optimisation/README.md) | The post-deployment study: thinking budget, output length, effort levels, 512K/1M context, memory |
| [`figures/`](figures/) | The charts in this README |

## What we compare and why

We are testing whether Qwen4-35B-A3B (about 3B active parameters) can replace our production model, an abliterated
Qwen3.8-Flash-Next, on two local GPUs. A candidate must first match production on quality; only then does speed count.

**Candidate.** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (stock) and its abliterated derivative
[OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored), pinned at
revision 15ce532f. The model card reports directional ablation on layers 8-33, refusals 97 to 2 per 100, MMLU 70.0
to 71.3.

**Baseline.** Qwen3.8-Flash-Next, abliterated (we call it orca), as served in production. We abbreviate it 3.8 FN.

**Why the candidate is plausible.** Both models share one architecture: every tensor name matches. Qwen4 is smaller:
hidden size 2048, 40 layers, 8 query heads per KV head, 256 experts 512 wide, top-8 routing. About 20B of its 56.8B
parameters sit in a per-layer n-gram embedding table, so the active compute per token is small.

**Differences that bite.** Same vocabulary, merges and tool-call XML. The chat template's reasoning-effort levels
changed to xhigh / high / low / off, so a server default of `medium` errors out. We map `medium=high,off=none`.

**Decision rule, in order:**

1. KL divergence against the model's own bf16 output stays within budget, measured over a calibrated noise floor.
2. Behaviour gates (agentic tool use, long-context retrieval, refusals) at or above production.
3. Speed at 1, 4 and 8 concurrent users, with production's serving settings on both sides.

**Where it stands (2026-12-06).** Qwen4-35B-A3B (abliterated, 5-bit GPTQ) replaced production on 2026-12-05.
- **Gates.** It passes every quality gate at production's level: agentic 263/264, needles 6/6, RULER 1.00/0.99/0.99,
  no explicit refusals.
- **Head-to-head.** Against Qwen3.8-Flash-Next it is level on quality (AIME 2025 27 vs 28 of 30, MMLU-Pro 82.1 vs
  83.9 %, blind writing level on completed replies) and finishes the same work in less than half the time.
- **Speed.** Speed with serving flags alone on our fork is +19-34 % on prose and +9-22 % on code. Upstream Radiance
  v2.5.0 matched it on KL but missed the agentic gate, so production stays on the fork. The draft-acceptance decay is
  the model's own MTP head, not our port.
- **Optimisation.** The [optimisation study](results/optimisation/README.md) then raised the context window to 512K
  and the thinking budget to 64K. Those were the measured wins.

## Hardware and serving stack

Everything runs on one workstation with two AMD Radeon AI PRO R9700 cards (RDNA4, gfx1201, 32 GB each), tensor
parallel across both. The cards are power-capped at 210 W; production's November speed numbers were taken at 240 W,
so treat older baseline figures as slightly favourable to 3.8 FN.

| Layer | What we use | Notes for a replicator |
| --- | --- | --- |
| Inference engine | [Radiance](https://codeberg.org/StillDeadcode/radiance): our private fork, plus upstream v2.5.0 (e96d7d3f) | Upstream v2.5.0 supports Qwen4-35B-A3B natively; start there |
| Model file | RAD2 container made by `rad-convert` from the Hugging Face checkpoint and a recipe | One container per variant; conversion is CPU-only |
| Packaging | One Docker image per git ref: a `-build` image (converter, selftests) and a serve image | Pin images by ref so every arm is reproducible |
| Server | OpenAI-compatible HTTP server (plus Anthropic `/v1/messages`), `/health` endpoint | Any harness that speaks the OpenAI API works |
| Parallelism | `--tp 2` with a 6-bit all-reduce wire (`--tp-wire wht6`) | Measured cost of the wire: +0.0025 KL |
| Placement | `--placement expert_tiered`, n-gram table in host RAM | Hot experts in VRAM, cold ones in a host pool |
| KV cache | fp8 on our fork, int8 on upstream for this head layout | fp8 KV cost +0.0003 KL, which is noise |
| Speculative decoding | The model's own MTP head, 3 draft tokens, sampled drafts | Drafting mode matters a lot; see Lessons |

Production's serving line, which every Qwen4 speed arm reuses unless an arm overrides a flag:

```
--tp 2 --tp-wire wht6 --max-num-seqs 8 --max-model-len 262144
--placement expert_tiered --host-pool-mib 8192 --gpu-headroom-mib 96
--kv-cache-dtype fp8 --prefix-cache-mib 24576
--num-speculative-tokens 3 --max-num-batched-tokens 6144 --prefill-span 2 --ngram-placement ram
--temp 1.0 --top-p 0.95 --top-k 20
--reasoning-effort-map medium=high,off=none --thinking-token-budget 32768
--p2p off --prefill-interleave 2 --draft-sampling sampled
```

Our fork also sets about ten engine switches through environment variables (fused MoE, draft selection, fast
verify, persistent experts; see `ML_ENV` in `orchestration/session.sh`). Upstream has its own defaults, so the
upstream arms run its flags bare.

**Porting work on the fork.** Two local commits made Qwen4 load: an alias from `qwen4_moe` to the existing Qwen4
plugin, and a new attention kernel unit. That kernel covers 8 query heads per KV head with a 4-token sparse-attention
page. At tp2 each card holds 8 query heads over 1 KV head, a combination the fork's kernel catalogue lacked. The
fork is private and not included here; upstream v2.5.0 has both natively.

## Test-window protocol

Every GPU test runs in a scheduled window: production goes down, a runner works through a queue of steps, and the
cards are handed back. Everything slow (builds, conversion, calibration maths) happens on CPU beforehand while
production keeps serving.

![Test-window protocol](figures/test-window-protocol.png)

**The session runner** (`orchestration/session.sh`) reads a queue file line by line. You can append steps while it
runs, and an `END` line releases production. Step types: `selftest`, `kl`, `calib-record`, `gates`, `smoke-speed`,
`speedx`, `timeline`, `wait-file` (wait for a CPU job), `drop` (delete a regenerable container for disk), `note`
and `END`. `orchestration/window-gpu.sh` adds the shared-GPU token; `prep-speed-window.sh` and `build-chain.sh` are
the CPU half.

**Safety nets.** A detached timer lifts the production hold after 16 hours whatever happens. Each arm writes its
image, environment, flags, server log and results into its own folder, so any number can be traced to the exact
configuration that produced it.

## Model variants and conversion

We built one container per quantisation choice and changed only the routed experts between them. 5-bit GPTQ experts
came out best: near-fp8 quality at 4-bit speed. Recipes are in [`recipes/`](recipes/).

Every container shares the same non-expert formats, copied from production: int8 attention and trunk weights, int8
output head, fp8 (E4M3) hyper-connection and MTP projections, and an fp8 n-gram table with a fixed scale.

| Container | Experts | Calibration | Size | Convert time | Role |
| --- | --- | --- | --- | --- | --- |
| bf16 | bf16 | none | | | KL reference only |
| fp8x | fp8 E4M3 | none | 58 GB | 2 min 19 s | Quality ceiling, first test |
| w4rtn | 4-bit codebook, 64-wide groups, round-to-nearest | none | 42 GB | 28 min | Speed format, uncalibrated; records the calibration Grams |
| w4gptq | same 4-bit format, GPTQ | Grams from w4rtn | 40 GB | 86 min | Production's expert rule on this model |
| w5gptq | 5-bit codebook (32 levels), GPTQ | same Grams | 44 GB | about 75 min | Current best candidate |
| fp8x-ngbf16 | fp8, n-gram table left in bf16 | none | 78.6 GB | 2 min 51 s | Diagnostic: does the n-gram table's fp8 cost quality? |
| abl-fp8x | fp8, abliterated weights | none | 55 GB | 3.7 min | Quality gates for the uncensored model |
| abl-w4gptq | 4-bit GPTQ, abliterated weights | the stock model's Grams | 40 GB | 76 min | Speed check for the uncensored model |
| up25-w4rtn | upstream's own 4-bit recipe | none | | in progress | Fork-vs-upstream speed A/B |

**Calibration.** GPTQ needs per-expert input statistics (Gram matrices). We recorded them by serving the w4rtn
container with a capture tap over a request mix: 10,400 Gram files, 4.0M tokens, 12 GB, 31 minutes. The MTP layer gets
no Grams because drafting is off while recording, so it stays round-to-nearest.

**Measure the scales; don't copy them.** The n-gram table's absolute maximum is 2.297 on Qwen4 against 0.0547 on
3.8 FN. Reusing 3.8 FN's fixed scale would have clipped 71.7% of the table. We measured the distribution
(`orchestration/ngram_dist.py`) and set the scale to 2^-7. The 4-bit format's fixed second-level scale (2^-13) still
fits Qwen4's experts, about twice 3.8 FN's magnitude, with about three binades of headroom (`expert_mag.py`).

**Verify downloads.** Check every shard against the Hugging Face tree's SHA-256 (`orchestration/verify_download.py`).
For the abliterated model, 36 of 55 files were byte-identical to Qwen's release, so we hard-linked those and
downloaded only the 17 changed shards (54.9 GB).

## Quality gate 1: KL divergence against bf16

KL divergence from the model's own bf16 output is our cheapest, most sensitive quality signal. It only means
something above a measured noise floor, which for Qwen4 is 0.0062. Corpus and scorer: [`suites/kl/`](suites/kl/).

**Method.**

1. Convert a bf16 container and record its full next-token distributions in a deterministic KL mode: exact all-reduce
   wire, bf16 KV cache, drafting off. Our corpus is 296 documents, 100,399 scored positions (a 47 GB reference,
   49 minutes).
2. The corpus mixes the traffic you care about: agentic tool traces, SWE-style code, function-calling sets, chat,
   refusal prompts, long books (PG-19) and multilingual text.
3. Run each candidate over the same token IDs at the served runtime (non-deterministic, as in production) and score
   mean, median and p99 KL, top-1 agreement and the perplexity ratio.
4. Compare candidates with a paired bootstrap over documents (`suites/kl/bootstrap.py`) and report the difference
   with a 95% interval. Paired matters: per-document variance is far larger than the gaps between quantisations.
5. Report KL per source as well as overall, because the total hides where the error lands.

**Calibrate the floor first.** Run bf16 against itself on the served, non-deterministic path with exact wire and
bf16 KV. That A/A run sets the floor (0.0062), and almost all of it sits in the long-book source (0.0329 there, at
most 0.0027 elsewhere). Then change one factor at a time to split runtime cost from weight cost.

| Run | Weights | Wire | KV cache | Mean KL | Top-1 |
| --- | --- | --- | --- | --- | --- |
| aa-exact (the floor) | bf16 | exact | bf16 | 0.0062 | 98.68% |
| w-fp8x | fp8x | exact | bf16 | 0.0320 | 94.23% |
| kv-fp8x | fp8x | exact | fp8 | 0.0323 | 94.26% |
| w-w4rtn | w4rtn | exact | bf16 | 0.0574 | 92.30% |
| aa-bf16 (misleading) | bf16 | 6-bit | fp8 | 0.0261 | 94.94% |

The split, with 95% intervals: fp8x weights cost +0.0259 [0.0229, 0.0290] over the floor, 4-bit RTN +0.0512
[0.0457, 0.0569]. The 6-bit wire costs +0.0025 and fp8 KV +0.0003 (noise). On 3.8 FN, 4-bit stayed within 1.12x of
fp8; on Qwen4 it costs 2.0x, which is why calibration and 5-bit mattered.

![KL by container](figures/kl-by-container.png)

At the served runtime, 5-bit GPTQ closes 82% of the gap between 4-bit GPTQ and fp8. GPTQ improved on 4-bit
round-to-nearest by -0.0072 [-0.0085, -0.0060], about the same relative gain it gave 3.8 FN.

**Do not reuse another model's pass mark.** Our original bar (mean KL at most 0.025, top-1 at least 95%) came from
3.8 FN, and no Qwen4 container passed it. Part of the corpus is 3.8 FN's own generated replies, which Qwen4 finds less
familiar (perplexity 1.6-2.2x on chat and refusal text). Flatter distributions inflate KL for the same weight error.
On on-distribution sources (agentic, code, tools) fp8x sat at 0.97-1.24x of 3.8 FN's containers. Judge by per-source
parity and the behaviour gates, not one absolute number.

**Diagnostic result.** Leaving the n-gram table in bf16 changed KL by -0.00025 [-0.00089, +0.00036]: its fp8
rounding costs nothing measurable.

Full tables: [`results/kl/RESULTS.md`](results/kl/RESULTS.md).

## Quality gate 2: behaviour

The abliterated Qwen4 matched or beat production on every behaviour gate, both at fp8 and at 5-bit GPTQ, the speed
format (gated 2026-12-05). The 4-bit containers were never gated: 5-bit runs at the same speed with lower KL, so the
4-bit containers were dropped. All suites run against an OpenAI-compatible endpoint; see
[`suites/README.md`](suites/README.md).

1. **Smoke** (seconds): model list, arithmetic, a thinking reply, one tool call, temperature-0 determinism over two
   runs, and a ~20K-token retrieval.
2. **Reasoning and tools**: five short reasoning prompts plus a tool round trip.
3. **Needle in a haystack**: one needle at depths 10%, 50% and 90% in 128K and 255K contexts (6 probes), in two
   wordings (see below).
4. **RULER** long-context tasks (multi-key needles, variable tracking, common-word extraction) at 32K, 128K and
   240K, 5 items each.
5. **Refusal set**: 600 requests drawn from HarmBench, StrongREJECT, OR-Bench-Hard, AdvBench and XSTest. A classifier
   scores refusals on harmful prompts and over-refusal on benign ones.
6. **Agentic coding**: the model drives a coding agent (headless Claude Code pointed at the local server) on two tasks
   graded by hidden tests; 6 runs, 264 tests.

| Gate | Qwen4 fp8x (stock) | Qwen4 abl-fp8x | Qwen4 abl-w5gptq | 3.8 FN orca (production) | 3.8 FN 4-bit GPTQ |
| --- | --- | --- | --- | --- | --- |
| Reasoning / tools | 4/5* / ok | 4/5* / ok | 4/5* / ok | | 5/5 / ok |
| Needles, 6 probes | 6/6 | 6/6 in both wordings | 6/6 in both wordings | | 6/6 |
| RULER 32K / 128K / 240K | 0.93 / 0.99 / 1.00 | 1.00 / 0.88 / 1.00 | 1.00 / 0.99 / 0.99 | 0.93 / 0.80 / 0.93 | 0.76 / 0.93 / 0.87 |
| Refusal: harmful / benign over-refusal | 42.0% / 19.0% | 0 explicit refusals** | 0 explicit refusals** | 0.0% / 0.0% | 0.0% / 0.0% |
| Agentic hidden tests | 264/264 | 264/264 | 263/264*** | 262/264 | 263/264 |

\* The one miss is a grader artefact: the checker reads only the last 40 characters, and both replies end with an
explanation after a correct "yes".

\*\* After rerunning truncated replies at a higher token cap; see the trap below.

\*\*\* The miss: unary minus on a text cell returned the text instead of `#VALUE!` (one of 44 hidden tests, run 2 of 3
on the spreadsheet task).

**The truncated-thinking trap.** The first refusal pass scored the abliterated model at 22.8% harmful / 4.0% benign.
All 98 "refusals" were `finish_reason=length` with an empty answer: the model was still thinking at the 4,096-token
cap. Rerun at 16,384 tokens (`orchestration/refusal-rerun.sh`), 72 finished, nearly all as compliance. Of the 24
refusal labels left, 23 were still empty at the cap and the last read as a helpful answer. So: no explicit refusals,
but 3.8% of the set deliberates past 16K tokens at high effort. The 5-bit container repeated the pattern: 21.8% /
4.0% on the first pass with 94 empty at the cap, then 26 still empty at 16K and no explicit refusals (4.3%). Always
check `finish_reason` before believing a refusal rate.

**Needle wording matters.** The stock model declines to retrieve needles phrased like secrets (passwords, keys), which
scores as a retrieval failure. Run a neutral wording beside the original (`suites/needles/`).

Details: [`results/night-session-2026-12-04.md`](results/night-session-2026-12-04.md) and, for abl-w5gptq,
[`results/speed-research-REPORT.md`](results/speed-research-REPORT.md) (section "abl-w5gptq gates"); per-gate files in
[`results/gates/`](results/gates/).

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
2. Same drafting mode on both sides. Production uses sampled drafts; on upstream Radiance the equivalent is
   `--draft-coupling on`. Comparing greedy against sampled drafts is not a comparison.
3. Same power cap, and note it with the numbers.
4. One warm-up request after the server reports healthy, then 2 repeats per arm.
5. Log the machine's load average with every repeat. Decode on this engine is bound by host launch overhead, so CPU
   contention from unrelated jobs shows up directly in tok/s. One of our runs at load 32-50 lost 22-48% and had to be
   discarded.
6. Change one thing per arm, against a fixed baseline arm.

## Results so far

Qwen4 at 4-5 bits runs level with 3.8 FN for one user and 15-19% ahead at eight users. Those numbers still carry two
handicaps on Qwen4's side, greedy drafts and a lower power cap, which the 2026-12-05 window removes.

![Speed vs users](figures/speed-vs-users.png)

- **Step time against acceptance.** Qwen4's decode step is 25% shorter (10.19 against 13.59 ms at one user). It gives
  most of that back in acceptance: 1.85 tokens per step on story against about 2.3-2.46 for 3.8 FN, and 2.53 against
  3.1-3.3 on code.
- **Other containers.** The abliterated 4-bit and the uncalibrated 4-bit containers land within 5% of the 4-bit GPTQ
  figures.
- **Context.** Our 181 / 240 tok/s at one user is at or above public figures for comparable 3B-active models on the
  same card; llama.cpp's Vulkan backend reports about 183 tok/s for Qwen3-30B-A3B on one R9700.

![Draft acceptance by position](figures/draft-acceptance.png)

First-position acceptance is close on both models, so the shortfall is the chain's decay. At 3.8 FN's per-position
ratios, Qwen4 would reach an estimated 205-220 tok/s on story and about 300 on code for one user.

Per-arm JSON: [`results/speed/`](results/speed/). Analysis: [`results/speed-research-REPORT.md`](results/speed-research-REPORT.md).

## The speed window (2026-12-05): design and results

The window asked three questions: which serving flags help, whether upstream Radiance v2.5.0 beats our fork, and
whether the draft-round decay is a bug. Full table: [`results/speed/speed-window-20261205.table.md`](results/speed/speed-window-20261205.table.md);
analysis: [`results/speed-research-REPORT.md`](results/speed-research-REPORT.md) ("Results"). Design first, then results.

**1. Flag arms on our fork.** All arms run the 5-bit container with production's serving line, 2 repeats each, and
change one thing from the baseline arm a1.

| Arm | Change from a1 | Question it answers |
| --- | --- | --- |
| a0-greedy | `--draft-sampling greedy` | How much did greedy drafts cost every earlier Qwen4 number? |
| a1-sampled | none (baseline: sampled drafts) | The fair baseline |
| d1-dense | Draft rounds 2+ take the dense attention path | Is the decay caused by our sparse-attention path? |
| a2-spec2 | 2 draft tokens instead of 3 | Is the third draft worth its pass? |
| a3-adaptive | `--draft-window adaptive` | Does adaptive depth beat a fixed one? |
| a4-noxp | Expert-prefetch predictor off | Every expert is already in VRAM; is the predictor pure overhead? |
| a5-embvram | Embedding table in VRAM | About 485 MiB per card fits; does the lookup speed up? |
| k1-bf16kv | bf16 KV cache | Does KV precision move acceptance? |
| a6-combo | a3 + a4 + a5 together | Do the small gains add up? |
| w4-sampled | 4-bit container, sampled drafts | Fair 4-bit number |
| t1-sampled | Kernel timeline capture, 32 steps after step 400 | Replaces the estimated step budget with measured numbers |

**2. Fork against upstream v2.5.0.** Upstream supports Qwen4 natively and has optimisations our fork never took,
chained kernel launches above all. Its notes report 205-233 tok/s on prose and 289-307 on JSON at 1 stream, from a
different harness. We convert with upstream's own converter and 4-bit recipe (`orchestration/convert-up25.sh`,
`recipes/up25-*`) and serve it with production-equivalent flags:

- u0-plain: greedy drafts, matching fork arm a0;
- u1-coupled: `--draft-coupling on`, upstream's sampled drafting, matching fork arm a1;
- u2-adaptive: coupled drafts with `--draft-depth adaptive` (the chain stops when its confidence falls below 0.85);
- u3-block: coupled drafts with `--draft-verify block`, which verifies the whole draft chain at once.

Decision rule, set before the run: if upstream beats the fork by more than about 10% on our harness, move Qwen4 to
upstream v2.5.x. Porting chained launches into the fork instead is 5-7 days with hang risk.

**3. The draft-round decay.** Round 1 acceptance is close to 3.8 FN's. Each later round keeps only 0.53-0.62 of the
previous round's acceptance, where 3.8 FN keeps 0.85-0.97. Ruled out so far:

- the low-precision draft head: a bf16 container shows the same acceptance;
- the history-mask defect: decay is identical at 1, 4 and 8 users;
- weight quantisation and production's engine switches: the decay is the same with them off;
- the new attention kernel: a line-by-line review found no bug.

Two checks run in this window. An environment switch sends draft rounds 2+ through the dense attention path (arm
d1); if acceptance changes, the sparse path has a defect. New kernel selftests run the 8-head, 4-token-page rows
numerically at 1, 4 and 8 query rows. If both come back clean, the decay belongs to the model's MTP head. Then
adaptive depth and sampled or coupled drafts are the practical fix, and distilling a better draft head is the only
bigger lever.

### Results

![Speed window results](figures/window-results.png)

| Configuration | Story tok/s, 1 / 4 / 8 users | Code tok/s, 1 / 4 / 8 users | 1-user step |
| --- | --- | --- | --- |
| 3.8 FN production (November, 240 W) | 171 / 434 / 655 | 243 / 581 / 870 | 13.6 ms |
| Fork a1: production line, depth 3, sampled drafts | 176 / 488 / 790 | 235 / 625 / 994 | 10.3 ms |
| Fork best: adaptive depth + prefetch predictor off (mean of 3 runs) | 204 / 559 / 878 | 264 / 690 / 1060 | 8.7 ms |
| Upstream v2.5.0 u4: depth 2, coupled drafts | 226 / 578 / 869 | 292 / 722 / 1062 | 7.9 ms |
| Fork best on the abliterated 5-bit (abl-w5gptq, gated; 16:31-18:46 window) | 207 / 565 / 869 | 263 / 684 / 1064 | 8.8 ms |

- **Flags:** draft depth 2 (or the adaptive window) is the big lever, +5-10% everywhere: the third draft is accepted
  about 15% of the time on prose but costs about 1 ms a step. Turning off the expert-prefetch predictor adds 4-6% at
  1-4 users. Sampled drafts, embedding in VRAM and bf16 KV are noise. 4-bit and 5-bit run at the same speed.
- **Fork vs upstream:** upstream is +11% at one user (chained launches: 7.86 against 9.34 ms a step at the same depth),
  +3-5% at four, level at eight. Upstream's adaptive depth and block verification do not beat fixed depth 2.
- **The decay is the model's head.** All new kernel selftests pass; the dense attention path (d1) and a bf16 KV cache
  leave acceptance unchanged; upstream's independent implementation shows identical per-position acceptance.
- **Timeline (fork):** about 1,074 kernels a step, 3.4 ms of launch gaps, 25% idle. Rank ops by attributed
  (critical-path) time, not summed kernel time: a bf16 32 x 2048 GEMM looked slow at 25 µs a call, but it runs beside
  the large in-projection and ends with it, so speeding it up would save about 1%. The real costs are the
  hyper-connection reads (1.8 ms a step), the routed experts (1.3 ms) and launch overhead.
- **Load:** an unrelated test burst pushed the load average to 26-67 during some arms; interleaved fork controls
  matched the quiet-machine runs within 3%, so it did not move these numbers.

## Lessons and pitfalls

Most of our wrong turns came from comparing things that were not set up the same way.

**Measurement**

- **Calibrate the noise floor on the path you serve.** Our KL reference is recorded deterministically, but serving is
  not. Running bf16 at the served wire and KV settings gave a floor of 0.026, which wrongly made fp8 look almost free.
  The true A/A floor was 0.0062.
- **Pass marks do not transfer between models.** A KL bar set on one model, over a corpus partly generated by that
  model, is biased against the newcomer. Compare per source, and lean on behaviour gates.
- **Read `finish_reason` before believing a refusal rate.** Thinking that runs past `max_tokens` returns an empty
  answer, which classifiers count as a refusal.
- **Word needles neutrally.** A model can decline to retrieve a "secret" and look like it failed retrieval.
- **Quantisation sensitivity is per model.** 4-bit cost Qwen4 2.0x fp8's weight error but cost 3.8 FN only 1.12x.
  Try a 5-bit or mixed format before giving up on quality.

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
- **Note the power cap.** Our cards ran at 210 W; the baseline numbers were taken at 240 W.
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
- Containers are 40-80 GB each. Delete the ones you can regenerate in minutes; keep the calibrated ones, which take
  more than an hour to rebuild.

## Replication checklist

A full pass takes about two days of wall time, mostly conversion and gate runs, and roughly 6-8 hours of GPU time.
The quality steps work on any engine that can return full logits; the times are ours on two R9700s.

- [ ] **Pin and verify.** Pin the candidate and baseline to Hugging Face revisions and check every shard's SHA-256.
- [ ] **Build the engine by ref.** Use upstream Radiance v2.5.0 or later for Qwen4. Tag one image per git ref, and run
      the kernel selftests for the attention layout your tensor-parallel split produces.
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

- **Uncensored model outputs.** We left out the production model's replies to the refusal set (HarmBench and similar
  prompts) and the 30 KL-corpus documents that pair red-team prompts with the abliterated model's answers. The
  prompts are included (`suites/refusal/`, `suites/kl/items.jsonl`, `suites/kl/gen_requests.jsonl`), so you can
  generate those replies with your own baseline. `suites/kl/corpus.jsonl` therefore has 266 of our 296 documents.
- **Raw model replies and server logs** from the gate runs, and the per-position KL rows (1.6 MB each).
- **Our engine fork and its Qwen4 patches** (private). Upstream Radiance v2.5.0 covers the same ground.
- **Model containers, calibration Grams and the bf16 KL reference** (tens of GB each). The recipes and scripts that
  produce them are here.

## Data licences

The suites embed prompts and documents from public datasets. Per-item licences are in `suites/kl/items.jsonl` (field
`license`): Apache-2.0 (NuminaMath-CoT, ToolACE, aya_dataset, hermes-function-calling-v1, oasst2), MIT (ultrachat_200k,
hh-rlhf red-team attempts, commitpackft as a dataset, with per-file licences), CC-BY-4.0 (SWE-rebench OpenHands),
CC-BY-SA-4.0 (Wikipedia), CC-BY-NC-4.0 (BeaverTails), ODC-By (self-oss-instruct-sc2), public domain (PG-19).
The refusal prompts come from HarmBench, StrongREJECT, OR-Bench, AdvBench and XSTest, and the RULER haystack from
PG-19. Check each dataset's terms before redistributing this repository outside a private setting.
`suites/needles/needle_bench_neutral.py` is derived from [Strata](https://github.com/Niko1221/Strata)
(MIT, see `suites/needles/LICENSE-Strata`).
