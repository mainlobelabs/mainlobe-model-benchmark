# Study: Qwen4-35B-A3B vs Qwen3.8-Flash-Next (December 2026)

Can Qwen4-35B-A3B replace our production model, an abliterated Qwen3.8-Flash-Next, on two AMD R9700s? It did:
the abliterated 5-bit GPTQ container went live on 2026-12-05. This folder holds the study's write-up, recipes,
configs, scripts, figures and raw results. The method, suites and pitfalls are in the [main README](../../README.md).
Paths in backticks are relative to the repository root unless they start with `scripts/`, `recipes/`, `configs/` or
`results/`, which are in this folder.

| Folder | What is in it |
| --- | --- |
| [`recipes/`](recipes/) | Radiance quantisation recipes for each container we built |
| [`configs/`](configs/) | Serve configs for the upstream Radiance v2.5.0 speed arms |
| [`scripts/`](scripts/) | Conversion, image-build and window-prep scripts for this study (written for our box) |
| [`results/`](results/) | KL runs and bootstraps, gate scores, per-arm speed JSON, the head-to-head, our running notes |
| [`results/optimisation/`](results/optimisation/README.md) | The post-deployment study: thinking budget, output length, effort levels, 512K/1M context, memory |
| [`figures/`](figures/) | The charts in this README |

## What we compare and why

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

**Decision rule.** The suite's own: [KL, then behaviour gates, then speed](../../README.md#how-a-candidate-is-judged).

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
| Inference engine | [Radiance](https://codeberg.org/StillDeadcode/radiance): our fork [mainlobe-rdna](https://github.com/mainlobelabs/mainlobe-rdna) (tags `qwen4-35b-a3b-2026-12` and `qwen3.8-fn-2026-11`), plus upstream v2.5.0 (e96d7d3f) | Upstream v2.5.0 supports Qwen4-35B-A3B natively; start there |
| Model file | RAD2 container made by `rad-convert` from the Hugging Face checkpoint and a recipe | One container per variant; conversion is CPU-only |
| Packaging | One Docker image per git ref: a `-build` image (converter, selftests) and a serve image | Pin images by ref so every arm is reproducible |
| Server | OpenAI-compatible HTTP server (plus Anthropic `/v1/messages`), `/health` endpoint | Any harness that speaks the OpenAI API works |
| Parallelism | `--tp 2` with a 6-bit all-reduce wire (`--tp-wire wht6`) | Measured cost of the wire: +0.0025 KL |
| Placement | `--placement expert_tiered`, n-gram table in host RAM | Hot experts in VRAM, cold ones in a host pool |
| KV cache | fp8 on our fork, int8 on upstream for this head layout | fp8 KV cost +0.0003 KL, which is noise |
| Speculative decoding | The model's own MTP head, 3 draft tokens, sampled drafts | Drafting mode matters a lot; see [Lessons](../../README.md#lessons-and-pitfalls) |

Production's serving line at the time (before the optimisation study), which every Qwen4 speed arm reuses unless an
arm overrides a flag:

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
page. At tp2 each card holds 8 query heads over 1 KV head, a combination the fork's kernel catalogue lacked. Both are on the
fork's `main` branch; upstream v2.5.0 has both natively.

## Model variants and conversion

We built one container per quantisation choice and changed only the routed experts between them. 5-bit GPTQ experts
came out best: near-fp8 quality at 4-bit speed. Recipes are in [`recipes/`](recipes/); conversion scripts in [`scripts/`](scripts/).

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

## KL divergence against bf16

KL divergence from the model's own bf16 output is our cheapest, most sensitive quality signal. It only means
something above a measured noise floor, which for Qwen4 is 0.0062. Corpus and scorer: [`suites/kl/`](../../suites/kl/).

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

## Behaviour gates

The abliterated Qwen4 matched or beat production on every behaviour gate, both at fp8 and at 5-bit GPTQ, the speed
format (gated 2026-12-05). The 4-bit containers were never gated: 5-bit runs at the same speed with lower KL, so the
4-bit containers were dropped. All suites run against an OpenAI-compatible endpoint; see
[`suites/README.md`](../../suites/README.md).

| Gate | Qwen4 fp8x (stock) | Qwen4 abl-fp8x | Qwen4 abl-w5gptq | 3.8 FN, public container† | 3.8 FN production‡ |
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

† The public Radiance container of the same abliterated 3.8 FN, our October 2026 baseline. Our running notes in
`results/` label this column "orca (prod)"; it is not the container production served.

‡ The container production served from 2026-10-25 to 2026-12-05: 4-bit GPTQ experts and an INT6 GPTQ trunk, gated
2026-10-25. Its RULER miss is the common-word subtask alone (5 items); multi-key needles and variable tracking scored
1.00 at every length.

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

## Speed before the window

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
different harness. We convert with upstream's own converter and 4-bit recipe (`scripts/convert-up25.sh`,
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
