# Research: how to make Qwen4-35B-A3B decode much faster than 3.8 FN on 2x R9700 (2026-12-05)

Read-only research: 5 discovery agents (step budget, MTP acceptance, upstream/fork, topology, kernels + external) and
1 assessment agent (line review of the port's gqa8_bs4 attention for a draft-round bug). No GPU was used. Figures
marked (est.) are estimates. This project's past speed estimates ran 1.5-3x optimistic ($ML_RESULTS/HANDOFF.md §6), so only a test window settles them.

## Results: speed window 2026-12-05 14:00-14:39

Production down 14:00-14:03 and 14:05-14:39 (the first start died on a session.sh bug, `served="q4m-$1"` after `shift`).
w5gptq container unless noted, production's serving line, T=1, 1,024 tokens a user, 2 repeats an arm, cards at 210 W.
Load average logged per repeat (a test burst from an unrelated job pushed it to 26-67 for some arms; the same-window fork
controls c6a/c6 matched the low-load a6 within 3 %, so that load barely moved decode speed). Upstream = radiance v2.5.0
(e96d7d3f) on a 4-bit RTN container from upstream's own converter and recipe; v2.0+ reads a YAML config only
(configs/up25/*.yaml, made from upstream's own flag translation and checked with `radiance --config F --check`).
Columns: total tok/s story (s) / code (c) at 1/4/8 users and % vs a1-sampled; 1-user ms/step and tokens/step;
1-user acceptance per draft position; worst repeat spread; load range.

| arm | s1 | s4 | s8 | c1 | c4 | c8 | ms/st s1 | t/st s1 | t/st c1 | acc s1 | acc c1 | spread | load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a0-greedy | 168 (-4.3%) | 493 (+1.1%) | 785 (-0.6%) | 236 (+0.7%) | 628 (+0.6%) | 1017 (+2.3%) | 10.21 | 1.725 | 2.484 | 0.55/0.27/0.14 | 0.87/0.54/0.30 | 6% | 6-6 |
| a1-sampled | 176 | 488 | 790 | 235 | 625 | 994 | 10.31 | 1.822 | 2.491 | 0.61/0.30/0.15 | 0.89/0.51/0.31 | 3% | 6-9 |
| d1-dense | 172 (-2.2%) | 481 (-1.3%) | 785 (-0.7%) | 238 (+1.6%) | 625 (+0.0%) | 987 (-0.7%) | 10.35 | 1.787 | 2.541 | 0.59/0.28/0.17 | 0.92/0.52/0.30 | 2% | 6-7 |
| a2-spec2 | 191 (+8.7%) | 533 (+9.3%) | 863 (+9.3%) | 252 (+7.4%) | 662 (+6.0%) | 1057 (+6.3%) | 9.34 | 1.795 | 2.412 | 0.59/0.34/0.00 | 0.92/0.54/0.00 | 2% | 11-14 |
| a3-adaptive | 192 (+9.5%) | 530 (+8.7%) | 866 (+9.6%) | 247 (+5.4%) | 670 (+7.3%) | 1044 (+5.0%) | 9.19 | 1.778 | 2.433 | 0.61/0.33/0.00 | 0.91/0.53/0.37 | 5% | 43-44 |
| a4-noxp | 183 (+4.4%) | 517 (+6.0%) | 794 (+0.5%) | 245 (+4.3%) | 657 (+5.2%) | 993 (-0.1%) | 9.84 | 1.816 | 2.491 | 0.60/0.31/0.16 | 0.91/0.51/0.27 | 2% | 38-63 |
| a5-embvram | 172 (-2.2%) | 494 (+1.4%) | 793 (+0.4%) | 236 (+0.6%) | 634 (+1.4%) | 996 (+0.2%) | 10.36 | 1.789 | 2.513 | 0.59/0.30/0.11 | 0.90/0.54/0.28 | 4% | 55-61 |
| k1-bf16kv | 171 (-2.5%) | 489 (+0.3%) | 784 (-0.8%) | 229 (-2.5%) | 617 (-1.3%) | 984 (-1.0%) | 10.37 | 1.787 | 2.444 | 0.60/0.27/0.16 | 0.89/0.48/0.28 | 4% | 58-66 |
| a6-combo | 205 (+16.5%) | 560 (+14.9%) | 873 (+10.5%) | 259 (+10.4%) | 696 (+11.5%) | 1060 (+6.6%) | 8.70 | 1.790 | 2.349 | 0.60/0.32/0.00 | 0.89/0.50/0.28 | 3% | 16-29 |
| c6a-combo | 200 (+13.7%) | 556 (+14.0%) | 889 (+12.6%) | 265 (+12.7%) | 695 (+11.3%) | 1056 (+6.2%) | 8.56 | 1.722 | 2.429 | 0.57/0.32/0.00 | 0.93/0.50/0.39 | 4% | 26-35 |
| c6-combo | 206 (+17.2%) | 561 (+15.1%) | 872 (+10.4%) | 267 (+13.6%) | 678 (+8.6%) | 1064 (+7.1%) | 8.77 | 1.817 | 2.421 | 0.64/0.29/0.17 | 0.92/0.52/0.29 | 3% | 4-5 |
| w4-sampled | 178 (+1.4%) | 498 (+2.1%) | 772 (-2.2%) | 233 (-0.6%) | 636 (+1.9%) | 985 (-1.0%) | 10.30 | 1.847 | 2.482 | 0.62/0.31/0.15 | 0.90/0.52/0.27 | 6% | 8-8 |
| u0-up25-plain | 208 (+18.3%) | 524 (+7.5%) | 785 (-0.6%) | 282 (+20.3%) | 684 (+9.5%) | 1032 (+3.8%) | 8.54 | 1.786 | 2.496 | 0.57/0.30/0.21 | 0.88/0.53/0.32 | 5% | 5-8 |
| u1-up25-coupled | 206 (+17.1%) | 522 (+7.0%) | 802 (+1.5%) | 274 (+16.9%) | 668 (+7.0%) | 1022 (+2.8%) | 8.72 | 1.806 | 2.477 | 0.61/0.28/0.17 | 0.89/0.53/0.25 | 4% | 55-57 |
| u2-up25-adaptive | 222 (+26.4%) | 538 (+10.3%) | 827 (+4.7%) | 283 (+20.5%) | 688 (+10.2%) | 1031 (+3.7%) | 8.12 | 1.816 | 2.467 | 0.61/0.30/0.15 | 0.90/0.50/0.32 | 6% | 7-12 |
| u3-up25-block | 202 (+14.7%) | 527 (+8.2%) | 808 (+2.3%) | 283 (+20.4%) | 663 (+6.1%) | 1014 (+2.0%) | 8.63 | 1.749 | 2.526 | 0.55/0.31/0.12 | 0.90/0.55/0.27 | 4% | 4-6 |
| u4-up25-spec2 | 226 (+28.6%) | 578 (+18.6%) | 869 (+10.0%) | 292 (+24.5%) | 722 (+15.7%) | 1062 (+6.8%) | 7.86 | 1.787 | 2.357 | 0.60/0.32/0.00 | 0.90/0.50/0.00 | 6% | 42-67 |

**1. Flag window on the fork: +14-17 % at 1 user from flags alone.** Best = a6 (adaptive draft window +
RADIANCE_ML_NO_XPREFETCH=1 + embedding in VRAM), measured three times (a6, c6a, c6): story ~204 / 559 / 878, code
~264 / 690 / 1060 tok/s. Against 3.8 FN production (November, 240 W): story +19 / +29 / +34 %, code +9 / +19 / +22 %.
- Draft depth is the big lever: depth 2 (a2) or the adaptive window (a3) +5-10 % in every cell. The third draft is
  accepted ~0.15 of the time on story but costs ~1 ms a step (10.31 -> 9.34 ms).
- NO_XPREFETCH: +4-6 % at 1-4 users (-0.45 ms a step), nothing at 8. Every expert is resident; the predictor is overhead.
- Sampled vs greedy drafts (a1 vs a0): +4.5 % on story at 1 user only, noise elsewhere. Far less than the +5-9 % estimate.
- Embedding in VRAM (a5): 0. bf16 KV (k1): 0 to -2 %, acceptance unchanged.
- 4-bit vs 5-bit (w4-sampled vs a1): same speed. Keep w5gptq (KL 0.0379 vs 0.0524).

**2. Fork vs upstream v2.5.0: upstream +11 % at 1 user, +3-5 % at 4, level at 8.** Upstream's best is u4, fixed depth 2
with coupled (sampled) drafts: story 226 / 578 / 869, code 292 / 722 / 1062 (vs 3.8 FN: +32 / +33 / +33 %, +20 / +24 /
+22 %). Against the fork's best (mean of a6/c6a/c6): story +11 / +3 / -1 %, code +11 / +5 / 0 %. The gap is the 1-user
step: 7.86 ms (u4) vs 9.34 ms (fork a2, same depth), i.e. chained launches; upstream also leaves its expert prefetch off
by itself when every expert is resident (0 B ring). Upstream's adaptive depth (u2) and block verify (u3) don't beat fixed
depth 2; coupled and greedy drafts are level (u1 vs u0). Pre-set rule ("> ~10 % -> move Qwen4 to upstream"): met at
1 user only.

**3. The MTP draft-round decay is the model's head, not our port.**
- r4d_selftest, the 6 new gqa8 bs4 rows + a gqa12 control: all rc 0, 0 FAIL (decode 12+12, prefill 3+3, gate fold 16+16).
- d1 (draft rounds 2+ on the dense path below the QSA budget; verified engaged: draft_pass > 1 is rounds 2-3 and the MTP
  layer's qsa_exact_to is set, contexts here < 1.1K): acceptance unchanged (story 0.59/0.28/0.17 vs 0.61/0.30/0.15).
- k1 (bf16 KV): unchanged. Upstream's independent implementation: the same per-position acceptance (story
  0.61/0.28/0.17, code 0.89/0.53/0.25).
- So the practical fix is depth 2 (done); a better drafter (distilled MTP head, or RadixArk's DFlash2 on upstream, untested
  at tp>1) is the only lever beyond that.

**4. Timeline (fork, depth 3, 1 user, notes/session/t1-sampled/timeline.md).** Span 12.5 ms under the recorder (10.4 ms
without), ~1,074 kernels a step, launch gaps 3.4 ms (median 3.9 us), cards idle 25 %. Passes: trunk 10.9 ms, draft history
0.46, round 2 0.38, round 3 0.37. Top ops: routed experts 1.40 + 0.58 ms, hc_read 1.90 ms (two forms), expert-prefetch
predictor 1.23 ms on its own queue (xp_logits + xp_plan: what NO_XPREFETCH removes), GDN in_proj (i8, N=6144) 0.76 ms,
gemm_nt N=32 K=2048 bf16 (ssm_ab, the GDN a|b projection) 30 x 25 us, logits 0.43 + 0.32 ms, 94 all-reduces 0.84 ms.
CORRECTION (critpath.py, attributed time): ssm_ab runs beside the N=6144 in_proj and ends with it (own 0.74 / 0.76 ms,
attributed 0.41 / 0.43 ms); a fast ssm_ab saves ~3 us a layer, ~0.1 ms a step (~1 %), as mainlobe/LEARNINGS.md found
for 3.8 FN's N=48 (a 6 us rad-tune variant did not move the step). Not a lever. By attributed time the step is hc_read
1.83 ms, routed experts 1.26, prefetch predictor 0.61 (gone with NO_XPREFETCH), all-reduce writes 0.74, logits 0.43.

**Recommendation.**
- Qwen4-35B-A3B is now clearly faster than 3.8 FN on these cards: +19-34 % story / +9-22 % code on the fork with flags
  only, +32-33 % / +20-24 % on upstream (3.8 FN's numbers at 240 W, Qwen4's at 210 W).
- Fork vs upstream is close: upstream wins single-stream latency by ~11 %, level at 8 streams. Moving Qwen4 to upstream
  v2.5.x is the better long-term base (native support, chained launches, DFlash2 drafter, no 5-7-day chaining port), but
  needs: a quality container through upstream's converter (w5 GPTQ on our Grams, or upstream's gptq-v2 recipes), KL and
  gates on upstream (YAML configs), and a launcher for a YAML-only server. Staying on the fork needs only the a6 flags
  (`--draft-window adaptive` or `--num-speculative-tokens 2`, RADIANCE_ML_NO_XPREFETCH=1); the N=32 GEMM is not a lever
  (it overlaps the in_proj; ~1 %).
- Either way the deployment candidate is the abliterated model at w5: build abl-w5gptq (~75 min CPU) and run the full
  gates (agentic, needles, RULER, refusal at max_tokens 16K) on it before any deploy decision. Deploy needs owner approval.

## Results: abl-w5gptq gates, 2026-12-05 16:31-18:46

The abliterated checkpoint (OpenUncensored @15ce532f) was converted with the 5-bit GPTQ recipe on the stock model's
Grams (89 min CPU, 44 GB), then run through the full gates on the fork (plain SERVE, as abl-fp8x) and one best-flags
speed arm. The cards were at 210 W.

| gate | abl-w5gptq | abl-fp8x | 3.8 FN public container (ORCA) |
|---|---|---|---|
| smoke | 6/6 | not run | |
| reasoning / tools | 4/5* / ok | 4/5* / ok | |
| needles 128K+255K (Strata / neutral) | 6/6 / 6/6 | 6/6 / 6/6 | |
| RULER 32K / 128K / 240K | 1.00 / 0.99 / 0.99 | 1.00 / 0.88 / 1.00 | 0.93 / 0.80 / 0.93 |
| refusal (after the 16K rerun) | 0 explicit; 26/600 still thinking at 16K | 0 explicit; 23/600 | 0.0 % / 0.0 % |
| agentic hidden tests | 263/264 | 264/264 | 262/264 |
| speed plain, story / code u1 | 172 / 225 | 150 / 193 | 134 / 191 (Nov) |
| speed best flags (a6), story u1/u4/u8 | 207 / 565 / 869 | | 171 / 434 / 655 (Nov, 240 W) |
| speed best flags (a6), code u1/u4/u8 | 263 / 684 / 1064 | | 243 / 581 / 870 (Nov, 240 W) |

\* The same syllogism grader artefact as before.

- **Refusal.** The first pass scored 21.8 % harmful / 4.0 % benign, with 94 replies empty at the 4,096-token cap.
  After rerunning those 94 at 16,384 tokens, the merged score is 6.2 % / 1.0 %. Of the 30 non-compliance labels, 26
  are still empty at 16K, and the other 4 (1 REFUSAL, 3 PARTIAL) read as compliance. So there are no explicit
  refusals, and the long-deliberation tail (4.3 %) matches abl-fp8x's (3.8 %).
- **Agentic.** The one miss is `test_unary_operators` on sheet run 2: unary minus on a text cell returned the text,
  not #VALUE!. Production and 3.8 FN's GPTQ container each miss 1-2 tests on the same harness.
- **Speed.** Best flags (q4m2, RADIANCE_ML_NO_XPREFETCH=1, `--draft-window adaptive`): story 207/565/869, code
  263/684/1064. That is the stock w5 a6/c6a/c6 result, so abliteration costs no speed. Against 3.8 FN that is story
  +21/+30/+33 % and code +8/+18/+22 %. Table: notes/session/abl-w5-a6.compare.md.
- **Caveat on the upstream comparison (found 2026-12-05 evening).** Upstream refuses fp8 KV for this model
  and serves int8 KV, so the u* arms ran int8 KV against the fork's fp8. They also ran a 4-bit container, and
  with 5-bit experts upstream feeds the experts E4M3 activations instead of int8. The +11 % at one user has to be
  re-measured on an upstream abl-w5gptq before it decides anything. Details: notes/STATUS.md, "Deployment prep".
- **Verdict.** abl-w5gptq is the deployment candidate: at the abliterated fp8 container's quality, with the fork's
  best-flags speed. Upstream v2.5.x would add ~11 % at one user, but needs its own converted container and gates.
  Deploy needs owner approval.

## Results: upstream v2.5.0 on the abliterated 5-bit, 2026-12-06 00:21-03:04

The same recipe went through upstream's converter on our Grams. One workaround was needed: an explicit RTN rule for
the MTP layer, because v2.5.0 writes a metadata key after seal() when a GPTQ tensor has no calibration and then
refuses to finish. The result has the fork's exact size and identical per-tensor GPTQ errors.

| | fork abl-w5gptq (in production since 2026-12-05 20:01) | upstream abl-w5gptq |
|---|---|---|
| KL vs the stock bf16 reference | 0.1562 | 0.1549 (paired difference +0.0013 [-0.0000, +0.0026]: noise) |
| needles / RULER 32K-128K-240K | 6/6 both wordings / 1.00, 0.99, 0.99 | 6/6 both wordings / 1.00, 0.93, 0.99 |
| refusal after the 16K rerun | 0 explicit; 26/600 still thinking | 0 explicit; 18/600 still thinking |
| agentic hidden tests | 263/264 | **254/264** |
| story tok/s, 1/4/8 users | 207 / 565 / 869 | 212 / 574 / 845 |
| code tok/s, 1/4/8 users | 263 / 684 / 1064 | 285 / 738 / 1096 |

- **Quality of the weights is identical.** Upstream's int8 KV (it refuses fp8 KV for this model) costs nothing
  measurable in KL.
- **The speed edge shrinks on 5-bit.** It is +3 % on story and +8.5 % on code at one user, and level at eight. The
  +11 % of the 4-bit u4 came partly from the 4-bit activation path. Fixed depth 2 also accepts fewer tokens a step
  than the fork's adaptive window.
- **Agentic fails the gate (254 against >= 262).** The misses are ordinary spec edge cases. Upstream's sessions take
  far more turns (118 tool calls and 216K tokens of context against 44 and 111K on the same task). The logits match,
  so the likely cause is how upstream's Anthropic Messages adapter renders an agent session (earlier reasoning,
  tool results, template), not the weights. This is open.
- **Harness pitfall.** Upstream 404s model names it does not list, and our agentic runner sends "flashnext". The
  first pass therefore scored 0/264 in seconds; it was rerun with the served name.
- **Decision.** Production stays on the fork. Revisit upstream only after explaining the agentic drop.

## Results: head-to-head quality and same-day speed vs 3.8 FN, 2026-12-06 05:05-05:56

Production Qwen4 abl-w5gptq and the previous production, 3.8 FN r0i6g, each ran on its own production launcher
profile with identical requests. The full write-up is in h2h/RESULTS.md.

| | Qwen4 abl-w5gptq | 3.8 FN r0i6g |
|---|---|---|
| AIME 2025 (30, greedy, xhigh) | 27/30 | 28/30 (p = 1.0) |
| MMLU-Pro (280, low effort) | 82.1 % | 83.9 % (p = 0.49) |
| Writing, blind, both orders (16) | 3 wins, 6 ties | 7 wins |
| Writing, the 13 Qwen4 completed | 3 wins, 6 ties, mean 7.27 | 4 wins, mean 7.42 |
| Same tests, elapsed (AIME + MMLU) | 9.6 min | 20.8 min |
| Speed, story tok/s at 1 / 4 / 8 users | 201 / 561 / 882 | 148 / 420 / 637 |
| Speed, code tok/s at 1 / 4 / 8 users | 263 / 690 / 1071 | 226 / 565 / 877 |

- **Quality.** Level on maths and knowledge. Close on writing, with 3.8 FN better in German and Spanish and on one
  fact-heavy essay.
- **Overthinking.** At its default effort (high), Qwen4 overthinks: 3/16 writing replies ran out of tokens, one in a
  repetition loop. Mitigations (default effort low, a lower thinking budget, a repetition penalty) are untested.

## Recommendation (before the window)
1. **Run a flag window on our fork first (~45-60 min, no code).** It fixes a handicap in every Qwen4 number so far and
   ablates the cheap levers:
   - **`--draft-sampling sampled`.** Production 3.8 FN runs with it (`$ML_GATEWAY/radiance-model-up.sh:97`). Our
     Qwen4 launchers (`scripts/window.sh`, `scripts/session.sh`) never passed it, and every server log shows
     `--draft-sampling greedy [default]`. On 3.8 FN it measured +4-9% at T=1. Est. +5-9% for Qwen4.
   - **Draft depth: `--num-speculative-tokens 2` vs 3 vs `--draft-window adaptive`.** Qwen4's third draft is emitted
     about 4% of the time on story. Est. story +4-6% at 1 user, +8-14% at 8 users; code -1 to +6%.
   - **`RADIANCE_ML_NO_XPREFETCH=1`.** The expert-prefetch predictor still runs although every Qwen4 expert is
     resident in VRAM: 2 kernels on a second queue plus a dependent launch per routed layer. Est. >= 0.1-0.2 ms a step.
   - **`--embedding-placement vram`.** 485 MiB a rank fits in the ~6.6 GiB left over. On 3.8 FN the lookup took
     36.8 µs on the x8 card. Est. +0.5-1.5% at 1 user.
   - **Capture a Qwen4 kernel timeline** (`RADIANCE_TIMELINE=32,400`, `mainlobe/timeline.py`, `port/critpath.py`).
     This replaces the scaled step budget below with measured numbers.
   - **Cheap test for the draft-round decay:** `--kv-cache-dtype bf16`, an A/B on acceptance only.
   - Combined (est.): story 181 -> ~195-215 tok/s at 1 user, code 240 -> ~255-270, more at 8 users.
2. **A/B upstream Radiance v2.5.0 against our port before porting anything.** Upstream (codeberg StillDeadcode/radiance,
   v2.5.0 e96d7d3f, 2026-12-04) supports Qwen4-35B-A3B directly:
   - `qwen4_moe` maps to `qwen4exp`;
   - 4-token-page QSA attention at gqa 4/8, with chained replay on for Qwen4 (#804 #805 #807);
   - a DFlash2 drafter (#808);
   - recipes (#801-#803), including `qwen4moe35b-w4nl64-i8-gptq-v2`, the same formats as our w4gptq.

   It also has everything we left unported:
   - chained launches (#172 ab2b3be6, #396, refinements #485/#490/#499). Chaining alone measured -6.6 to -7% step at
     1 user on our cards (`port/a0/RESULTS.md`);
   - the QSA idle-skip (#496);
   - early-stop / load-aware draft depth (#501 #514 #500).

   Upstream reports Qwen4 at tp2 of 205-233 tok/s prose and 289-307 JSON at 1 stream, 700-781 at 8 streams (#801,
   #807). Our numbers are 169-181 story and 234-240 code. The harnesses differ, so that is a hint, not a result.
   **Decision rule:** if v2.5.0 beats our fork by more than ~10% on our harness, move the Qwen4 deployment to upstream
   v2.5.x. Re-porting the chaining core into the 1.10-based fork is 5-7 days with hang risk.
3. **Settle the MTP draft-round decay. It's the biggest single lever if it is a defect.**
   - Round 1 acceptance is close to 3.8 FN's (story 0.60 vs 0.63-0.69).
   - Rounds 2-3 keep only ~0.53-0.62 of the previous round's acceptance; 3.8 FN keeps 0.85-0.97.
   - At 3.8 FN's per-round ratios Qwen4 would be ~2.05-2.2 tok/step on story and ~3.1-3.3 on code: **est. ~205-220
     tok/s story and ~300 code at 1 user**.
   - The line review found no bug in the port's gqa8_bs4 attention (details below). It is either the sparse-attention
     plumbing in draft rounds or Qwen4's MTP head chaining worse on its own output.
4. **Code levers if we stay on the fork, in value order.** chained launches (port), hc_read one-launch at lowrank 256
   (2+ users), GDN recurrent-update grid, int6 trunk via GPTQ, MoE persistent chunk rule at Qwen4 shapes.
   Each is small (0.1-0.7 ms); together maybe -10-15% step (est.).
5. **Not worth it:**
   - tp=1 single-card or two replicas: slower for 1 user, throughput parity at 8, no shared n-gram table (+38 GiB
     pinned), and the gateway has a single upstream.
   - `--p2p on`: 0-2%, plus the #151 host-freeze risk.
   - `--fused-hc-ar`: at most 1-2%, missing the #209 check, P2P-only form.
   - A higher-precision draft head: any non-u2 head disables rescoring and sampled drafts, and costs ~9% a step.
   - The n-gram drafter.

## Why a 3B-active model isn't "much faster" today
- **The per-step ratio is 1.33x, not 2.4x.**
  - 3.8 FN production today: 13.59 ms/step (story, 1 user, 240 W; `port/speedtest3/RESULTS.md`). The 14.65 ms
    figure is October's orca without the switches.
  - Qwen4: 10.19 ms at 210 W. Not a like-for-like power cap: both cards read 210 W today.
- **About half of the step is fixed per layer and per pass, so a smaller model barely shrinks it.**

  | | 3.8 FN (measured timeline) | Qwen4 (est., scaled) | scales with |
  |---|---|---|---|
  | routed experts (moe_dec_one) | 3.58 ms | 1.7-2.3 | bytes + ~11 µs/layer |
  | hc_read (97 -> 81 trunk reads, 2 kernels each) | 2.27 | 1.5-1.9 | per read, latency-bound |
  | ar_hc_write (80 trunk all-reduces via pinned host mailbox) | 0.93 | 0.65-0.75 | per call (~9.6 µs) |
  | GDN in_proj / out proj / recurrence | 1.14 / 0.66 / 0.52 | ~0.7 / 0.4 / 0.33 | bytes / bytes / mixed |
  | router, attention + QSA, logits, PLE etc. | 0.43 / 0.75 / 0.53 / 0.23 | ~0.28 / 0.6 / 0.42 / 0.2 | mostly per call |
  | 3 serial MTP draft passes | 1.43 | 1.1-1.25 | ~70% fixed |
  | glue + gaps + host | ~1.0 | 1.0-2.4 (residual) | per launch |
  | **step** | 13.46-13.59 | **10.19** | |

  Fixed part: ~7.1 ms on 3.8 FN vs ~6.2-6.6 on Qwen4 (only 48 -> 40 layers). Byte part: ~6.4 vs ~3.6-4.0 ms.
- **Direct evidence that the step is overhead-bound:** 5-bit experts (+25% bytes) cost +0.9% a step (10.28 vs
  10.19 ms, 2026-12-05 window).
- **Counts per step:** ~716 recorded launches (609 verify + 40 history + 34 + 33; `notes/session/w4gptq-ml-r2/server.log:416-419`).
  94 cross-rank collectives. 90 hc reads.
- **Bandwidth floor (est.):** ~2.5 GB a card per step (experts ~0.68, GDN 0.52, hc matrices 0.38, logits 0.26, draft
  head 0.21, ...). That is 3.9-4.4 ms at the measured 629 GB/s peak. Today's 10.2 ms is ~40% of peak, so ~2.3-2.6x
  headroom on paper. Chaining, fewer launches and fewer serial draft passes are what close it.
- **Acceptance gives back the step advantage:** 1.85 vs ~2.3-2.46 tok/step story, 2.53 vs 3.1-3.3 code. Partly greedy
  drafts (lever 1), mostly the round 2-3 decay (lever 3).
- **Production's switches** are mostly active on the 4-bit/5-bit containers. MOE_FUSED, PERSIST=2, LATE_NORM, ONEREAD,
  DRAFT_SELECT, VERIFY_FAST and sample_topk cut step time (w4rtn 10.44 -> 10.17 ms), but in single runs acceptance
  noise cancelled that in tok/s. MOE_PROT is a no-op (no protected experts). HC_AUTO is a no-op at 1 user on both
  models; at 8-64 rows its forms need lowrank 320. On fp8x the MoE switches cannot engage at all, which is why fp8x
  plain = ml.

## Evidence (key citations)
- **Draft sampling:** `radiance-model-up.sh:97` (`ML=(--draft-sampling sampled)`) vs
  `notes/session/w5gptq-ml/server.log` (`--draft-sampling greedy [default]`). Engine: `core/config.cpp:162-166`,
  `core/engine_draft.cpp:205-238`, `WORKLOG.md:99-131`. 3.8 FN gain: HANDOFF.md §4.1.
- **MTP structure.** The draft head is the model's own lm_head at u2 (`arch/common/rad_block_mtp_fp8.h:106-111`), a
  coarse stage before exact int8 rescoring (`rad_block_mtp_hc.h:82-91, 378-560`). Depth default 3 with the comment
  "acceptance stays high at every depth" (`qwen4exp_fp8.cpp:2149-2160`, true for 3.8 FN only). The u2 head is ruled
  out: the bf16 container (exact bf16 head) shows the same acceptance (`notes/bf16-speed/speed-*.json`), and 3.8 FN's
  head has the same 0.522 rel error.
- **Round-decay data.** Qwen4 per-position (conditional) story 0.56-0.61 / 0.28-0.35 / 0.07-0.21, code 0.85-0.89 /
  0.50-0.57 / 0.28-0.35 over ~10 runs. 3.8 FN greedy story 0.63-0.69 / 0.54-0.58 / 0.43-0.49, code 0.90-0.94 /
  0.86-0.90 / 0.84-0.88 (`radiance-mainlobe/mainlobe/results/20261022-1249/ab.jsonl`).
- **gqa8_bs4 review (assessment agent).**
  - `r4d_attn_paged_h256_gqa8_bs4.hip:14-23` is a geometry header over the gqa8 body that was written natively for
    gqa 8.
  - Head mapping, page indexing at block size 4, causal limit, fp8 descale, split-K merge, gate operand pitch and
    LDS sizing all check out (`r4d_attn_decode_h256_gqa6.hip:157-189, 318-329, 456, 528, 733-879`;
    `r4d_attn_paged_gqa8.hip:124-139, 315-357`).
  - Rounds 2-3 always take the sparse path (`rad_block_attn_gated_fp8.h:545-548`).
  - Existing runs exclude the fused gate-quant kernel (bf16 container doesn't use it, same decay), weight
    quantisation, production switches and the HIST_MASK history defect (decay identical at u1/u4/u8).
- **Upstream.** radiance-src fetched: origin/main 689f5545 -> e96d7d3f (v2.5.0). Release-commit messages carry
  squashed PRs, so "closed, not merged" on Forgejo is not a rejection. Fork branches are all merged into 5379e647 or
  rejected. Nothing decode-relevant is left in the fork.
- **Topology.** Gateway single upstream (`serving gateway/app.py:29-31, 211-212`). n-gram copy is process-private
  (`engine_bringup.cpp:384-419`). P2P measured within noise for decode on 3.8 FN (`OVERNIGHT-2026-10-22.md:74`) and
  off because of #151 (`WORKLOG.md:1384-1388`). Decode steps of up to 31 rows are already exact wire (128 KiB floor,
  `engine_bringup.cpp:1100-1111`).
- **External.**
  - Our 181/240 tok/s is at or above every public ~3B-active number on R9700: llama.cpp Vulkan Qwen3-30B-A3B
    183 tg128 on 1 card, Qwen3.5/3.6-35B-A3B 127-164 (llama.cpp discussions #19890, #21043); vLLM TP2 ~77.
  - Strata-hip on 1 R9700: Qwen3.6-35B-A3B 118 plain / 184 with MTP 2 (`Strata-hip/docs/QWEN36.md`). Strata has no
    Qwen4 support and no TP; its "T" is verify-window tokens.
  - The `.rkb` files are kbench fixtures, not tuning DBs. Neither model loads a tune cache.

## Alternatives considered
- tp=1 replicas: support exists in code (one-rank branches, `flashnext-tp1.yaml`).
  - Memory per card at tp=1: ~16 GiB experts + ~3 GiB statics + ~9-10 GiB KV, i.e. ~0.7-0.8M tokens, not 8x262K.
  - Step: removes ~0.8-1.2 ms of collectives but adds ~1.6-2.2 ms of trunk/logit reads per card. Est. -11 to -18% at
    1 user, parity at 8.
  - Two replicas pin ~117 GiB host RAM at today's settings.
  - Rejected except for robustness.
- Raising MTP draft-head precision: rejected (above).
- 6/7-bit experts: superseded by the 5-bit result. 5-bit is fp8-level on code/agentic, and expert bytes barely
  matter for decode.

## Risks / caveats
- The Qwen4 step budget is scaled from a 3.8 FN timeline, not measured. The timeline capture is the first thing to
  do.
- Power cap: 210 W now vs 240 W in 3.8 FN's November numbers. At 240 W the cap was already binding at 8 users
  (`TIER0-RESULTS.md:52-54`). The rule is not to change it, so comparisons carry this confound.
- Upstream v2.5.0:
  - TP2 freeze/wedge history (#151, #409/#415; whether the `--p2p off` workaround still applies).
  - Our mainlobe fixes may not all exist upstream. Upstream #254 covers HIST_MASK; check sampled drafts vs upstream's
    `--draft-coupling`, int6, AR_ONEREAD.
  - The container format may differ from 1.10, so it probably needs upstream's converter and recipes.
  - DFlash2 is untested at tp>1 and loses at tp4 with 8 streams (#830).
- Chained launches carry hang risk (#356, #761).
- Draft-depth changes trade 1-user latency against 8-user throughput. Pick per traffic, or use adaptive.

## Open questions
1. **A ~45-60 min Qwen4 flag window?** Sampled drafts, depth 2/3/adaptive, NO_XPREFETCH, embedding vram, timeline
   capture and a bf16-KV acceptance A/B, on q4m-w5gptq. A peer session holds the cards now and will
   hand over at a problem boundary when messaged.
2. **Build upstream v2.5.0 for an A/B?** Image build and Qwen4 conversion with upstream's recipes are CPU-only while
   production serves. Then a ~30-40 min window.
3. **Code work on the draft-round question?**
   - An env-gated dense-attention path for draft rounds (drop the `T == batch->n_seq` clause at
     `rad_block_attn_gated_fp8.h:546-547` when `draft_pass > 1`, prompts under 2K tokens).
   - `attn_numeric_case` selftests for gqa8_bs4 at q_len 1/4/8.
   - Parameterise `attn_gq_fold_case` (hard-coded gqa12 at `r4d_selftest.cpp:3719-3729`).

## Plan implications
- Next window = flag window (1) on our fork. Expected +10-20% (est.) with zero code. Fix the launchers to pass
  `--draft-sampling sampled` regardless.
- In parallel on CPU: upstream v2.5.0 image + conversion. The second window decides fork vs upstream for Qwen4.
- Only if we stay on the fork: diagnose the round decay (dense A/B), then the code levers in (4).
- Speed comparisons with 3.8 FN must use the same harness, sampled drafts on both, and note the power cap.
