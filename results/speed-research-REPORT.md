# Research: how to make Qwen4-35B-A3B decode much faster than 3.8 FN on 2x R9700 (2026-12-05)

Read-only research: 5 discovery agents (step budget, MTP acceptance, upstream/fork, topology, kernels + external) and
1 assessment agent (line review of the port's gqa8_bs4 attention for a draft-round bug). No GPU was used. Figures
marked (est.) are estimates. This project's past speed estimates ran 1.5-3x optimistic ($ML_RESULTS/HANDOFF.md §6), so only a test window settles them.

## Recommendation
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
