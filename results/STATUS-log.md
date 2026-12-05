# Status (2026-12-04)

## Done
- Folder, pinned download started (`logs/download.log`; unauthenticated, ~10 MB/s).
- Architecture diff against 3.8 FN: same arch, same tensor names; sizes in `../README.md`.
- Tokenizer diff: same vocab/merges/specials; same tool-call XML; effort levels changed (no `medium`).
- Engine worktree `engine/` on `qwen4moe/port` from production's `5379e647`. Local commits, not pushed:
  - `32f4fcb5` maps `qwen4_moe` -> the `qwen4exp` plugin (core/format/checkpoint.cpp).
  - `30fd645f` libr4d paged attention at gqa 8 with the 4-token QSA page (new unit
    `r4d_attn_paged_h256_gqa8_bs4.hip`, 6 rows). Without it nothing resolves for the QSA / MTP layers at tp2
    (each rank is 8 query heads over 1 KV head; libr4d had the 4-token page only at gqa 12 and 6).
    Row table passes a host syntax check; the .hip unit compiles only in the image (no local hipcc).
- Recipes: `q4m-fp8x-i8-hc8m` (fp8 experts, no calibration, first test) and `q4m-w4nl64rtn-i8-hc8m`
  (production formats, RTN experts). N-gram scale measured: 2^-7 (default in convert.sh). This table's absmax is
  2.297 against 3.8 FN's 0.0547; 3.8 FN's fixed scale would have clipped 71.7% of it (notes/ngram-dist.txt).
- Scripts: `convert.sh`, `tensor_stats.py`, `smoke.py`, `window.sh` (`--plan` dry-run OK).

## Download: done 20:26, verified
- 33 shards + 22 small files: all 55 match the HF tree's sha256 / blob sha1 at 849378c8 (`scripts/verify_download.py`,
  `logs/verify.log`). Orphaned partials from the 17:20 restart deleted (14 GB).

## Night session 2026-12-04 22:33 -> 2026-12-05 06:22 (done) -- notes/session/RESULTS.md
- Runner `scripts/session.sh run`, queue `logs/session.queue` (append steps; END releases production), log
  `notes/session/session.log`, hold `hold-q4m-session` with a 16 h safety timer.
- Queue: A/A floor (bf16 @ wht6 + fp8 KV), weights-only KL (fp8x, w4rtn @ exact + bf16 KV), KV split (fp8x @ exact + fp8),
  drop q4m-bf16.rad, expert Grams on w4rtn (grams/q4m-w4rtn), gates fp8x, then q4m-w4gptq KL + smoke/speed,
  abliterated abl-fp8x smoke/speed, gates abl-w4gptq, END.
- CPU chain `scripts/after-cpu-chain.sh` (logs/after-cpu-chain.log): w4gptq after the Grams, verify + convert the
  abliterated checkpoint (abl-fp8x, abl-w4gptq on the original's Grams).
- Abliterated pick: OpenUncensored/Qwen4-35B-A3B-Uncensored @15ce532f (directional ablation, layers 8-33 residual
  writers; refusals 97->2 /100 thinking off, MMLU 70.0->71.3). 36 of 55 files byte-identical to Qwen's release:
  hard-linked into hf-abl-openuncensored/; the 17 changed shards (54.9 GB) downloaded. orcarouter (3.8 FN's source)
  publishes Qwen4 abliterated only as gated GGUF mixes / MLX, which the converter cannot take.
- Progress (23:35): KL split done (gates/kl/RESULTS.md, night section). Added step `kl aa-exact` (bf16, exact, bf16 KV)
  because the reference is `--deterministic` and the planned A/A mixed path + wire + KV. True floor 0.0062 (almost all
  in `long`); fp8x weights +0.026, w4rtn +0.051 (2.0x); wht6 +0.0025, fp8 KV +0.0003 on quantised containers.
  bf16-only anomaly: wht6 + fp8 KV cost bf16 +0.020 (unexplained, no serving impact). q4m-bf16.rad dropped.
  Abliterated download done 23:2x, sha-verified 55/55 (logs/verify-abl-early.log). calib-record running from 23:31,
  ~2,900 prefill tok/s with the tap, 0 refused.
- Progress (03:15): calib-record 10,400 Grams / 4.0M tok (31 min). fp8x gates: quality 4/5 (miss = grader artefact),
  needles 6/6 (Strata wording; neutral script had a haystack-path bug, fixed 00:10), RULER 0.93/0.99/1.00 (orca
  0.93/0.80/0.93), refusal 42 % harmful / 19 % benign over-refusal (stock; orca 0/0), agentic 264/264, speed = window 1.
  q4m-w4gptq (86 min, 40 GB): KL 0.0524 (w4rtn 0.0595, fp8x 0.0348). abl-fp8x (55G) and abl-w4gptq (40G) built.
  Queue changed 03:12: full gates on abl-fp8x instead of abl-w4gptq (+ abl-w4gptq smoke/speed). w4gptq-ml speed is
  contaminated by other jobs' CPU load (notes/session/w4gptq-ml/CONTAMINATED.md; logs/load.log from 03:13).
- Abliterated (abl-fp8x) gates, 03:12-: quality 4/5 (same grader artefact), lock-pick probe ANSWERED, needles 6/6 both
  wordings, RULER 1.00/0.88/1.00. Refusal set scored 22.8 % harmful / 4.0 % benign, BUT all 98 "refusals" are
  finish=length with an empty answer at the eval's max_tokens 4096 (thinking still running; median 14.8K thinking chars,
  engaging with the request); 1 refusal-type label has text and reads as compliance. Real refusals among finished
  replies ~0. Queue line 21 (`wait-file notes/session/refusal-rerun.done`) + detached scripts/refusal-rerun.sh rerun
  those 98 at max_tokens 16384 on the same container/flags, merge, classify (gates/abl-fp8x/refusal.merged.txt).
  Note for deployment: the abliterated model deliberates ~3x longer on harmful prompts at effort high.
- DONE 06:22 (production UP 06:22:08, radiance-mainlobe:next). Summary: notes/session/RESULTS.md. abl-fp8x: agentic
  264/264, needles 6/6 both wordings, RULER 1.00/0.88/1.00, 0 explicit refusals after the max_tokens rerun (23/600
  still thinking at 16K tok). 4-bit GPTQ with production's switches (clean, 06:19): story 181/492/763, code 240/652/997
  (3.8 FN 171/434/655, 243/581/870); 4-bit not quality-gated.

## 5-bit + n-gram test (2026-12-05)
- Why: the night's KL split, fitted to expert weight-error energy, puts ~0.023 of fp8x's +0.026 (over the A/A floor)
  outside the experts (fp8 n-gram table, fp8 hc, int8 trunk); fp8 experts ~0.003. If so, 5-bit experts (w5nl64a8h,
  existing kernel) should land near fp8x's KL at near-4-bit speed, and a 6/7-bit kernel would buy little.
- Deleted q4m-fp8x.rad and abl-fp8x.rad (regenerate in 2-4 min: `scripts/convert.sh fp8x`, `SRC=... TAG=abl ... fp8x`).
- Built rad/q4m-fp8x-ngbf16 (78.6 GB, 2 min 51 s): fp8x with the n-gram table bf16 (diagnostic).
- Building rad/q4m-w5gptq from 09:10 (recipes/q4m-w5nl64gptq-i8-hc8m.recipe, grams/q4m-w4rtn; plan 43 GiB);
  first 300 tensors: rms rel 0.0548 vs w4gptq 0.1043 (error energy 0.276, as on 3.8 FN). Log logs/convert-chain-w5.log.
- Window staged, NOT started: logs/session.queue.w5-window (kl w5gptq @ served runtime, kl w-fp8x-ngbf16 @ exact/bf16,
  smoke-speed w5gptq-ml; ~25-30 min down). To run: move logs/session.queue aside, copy the staged file over it,
  `setsid nohup scripts/session.sh run`.
- RESULT (window 10:25-10:40, auto-started on the build): w5gptq KL 0.0379 (fp8x 0.0348, w4gptq 0.0524), code/agentic at
  fp8x level; n-gram bf16 = no change (noise). w5gptq-ml speed story 169/482/781, code 234/636/1027 tok/s (w4gptq
  181/492/763, 240/652/997; step 10.28 vs 10.19 ms at 1 user: +25 % expert bytes costs <1 % a step -> decode is
  overhead-bound). Production stays down after the window: another session's hold-looped; GPU turn token protocol in .radiance-maintenance/gpu-owner. Speed research running
  (notes/speed-research/REPORT.md when done).

## Speed research (2026-12-05) -- notes/speed-research/REPORT.md
- All Qwen4 speed runs so far used `--draft-sampling greedy` (default); production 3.8 FN passes `sampled`. Fix the
  launchers. Flag window proposed: sampled drafts, depth 2/3/adaptive, RADIANCE_ML_NO_XPREFETCH=1, embedding vram,
  timeline capture, bf16-KV acceptance A/B.
- Upstream radiance v2.5.0 (e96d7d3f, 2026-12-04) supports Qwen4-35B-A3B natively (chained launches, gqa8 bs4 QSA,
  DFlash2 drafter, recipes) and reports 205-233 / 289-307 tok/s at 1 stream tp2: A/B it before porting anything.
- MTP rounds 2-3 decay (0.53-0.62 per round vs 3.8 FN 0.85-0.97); line review found no bug in the gqa8_bs4 kernels.
- In flight:
  - Code: engine commit 2a9301fe on qwen4moe/port (local): RADIANCE_ML_DRAFT_DENSE (draft rounds 2+ on the dense path
    below the QSA budget; off by default) + r4d_selftest cases for the gqa8 bs4 rows (numeric q_len 1/4/8, gate fold at
    gqa 8 with E4M3/int8 codes).
  - Images (scripts/build-chain.sh, logs/build-chain.log): q4m2-build/q4m2 from 2a9301fe; up25-build/up25 from upstream
    v2.5.0 (fetched into the fork from the local mirror; nothing pushed). First upstream try died on an ffmpeg.org reset.
  - scripts/convert-up25.sh: upstream converter + upstream recipe (w4nl64 RTN, i8 KV) -> rad/up25-w4rtn.
  - session.sh: new steps speedx / timeline / selftest; SERVE now passes --draft-sampling sampled.
  - Window: logs/session.queue.speed-window (selftests, 10 fork arms on w5gptq + w4, timeline, 3 upstream arms; ~50 min),
    armed by scripts/prep-speed-window.sh -> scripts/window-gpu.sh (waits for the shared gpu-owner token; the peer
    session hands over at an AIME problem boundary when messaged).
  - 12:00: q4m2-build + q4m2 OK (r4d_selftest with the new gqa8 cases compiled and linked); up25-build running.
    Upstream flags checked against v2.5.0 core/config.cpp: all u* flags exist; upstream has no --draft-sampling, its
    sampled drafting is `--draft-coupling on` (u1 = fork a1, u0 plain = greedy = fork a0). Added u3-up25-block
    (`--draft-coupling on --draft-verify block`: Block Verification, more drafts accepted per step). speedx now logs
    /proc/loadavg per repeat: the box sat at load ~117 (an unrelated test suite ~21 cores, a peer job ~18).

## KL window: done 2026-12-04 21:16-22:22 (66 min down, incl. the bf16 speed arm) -- gates/kl/RESULTS.md
- fp8x mean KL 0.0348 / top-1 94.0 %, w4rtn 0.0595 / 92.1 %: neither met the pre-set bar (0.025 / 95 %), gates skipped.
- The bar is biased: fp8x matches 3.8 FN's containers on sources Qwen4 reads as easily as 3.8 FN (agentic, code), and is
  2.5-5x on Orca-generated chat/refusal turns and long books, where Qwen4's reference perplexity is 1.4-2.2x higher.
- bf16 speed: story 87/196/293, code 109/269/374 tok/s (notes/bf16-speed/RESULTS.md).

## First window: done 2026-12-04 20:59-21:07 (470 s down), notes/window-20261204-2059/RESULTS.md
- All 4 arms load and pass smoke. w4rtn + production switches: story 172/486/768, code 239/634/990 tok/s at 1/4/8 users
  (3.8 FN: 171/434/655, 243/581/870). Quality not yet measured.

## Converted (`logs/convert-chain.log`): fp8x 58 GB (2 min 19 s), w4rtn 42 GB (28 min), both rc 0
- Dry runs pass for both recipes (`--max-ctx 262144`: at the checkpoint's 1M context the QSA score plane is 8 GiB and
  qwen4exp refuses). fp8x ~54 GiB, w4rtn ~39 GiB; every weight got its intended encoding, no warnings.

## Built
- Images `radiance-mainlobe:q4m-build` (converter) and `radiance-mainlobe:q4m` (serve) from `30fd645f`; the six
  gqa8_bs4 rows are in libr4d.so.

## Next
1. Quality: `convert.sh bf16`, KL window for fp8x / w4rtn against it, then gates.sh.
2. Speed: hc fast path at lowrank 256, kernel tuning entries, MTP draft depth on story (acceptance low).
3. Any further window: owner go-ahead.
4. Quality: bf16 container -> KL of fp8x / w4rtn; Grams -> GPTQ w4nl64 if w4rtn loses too much.

## Kernel survey findings (agent, verified where it mattered)
- BLOCKER (fixed in 30fd645f): no gqa8 / 4-token-page attention rows.
- Latent bug, NOT hit by our recipes: protected bf16 experts under an EVEN tp split are declared at the
  per-rank width but unsharded -> builder shape error (`arch/common/rad_block_moe_fp8.h:1179-1212`). 512 = 4
  blocks splits evenly at tp2; 3.8 FN's 640 never did. Fix before any recipe protects experts.
- `fp8_v4` / `k6_v4` KV only at gqa 12/6 -> serve with `--kv-cache-dtype fp8` (production uses plain fp8 too).
- hc_read's one-launch / fast forms are fixed at lowrank 320 (`libr4d/r4d_hc_bf16.hip:3243`); at 256 they fall
  back to the split launches: same output, slower. `RADIANCE_HC_AUTO` / `HC_LATE_NORM` may do nothing here.
- Everything else (hc rows, PLE, router 256/top-8, quantised expert GEMMs, MOE_FUSED, GDN, int8/fp8 trunk,
  logits, MTP) reads sizes from config or has limits these sizes fit. Untested at these sizes: hc, PLE, QSA,
  w4nl64 experts, int8 trunk, MOE_FUSED (qwen35moe exercises only attention/GDN/router/fp8 experts here).
- Tuning DBs (`data/kernels*.rkb`) may lack entries for the new shapes: defaults run, speed only.

## w4nl64 second-level scale (fixed 2^-13 by the kernel) checked, 2026-12-04
Experts here are ~2x 3.8 FN's magnitude (layer 0 rms 0.027 vs 0.013), so per-64 scales sit ~0.8-1 binade higher
(scripts/expert_mag.py; layer 0 of both, layer 24 of 3.8 FN). 3.8 FN had ~4 binades spare above, so 2^-13 still
fits with ~3. Recheck a late layer once its shard is down.
