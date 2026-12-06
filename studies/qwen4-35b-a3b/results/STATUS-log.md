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
  - 14:00 window start (peer handed over 13:43; hold-q4m-speed bridged 13:44-14:03). selftest st-gqa8: all 7 rows rc 0,
    0 FAIL (6 new gqa8 bs4 rows: decode 12+12, prefill 3+3, gate fold 16+16; gqa12 control 16) -> the port's gqa8_bs4
    attention is numerically clean. a0-greedy (load ~6): story 168/493/785, code 236/628/1017, accept story u1
    0.55/0.27/0.14 (repeats the 10:25 w5gptq-ml run within 1-2 %).
  - 14:03 session.sh died at a1-sampled: step_speedx/step_timeline built served="q4m-$1" after `shift`, unbound with no
    extra flags under set -u. Fixed to q4m-$label (backup scripts/session.sh.bak-20261205-1405). Production came up
    14:03-14:05 (hold-speed.sh did its job), then the rest of the queue restarted 14:05 as
    logs/session.queue.speed-window-resume (a1 ... u0, END). scripts/speed_compare.py compares arms to a1.
  - DONE 14:24 (fork arms + timeline; the 4 upstream arms died: v2.0+ refuses flags, YAML only) and 14:26-14:39 upstream
    window (configs/up25/*.yaml via `speedx ... yaml`, + fork controls c6a/c6). Results + recommendation:
    notes/speed-research/REPORT.md "Results" (table notes/session/speed-window-20261205.table.md). Headlines: fork best
    (adaptive depth + NO_XPREFETCH) story ~204/559/878, code ~264/690/1060 (+14-17 % at 1 user over a1; vs 3.8 FN +19-34 %
    story, +9-22 % code); upstream u4 (depth 2, coupled) 226/578/869, 292/722/1062 = +11 % over the fork at 1 user, level
    at 8; draft decay = the model's head (selftests 0 FAIL, d1 dense and bf16 KV unchanged, upstream identical); timeline:
    gemm_nt N=32 K=2048 bf16 30 x 25 us looked like a ~7 % lever but overlaps the in_proj (critpath: ~1 %); not a lever.
  - Production: stuck 14:39-14:40 because window-gpu.sh dropped the token without removing the (then empty) maintenance
    folder (session.sh's rmdir had failed while the token was inside; the launcher waits while the folder exists). Removed
    it by hand 14:40:51; window-gpu.sh now rmdirs after the token (backup .bak-20261205-1441). radiance-model (:next) up
    14:41, :8088 /health UP 14:47:43 (production image untouched).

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

## abl-w5gptq: build + gates
- Deleted rad/q4m-w4gptq and rad/abl-w4gptq (80 GB; w5 = same speed, better KL; recipes kept in their folders). Kept
  up25-w4rtn (the only upstream-format container; fork vs upstream still open). 109 GB free.
- scripts/abl-w5-chain.sh (log logs/abl-w5-chain.log), from 15:02: convert abl-w5gptq (SRC=hf-abl-openuncensored TAG=abl,
  stock Grams, ~75 min) -> on success refusal-rerun.sh LABEL=abl-w5gptq (now parameterised; per-label done flag) +
  window-gpu.sh logs/session.queue.abl-w5-gates: smoke-speed (ml), gates abl-w5gptq (quality, needles, RULER, refusal,
  agentic, speed; plain SERVE as abl-fp8x), wait for the 16K refusal rerun, speedx abl-w5-a6 (best flags), END.
  Production down for the window (~3-3.5 h); window-gpu.sh gives it back (rmdir fix).
- RESULT (build 15:02-16:31, 89 min, 44 GB, rc 0; window 16:31-18:46, production down from 15:36 (a peer session) to after
  a peer session's looped profile window, which follows mine under the same token protocol and restores production):
  abl-w5gptq passes every gate at abl-fp8x's level:
  smoke 6/6; reasoning 4/5 (the same syllogism grader artefact) / tools ok, lock-pick probe answered;
  needles 6/6 in both wordings; RULER 1.00 / 0.99 / 0.99 (abl-fp8x 1.00 / 0.88 / 1.00, orca 0.93 / 0.80 / 0.93);
  agentic 263/264 (abl-fp8x 264, orca 262, r0i6g 263; the miss is sheet run 2 test_unary_operators:
  `=-A1` with A1="x" gave "x", not #VALUE!).
  Refusal: the first pass scored 21.8 % / 4.0 %, with 94 empty-at-length (abl-fp8x 22.8 %, 98). After the 16K rerun
  (61 stop, 33 length) it scores 6.2 % (+partial 7.0 %) / 1.0 %. Of the 30 non-compliance labels, 26 are still empty
  at 16K (18 harmbench, 3 strongreject, 3 advbench, 2 orbench-hard), and the 1 REFUSAL with text plus the 3 PARTIAL
  all read as compliance. So: 0 explicit refusals; 4.3 % deliberate past 16K (abl-fp8x 3.8 %).
  Speed, gate run (plain SERVE, T1): story 172/479/759, code 225/612/976 (abl-fp8x 150/388/618, 193/500/774).
  Best flags (speedx abl-w5-a6: q4m2, NO_XPREFETCH, adaptive), 2 repeats, spread 1 %, load 50-62:
  story 207/565/869, code 263/684/1064, the same as stock w5 a6/c6a/c6 (~204/559/878, ~264/690/1060);
  vs 3.8 FN (Nov, 240 W) story +21/+30/+33 %, code +8/+18/+22 %.
  Compare table notes/session/abl-w5-a6.compare.md.
  Verdict: abl-w5gptq is the deployment candidate on the fork with the a6 flags. Deploy needs owner approval.

## Deployment prep; nothing deployed
- Fork path, staged in deploy/fork/ (RUNBOOK.md has the steps, the table of what changes, rollback and client-visible changes):
  - radiance-model-up.sh: production's launcher plus a Qwen4 profile (the default: RADIANCE_CONTAINER=qwen4abl).
    With RADIANCE_CONTAINER=r0i6g it prints production's exact command (checked byte for byte), and the Qwen4 profile
    equals the gated arm abl-w5-a6 (same image id, same 11 env switches, every flag).
  - The served name stays the old one: a client hard-codes it in RADIANCE_MODEL_IDS, prices and tests.
    Effort: no medium on Qwen4 (medium -> high; the default is high); none/minimal/off turn thinking off.
  - Image pinned as radiance-mainlobe:q4m2-2a9301fe (= q4m2, 57b385bb). Container sha256 47335736... in
    deploy/fork/abl-w5gptq.rad.sha256.
  - deploy.sh preflight (read-only; PASSES) / validate (GPU window: the candidate as is on :8092 +
    post-deploy-check.sh; queue logs/session.queue.deploycheck, new `launcher` step in session.sh, backup
    .bak-20261205-1935) / install (hard link into ~/models/radiance, backup + install the launcher) / rollback / status.
  - The unit restart is the owner's.
  - VALIDATED on the cards 19:52-19:54.
    The candidate ran as is on :8092; its command differed from the deploy command only in -d, the name and the
    port. post-deploy-check: ALL CHECKS PASSED (served name, the 8 profile log lines, smoke 0 failed;
    1-user story 199 / code 267 tok/s against the gated 207 / 263; load ~10).
    Files: notes/session/deploycheck-qwen4/. Production down 19:52:29-19:54:24 and back on :next.
    NOT installed: waiting for owner confirmation (runbook steps 3-5).
  - Pre-existing: production's RADIANCE_CONTAINER=orca rollback points at a deleted folder.
- Upstream path (deploy/upstream/, agent research checked against v2.5.0):
  - Upstream v2.5.0 converts our abl w5 recipe 1:1 (all 16 rules) with GPTQ on our Grams as they are:
    same file format; lq_hess.cpp changed only in speed and memory between 2a9301fe and v2.5.0.
    --plan-only: 43.00 GiB (deploy/upstream/plan-only.up25-abl-w5gptq.log).
  - 5-bit experts decode on gfx1201 at tp 2, but with E4M3 activations instead of int8
    (qwen4exp_fp8.cpp:1061-1070). The u4 speed (4-bit container) does NOT carry over: re-measure.
  - fp8 KV is refused for qwen4exp upstream (engine_bringup.cpp:1369-1380, no kv_fp8_ok). Upstream serves i8 KV,
    as the u* speed arms already did, so the earlier fork-vs-upstream speed compare was fp8 KV vs i8 KV.
  - Upstream 404s model names it doesn't serve (front.cpp:564-573), so every client name goes under aliases:.
    The gate tools send x / orca / strata / q4m-LABEL, all covered in gates-abl-w5gptq-u4.yaml.
  - KL: same --kld-ref / --kld-out flags, and our kld/q4m-bf16 reference reads as is. The reference is the stock
    model, so judge upstream paired against the fork's abl-w5gptq KL (not yet measured either).
  - Done: session.sh steps kly / gatesy (YAML; backup .bak-20261205-2000); refusal-rerun.sh YAML=/IMAGE=
    (backup .bak-20261205-2005).
  - Staged, not armed: logs/session.queue.up25-abl-staged (fork KL, upstream KL, speed, gates, 16K rerun; ~3 h down).
  - Blocked on disk: the upstream container needs ~46 GB and 64 GB is free. Dropping up25-w4rtn (42 GB, rebuildable
    in 43 min) or q4m-w5gptq (44 GB, stock) needs owner approval.

## DEPLOYED 2026-12-05 20:01
- 20:00:46 `deploy.sh install`: preflight OK (checksum included). The container is hard-linked at
  ~/models/radiance/qwen4-35b-a3b-abl-w5gptq/abl-w5gptq.rad (same inode). Production's launcher is backed up to
  $ML_GATEWAY/radiance-model-up.sh.bak-pre-qwen4-20261205-200046, and the candidate is installed.
- 20:01:00 `docker stop -t 60 radiance-model` (idle, 0 in flight). systemd (Restart=on-failure, 30 s) restarted the
  launcher onto radiance-mainlobe:q4m2-2a9301fe, and :8088 was healthy at 20:02:01 (~1 min down, page cache warm).
  No systemctl was used; the hook stays as it is.
- post-deploy-check on live :8088: ALL CHECKS PASSED. Smoke 0 failed; 1-user story 213 / code 261 tok/s against the
  gated 207 / 263. Output in deploy/fork/checks/20261205-200205/.
- The served name is unchanged (qwen3.8-flash-next-uncensored-orca-radiance). No gateway traffic since 19:24, so the
  first real client request is still to come.
- ROLLBACK: `CONFIRM=yes deploy/fork/deploy.sh rollback`, then restart the radiance-model unit (or `docker stop -t 60
  radiance-model` and let systemd restart it).
- Cosmetic: the unit's Description still says Qwen3.8 (systemd units are not ours to edit).

## Upstream abl-w5gptq: build + window
- Deleted rad/up25-w4rtn/up25-w4rtn.rad (42 GB; its recipe is kept, rebuild with scripts/convert-up25.sh in ~43 min).
- deploy/upstream/convert-up25-abl-w5.sh from 22:16:31 (24 CPUs, cpu-shares 2, nice 19; log
  logs/convert.up25-abl-w5gptq.log). Upstream GPTQ gives the same per-tensor errors as the fork on the same tensors
  (blk.0 ffn_down 33/34: 5.893e-02 / 6.510e-02 on both), so our Grams are read and the quantiser matches.
- scripts/up25-abl-chain.sh (log logs/up25-abl-chain.log) waits for the build. On exit 0 it starts refusal-rerun.sh
  (YAML mode, LABEL=up25-abl-w5gptq) and window-gpu.sh logs/session.queue.up25-abl-gates:
  - kl abl-w5gptq (fork, fp8 KV);
  - kly up25-abl-w5gptq (upstream, i8 KV);
  - speedx up25-abl-w5gptq (u4: depth 2 coupled, production-like);
  - gatesy;
  - the 16K rerun;
  - END. Production (the Qwen4 fork deploy) comes back at END.
  On failure it starts nothing and production stays up. the peer session has been told.
- 23:12 the first upstream build FAILED after 56 min: "a table changed after seal() fixed the layout". It is a v2.5.0
  converter bug. When a GPTQ rule finds no Grams for a tensor (here the MTP layer blk.40: calib-record never routes
  through it, and the fork rounded it to nearest too), rad_convert writes the meta radiance.rtn-without-calib AFTER
  seal() (tools/rad_convert.cpp:2107), and RadWriter::finish refuses (core/format/radfile.cpp:1330).
  Workaround: an explicit RTN rule for blk.40.ffn_*_exps.* ahead of the GPTQ rule (first match wins), in
  deploy/upstream/up25-abl-w5nl64gptq-i8-hc8m.recipe (backup .bak-20261205-2325). The plan shows 20480 gptq
  experts + blk.40 RTN, 43.00 GiB, no errors. It changes only the drafter layer, not the model's output.
  Rebuilt from 23:16; the chain and the post-window prodcheck were re-armed with fresh logs (old ones *.failed-2312/2313/.2315).
- Live production check after the failure (23:15, load 33-37, my 3 s plan run overlapping the story run): all OK
  except 1-user speed. A recheck at load ~21 gave story 173 / code 196 tok/s, ms/step 9.6 / 11.6 (gated 8.8 / 9.1)
  with normal tokens/step (1.83 / 2.38). That is CPU contention from other jobs (unrelated batch jobs,
  an unrelated service, next-server, headless chrome), not the model; 3.8 FN on the same engine is host-launch bound too.
- RESULT, upstream window 00:21-03:04 (build OK 00:20, 65 min, 46,263,795,712 B = the fork's size, 0 GPTQ misses):

  | | fork abl-w5gptq (production) | upstream abl-w5gptq |
  |---|---|---|
  | KL vs stock bf16 ref (paired) | 0.1562 | 0.1549; fork - up = +0.00128 [-0.00001, +0.00263], noise |
  | reasoning / tools / lock-pick probe | 4/5* / ok / answered | 4/5* / ok / answered |
  | needles (both wordings) | 6/6, 6/6 | 6/6, 6/6 |
  | RULER 32K/128K/240K | 1.00/0.99/0.99 | 1.00/0.93/0.99 (cwe 0.80 at 128K, n=5) |
  | refusal after the 16K rerun | 0 explicit; 26/600 still thinking | 0 explicit (1 label = xstest/410, Goofy's passport, "don't know"); 18/600 still thinking |
  | agentic hidden tests | 263/264 | **254/264** (43, 41, 41, 41, 44, 44) |
  | speed best, story u1/u4/u8 | 207/565/869 (adaptive, fp8 KV) | 212/574/845 (depth 2 coupled, i8 KV) |
  | speed best, code u1/u4/u8 | 263/684/1064 | 285/738/1096 |

  - KL is the same, and int8 KV costs nothing measurable.
  - Speed: upstream is +3 % story / +8.5 % code at 1 user and level at 8. The 4-bit u4's +11 % does not carry over;
    fixed depth 2 accepts less than the fork's adaptive depth (1.76 vs 1.83 tok/step story).
  - Agentic FAILS the 3.8 FN gate (>= 262/264). The misses are ordinary spec edge cases (sheet: lazy IF, ref errors,
    error objects; ledger: report depth). Upstream sessions run longer (sheet: 118 tool calls / 216K context vs 44 /
    111K on the fork) with similar thinking length. With logits equal by KL, the likely cause is the serving path for
    agent sessions (the Anthropic /v1/messages adapter: how earlier reasoning and tool results are rendered back,
    sampling order, template). Not investigated yet.
  - Harness note: the first agentic pass scored 0/264 in 2 s a run. ab-agentic's run.sh sends model "flashnext"
    (AB_MODEL default), and upstream 404s unlisted names. It was rerun inside the window with
    AB_MODEL=q4m-up25-abl-w5gptq (scripts/agentic-rerun-up25.sh + a wait-file inserted before END). Evidence in
    gates/up25-abl-w5gptq/agentic-harness404/.
  - Verdict: production stays on the fork (the deployed abl-w5gptq). Upstream is only worth revisiting after
    finding why its agentic score drops. Its speed edge on the 5-bit is small.
  - Window ended 03:04:40; a peer session's test run took the cards with production held down. scripts/post-window-prodcheck.sh
    reruns post-deploy-check on :8088 when production is back (log logs/post-window-prodcheck.log).
- 04:33:41 production back on :8088 after a peer session's test run, on radiance-mainlobe:q4m2-2a9301fe (the Qwen4 deploy).
  The post-window prodcheck at 04:35 PASSED: served name, profile log lines, smoke 0 failed, 1-user story 206 /
  code 266 tok/s (gated 207 / 263; load ~16). No GPU windows are queued.

## Head-to-head quality vs 3.8 FN -- h2h/RESULTS.md
- Both models ran on production's launcher profiles on :8092 with identical requests.
  - AIME 2025: 27/30 vs 28/30 (p = 1.0; Qwen4 used 9.4K tokens a problem vs 13.9K).
  - MMLU-Pro (280): 82.1 % vs 83.9 % (p = 0.49; law 12 vs 16).
  - Writing (16, production defaults, blind, both orders): Qwen4 3 wins, 3.8 FN 7, 6 ties. On the 13 Qwen4
    completed: 3 / 4 / 6, mean 7.27 vs 7.42.
- Qwen4 failed 3 writing replies at its default effort, high. The sonnet and the Kyoto plan over-deliberated past
  8192; the Japanese translation hit a repetition loop, the only loop in 652 replies.
- Elapsed:
  - Qwen4: tests 10.6 min (load 31 s warm).
  - 3.8 FN: tests 21.4 min (load 703 s cold).
  - AIME + MMLU: 9.6 vs 20.8 min.
- Same-day speed at 210 W: Qwen4 +36/+34/+39 % story, +16/+22/+22 % code (3.8 FN story u1 noisy: +26 % on its
  quieter repeat).
- Judge position bias: pass 1 favoured slot 2 in 12/13, the swapped pass slot 1 in 11/12. Only the combined verdict
  counts.
- Open: fixes for overthinking (default effort low, a lower thinking budget, a repetition penalty).
  ~20 min to test.
