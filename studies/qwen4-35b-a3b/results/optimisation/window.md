# GPU window, 2026-12-06 (production down 47 minutes)

All arms ran on the production engine image and the abl-w5gptq container unless noted, with production's flags
(including `--draft-window adaptive` and `RADIANCE_ML_NO_XPREFETCH=1`) plus the listed overrides. Speed: the
`t0load` prose and code runs at 1/4/8 users, one repeat each, box load 20-26 from other jobs (single repeats are
within about 5 %). Long context: [suites/optimisation/longprobe.py](../../../../suites/optimisation/longprobe.py) (time to
first token streamed; decode measured by sending the same prompt again from the prefix cache, thinking off,
1,024 tokens, one sequence alone).

## Speed at short context (tok/s)

| arm | overrides | story u1/u4/u8 | code u1/u4/u8 |
|---|---|---|---|
| base262 | (production) | 204 / 553 / 770 | 264 / 696 / 1004 |
| hp64 | --host-pool-mib 64 | 212 / 568 / 855 | 262 / 670 / 1066 |
| ctx512k | --max-model-len 524288 --max-num-batched-tokens 4096 --host-pool-mib 64 --live-kv-admit 2700000 | 208 / 550 / 883 | 266 / 690 / 1054 |
| ctx1m | --max-model-len 1048576 --max-num-batched-tokens 6144 --prefill-span 3 --host-pool-mib 64 --live-kv-admit 2500000 | 202 / 560 / 879 | 224 / 694 / 1042 |

No arm is slower at short context (ctx1m code u1 224 is a single-rep outlier against its own u4/u8; recheck).
hp64: host_pool 9.31 -> 1.37 GiB a card, ~16 GiB pinned host RAM back.

## Memory plan (startup log)

| arm | KV pool | full-length sessions | checkpoint slots (pinned host) | experts |
|---|---|---|---|---|
| base262 | 12.86 GiB/card, 2.10M tokens, 100 % of worst case | 8.0 at 262144 | 80 (4.94 GiB) | 9.85 GiB, all resident |
| ctx512k | up to 18.25 GiB/card, 3.01M tokens, 72 % | 5.7 at 524288 | 88 (5.43 GiB) | 9.82 GiB, all resident |
| ctx1m | up to 16.86 GiB/card, 2.78M tokens, 33 % | 2.6 at 1048576 | 96 (5.93 GiB) | 9.82 GiB, all resident |

## Long context (one sequence alone)

| arm | prompt | TTFT | prefill tok/s | decode tok/s | RULER mean (n) |
|---|---|---|---|---|---|
| base262 | 130K | 12.6 s | 10.3K | 209-238 | 1.00 (3) |
| base262 | 245K | 24.5 s | 10.0K | 209 | 1.00 (3) |
| ctx512k | 245K | 24.6 s | 9.9K | 226-238 | 0.93 (3; vt 0.8) |
| ctx512k | 510K | 57 s | 8.9K | 175-215 | 1.00 (6) |
| ctx1m | 994K | 135 s | 7.3K | 90-97 | 0.93 (3; vt 0.8) |

1M decode is ~2.2x slower than short context: the QSA select split path stops at 131072 blocks (~512K tokens;
libr4d/r4d_qsa_select_bf16.hip kParWMax 16 x kParCap 8192) and the single-workgroup fallback runs. Every stream in
a batch with such a sequence pays it (est.; not measured under load).

## "despite" loop repro (h2h writing-16 ja-translate; 4096 max_tokens, default effort high, T 1.0)

| arm | degenerate / n | notes |
|---|---|---|
| loopbase (production) | 2/16 | seeds 2, 9 |
| loopnospec (--num-speculative-tokens 0) | 2/16 | seeds 3, 9 |
| loopexact (--tp-wire exact) | 3/16 | seeds 6, 8, 9 |
| loopstock (stock q4m-w5gptq, not abliterated) | 0/16 | |
| loop64abl (seeds 17-80) | 9/64 | 'despite' x7, 'notwithstanding' x2 |
| loop64stock (seeds 17-80) | 5/64 | 'despite' x4, 'nonetheless' x1 |

Not speculation, not the lossy TP wire. The stock model loops too (pooled 5/80 = 6 % vs abliterated 11/80 = 14 %,
p ~ 0.2): model-level (Qwen4 or the shared 5-bit GPTQ). German/Spanish/Chinese: 0 loops in every arm. Mechanism: the
model code-switches to an English connective ("安い despite") mid-Japanese, then locks into repeating it.
The sampling mitigations that followed are in [README.md](README.md#found-along-the-way-a-repetition-loop-in-japanese-translation).
