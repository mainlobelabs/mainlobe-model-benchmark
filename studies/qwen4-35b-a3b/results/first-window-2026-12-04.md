# Window 2026-12-04 20:59-21:07 (production down 470 s)

Image `radiance-mainlobe:q4m` (`qwen4moe/port` @ 30fd645f), tp2, production's serve flags with: `--kv-cache-dtype fp8`,
`--host-pool-mib 8192`, `--reasoning-effort-map medium=high,off=none` (no effort default). Single run per cell, T=1,
1024 tokens a user (t0load.py). 3.8 FN column: production as measured 2026-11-08 (different day and engine build).

## Bring-up
All four arms loaded (21-32 s) and passed all six smoke checks (arith, reasoning, tool call, T=0 repeat, 17.5K-token
needle). Exception: fp8x-plain's needle check, whose wording ("secret access code") the stock model refused as prompt
injection; reworded neutrally, fp8x passed it in the -ml arm. The new gqa8/4-token-page attention, hc, PLE, QSA, MTP all run.

## Speed, total tok/s
| cell | fp8x-plain | w4rtn-plain | fp8x-ml | w4rtn-ml | 3.8 FN prod |
|---|---|---|---|---|---|
| story u1 | 149.8 | 171.3 | 149.7 | 171.9 | 171 |
| story u4 | 384.1 | 457.5 | 388.9 | 486.0 | 434 |
| story u8 | 598.7 | 717.6 | 614.4 | 768.4 | 655 |
| code u1 | 199.5 | 237.0 | 200.4 | 238.6 | 243 |
| code u4 | 490.8 | 620.6 | 510.9 | 633.9 | 581 |
| code u8 | 763.6 | 894.9 | 760.1 | 989.7 | 870 |

- w4rtn-ml against 3.8 FN: parity at 1 user (story +0.5 %, code -1.8 %), ahead with load (story +12 / +17 %, code +9 / +14 %
  at 4 / 8 users). Single runs: treat differences under ~5 % as noise.
- Production's switches add 0-11 % here (most at 8 users on w4rtn). fp8x is ~13-15 % slower than w4rtn (twice the expert bytes).
- Step time 10.2-10.4 ms at 1 user (w4rtn-ml). MTP acceptance is low on story (pos0/1/2 ~0.58/0.30/0.18, ~1.75 tokens
  a step) and good on code (~0.87/0.54/0.29, ~2.4).
- VRAM: w4rtn 26.9 GB a card, the whole expert plane resident (7.93 GiB a rank); KV 12.86 GiB backs 8 x 262144.
  n-gram table (19.07 GiB), embedding and vision tower in pinned RAM.

## Not yet measured
Quality. w4rtn is round-to-nearest 4-bit with no calibration; fp8x is near-lossless. Needs the bf16 reference container and a
KL window, then gates.sh.
