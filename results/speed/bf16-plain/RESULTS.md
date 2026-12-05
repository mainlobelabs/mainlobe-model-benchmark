# bf16 (unquantised) speed, 2026-12-04 22:19-22:21 (same outage as the KL window)
Experts in a 36 GiB host pool (64 GB of bf16 experts do not fit the cards); otherwise the q4m serve flags. Smoke 6/6.
| cell | bf16 | fp8x | w4rtn-ml | 3.8 FN prod |
|---|---|---|---|---|
| story u1/u4/u8 | 86.9 / 196.3 / 292.7 | 149.8 / 384.1 / 598.7 | 171.9 / 486.0 / 768.4 | 171 / 434 / 655 |
| code u1/u4/u8 | 109.3 / 269.3 / 374.4 | 199.5 / 490.8 / 763.6 | 238.6 / 633.9 / 989.7 | 243 / 581 / 870 |
ms/step at 1 user: bf16 20.9 (story) / 22.7 (code), against w4rtn-ml 10.2 / 10.5.
