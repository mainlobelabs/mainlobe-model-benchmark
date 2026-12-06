# Decode-step GPU timeline: steps 400..431, rank(s) 0, 1

Busy is the union of kernel intervals on a card (all its queues); idle = the step's period minus busy. A gap is a dependent kernel's start minus the end of the kernel before it on its queue: launch (< 20 µs), long (≥ 20 µs: host work, the scheduler, a host-site op) or barrier (a lane join, DMA or drain wait between them). A gap is only the part of a launch between two packets; the rest is inside each kernel's interval (TIMELINE.md §7). All-reduce spin: time inside all-reduce kernels before the later rank arrived.

- rank 0: 36,018 packets, 0 untimed, 0 dropped
- rank 1: 35,922 packets, 0 untimed, 0 dropped

| step | rank | steps | kernels/step | span ms | busy ms | idle ms | idle % | launch gaps ms | long waits ms | barrier waits ms | median gap µs | AR spin ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| verify 4 | 0 | 32 | 1074 | 12.54 | 9.37 | 3.17 | 25.3 | 3.38 | 0.03 | 10.93 | 3.88 | 0.05 |
| verify 4 | 1 | 32 | 1072 | 12.54 | 9.39 | 3.15 | 25.1 | 3.36 | 0.03 | 10.93 | 3.88 | 0.10 |

## By lane

| step | rank | lane | kernels/step | busy ms | gaps/step | median gap µs | launch ms | long ms | barrier ms |
|---|---|---|---|---|---|---|---|---|---|
| verify 4 | 0 | lane0 | 996.2 | 9.28 | 806 | 3.88 | 3.18 | 0.00 | 0.01 |
| verify 4 | 0 | xp | 78.0 | 1.23 | 78 | 25.34 | 0.20 | 0.03 | 10.92 |
| verify 4 | 1 | lane0 | 994.2 | 9.29 | 804 | 3.88 | 3.16 | 0.00 | 0.01 |
| verify 4 | 1 | xp | 78.0 | 1.22 | 78 | 30.48 | 0.20 | 0.03 | 10.92 |

## Gaps between dependent kernels, lane 0 (count a step, µs bins)

| step | rank | 0-1 | 1-2 | 2-3 | 3-4 | 4-6 | 6-8 | 8-12 | 12-20 | 20-50 | 50-100 | 100-500 | 500+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| verify 4 | 0 | 0.0 | 0.0 | 0.0 | 611.8 | 181.2 | 8.5 | 3.7 | 1.0 | 0.2 | 0.0 | 0.0 | 0.0 |
| verify 4 | 1 | 0.0 | 0.0 | 0.0 | 609.5 | 183.6 | 6.1 | 4.8 | 0.1 | 0.2 | 0.0 | 0.0 | 0.0 |

## verify 4, rank 0: passes (kernel ms a step)

trunk 10.87 | draft history 0.46 | draft round 2 0.38 | draft round 3 0.37 | glue 0.21

## verify 4, rank 0: top ops by kernel time (a step)

| op | calls/step | µs/step | share of busy | µs/call |
|---|---|---|---|---|
| moe_gemm_q N=512 K=2048 n_expert=256 top_k=8 group=128 a_order=token dtype=w5nl64a8h N_odd=512 K_odd=2048 parts=2 | 43.0 | 1397 | 14.9 % | 32.5 |
| hc_read n=2048 hc=4 lowrank=256 eps=1e-06 dtype=bf16 wadd=1 inject=1 group=128 rotate=1 mix=e4m3 | 86.0 | 949 | 10.1 % | 11.0 |
| hc_read n=2048 hc=4 lowrank=256 eps=1e-06 dtype=bf16 wadd=1 inject=1 group=128 rotate=0 mix=e4m3 | 86.0 | 948 | 10.1 % | 11.0 |
| kernel xp_logits | 39.0 | 809 | 8.6 % | 20.7 |
| gemm_nt_q N=6144 K=2048 group=128 dtype=i8a8 | 30.0 | 756 | 8.1 % | 25.2 |
| gemm_nt N=32 K=2048 dtype=bf16 | 30.0 | 741 | 7.9 % | 24.7 |
| gemm_nt_q N=512 K=2048 group=128 dtype=i8a8 | 43.0 | 600 | 6.4 % | 14.0 |
| moe_gemm_q N=2048 K=256 n_expert=256 top_k=8 group=128 a_order=sorted dtype=w5nl64a8h N_odd=2048 K_odd=256 parts=1 | 43.0 | 583 | 6.2 % | 13.6 |
| gemm_nt_q N=256 K=2048 group=128 dtype=i8a8 | 26.0 | 481 | 5.1 % | 18.5 |
| gemm_nt_q N=2048 K=2048 group=128 dtype=i8a8 | 43.0 | 464 | 4.9 % | 10.8 |
| ar_gather_hc_write n=2048 hc=4 top_k=8 world_size=2 dtype=bf16 act=sigmoid wire=0 | 43.0 | 440 | 4.7 % | 10.2 |
| logits_gemm n_vocab=124160 n_embd=2048 dtype=bf16 | 1.0 | 430 | 4.6 % | 430.2 |
| kernel xp_plan | 39.0 | 425 | 4.5 % | 10.9 |
| gdn_conv_recurrent_update head_k=128 head_v=128 conv_width=4 n_head_v=16 scale=0.0883883 eps=1e-06 act=sigmoid state_form=anchor | 30.0 | 377 | 4.0 % | 12.6 |
| ar_hc_write n=2048 hc=4 world_size=2 dtype=bf16 wire=0 | 43.0 | 349 | 3.7 % | 8.1 |
| gemm_nt_q N=124160 K=2048 group=128 dtype=w2a8 | 3.0 | 323 | 3.4 % | 107.5 |
| gemm_nt_q N=4096 K=2048 group=128 dtype=i8a8 | 13.0 | 236 | 2.5 % | 18.1 |
| router_gemm_topk_scatter K=2048 n_expert=256 n_local=256 top_k=8 norm=1 dtype=bf16 expert_base=0 | 43.0 | 201 | 2.1 % | 4.7 |
| blit aql_copy_ranges | 4.0 | 172 | 1.8 % | 43.1 |
| gemm_nt_q N=2048 K=256 group=128 dtype=i8a8 | 43.0 | 133 | 1.4 % | 3.1 |

Long waits (≥ 20 µs), by the kernels on either side (a step):

| before -> after | count | µs |
|---|---|---|
| kernel xp_logits -> kernel xp_plan | 1.16 | 26 |
| hc_read n=2048 hc=4 lowrank=256 eps=1e-06 dtype=bf16 wadd=1 inject=1 group=128 rotate=0 mix=e4m3 -> hc_read n=2048 hc=4 lowrank=256 eps=1e-06 dtype=bf16 wadd=1 inject=1 group=128 rotate=0 mix=e4m3 | 0.06 | 2 |
| ar_gather_hc_write n=2048 hc=4 top_k=8 world_size=2 dtype=bf16 act=sigmoid wire=0 -> hc_read n=2048 hc=4 lowrank=256 eps=1e-06 dtype=bf16 wadd=1 inject=1 group=128 rotate=0 mix=e4m3 | 0.06 | 2 |
| kernel rad_step_advance -> rope_table rot=64 theta=1e+07 scale=1 dtype=f32 | 0.03 | 1 |

All-reduces: 94 a step, 0.84 ms of kernel time, of which ~0.05 ms waiting for the other rank.

## verify 4, rank 1: passes (kernel ms a step)

trunk 10.90 | draft history 0.47 | draft round 2 0.38 | draft round 3 0.37 | glue 0.19

## verify 4, rank 1: top ops by kernel time (a step)

| op | calls/step | µs/step | share of busy | µs/call |
|---|---|---|---|---|
| moe_gemm_q N=512 K=2048 n_expert=256 top_k=8 group=128 a_order=token dtype=w5nl64a8h N_odd=512 K_odd=2048 parts=2 | 43.0 | 1394 | 14.9 % | 32.4 |
| hc_read n=2048 hc=4 lowrank=256 eps=1e-06 dtype=bf16 wadd=1 inject=1 group=128 rotate=1 mix=e4m3 | 86.0 | 955 | 10.2 % | 11.1 |
| hc_read n=2048 hc=4 lowrank=256 eps=1e-06 dtype=bf16 wadd=1 inject=1 group=128 rotate=0 mix=e4m3 | 86.0 | 954 | 10.2 % | 11.1 |
| kernel xp_logits | 39.0 | 773 | 8.2 % | 19.8 |
| gemm_nt_q N=6144 K=2048 group=128 dtype=i8a8 | 30.0 | 756 | 8.1 % | 25.2 |
| gemm_nt N=32 K=2048 dtype=bf16 | 30.0 | 755 | 8.0 % | 25.2 |
| gemm_nt_q N=512 K=2048 group=128 dtype=i8a8 | 43.0 | 603 | 6.4 % | 14.0 |
| moe_gemm_q N=2048 K=256 n_expert=256 top_k=8 group=128 a_order=sorted dtype=w5nl64a8h N_odd=2048 K_odd=256 parts=1 | 43.0 | 585 | 6.2 % | 13.6 |
| gemm_nt_q N=256 K=2048 group=128 dtype=i8a8 | 26.0 | 481 | 5.1 % | 18.5 |
| gemm_nt_q N=2048 K=2048 group=128 dtype=i8a8 | 43.0 | 464 | 4.9 % | 10.8 |
| kernel xp_plan | 39.0 | 452 | 4.8 % | 11.6 |
| ar_gather_hc_write n=2048 hc=4 top_k=8 world_size=2 dtype=bf16 act=sigmoid wire=0 | 43.0 | 446 | 4.8 % | 10.4 |
| logits_gemm n_vocab=124160 n_embd=2048 dtype=bf16 | 1.0 | 430 | 4.6 % | 430.4 |
| gdn_conv_recurrent_update head_k=128 head_v=128 conv_width=4 n_head_v=16 scale=0.0883883 eps=1e-06 act=sigmoid state_form=anchor | 30.0 | 378 | 4.0 % | 12.6 |
| ar_hc_write n=2048 hc=4 world_size=2 dtype=bf16 wire=0 | 43.0 | 332 | 3.5 % | 7.7 |
| gemm_nt_q N=124160 K=2048 group=128 dtype=w2a8 | 3.0 | 323 | 3.4 % | 107.7 |
| gemm_nt_q N=4096 K=2048 group=128 dtype=i8a8 | 13.0 | 236 | 2.5 % | 18.1 |
| router_gemm_topk_scatter K=2048 n_expert=256 n_local=256 top_k=8 norm=1 dtype=bf16 expert_base=0 | 43.0 | 202 | 2.2 % | 4.7 |
| blit aql_copy_ranges | 4.0 | 162 | 1.7 % | 40.4 |
| gemm_nt_q N=2048 K=256 group=128 dtype=i8a8 | 43.0 | 133 | 1.4 % | 3.1 |

Long waits (≥ 20 µs), by the kernels on either side (a step):

| before -> after | count | µs |
|---|---|---|
| kernel xp_logits -> kernel xp_plan | 1.22 | 28 |
| hc_read n=2048 hc=4 lowrank=256 eps=1e-06 dtype=bf16 wadd=1 inject=1 group=128 rotate=0 mix=e4m3 -> hc_read n=2048 hc=4 lowrank=256 eps=1e-06 dtype=bf16 wadd=1 inject=1 group=128 rotate=0 mix=e4m3 | 0.06 | 2 |
| ar_gather_hc_write n=2048 hc=4 top_k=8 world_size=2 dtype=bf16 act=sigmoid wire=0 -> hc_read n=2048 hc=4 lowrank=256 eps=1e-06 dtype=bf16 wadd=1 inject=1 group=128 rotate=0 mix=e4m3 | 0.06 | 2 |
| all_reduce world_size=2 dtype=bf16 exact=1 -> mtp_enter n=2048 hc=4 eps=1e-06 dtype=bf16 wadd=1 ngroup=4 fc=e4m3 | 0.03 | 1 |

All-reduces: 94 a step, 0.87 ms of kernel time, of which ~0.10 ms waiting for the other rank.

