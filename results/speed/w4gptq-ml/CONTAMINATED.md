# w4gptq-ml speed (03:11-03:12) is NOT a clean measurement
The box was under heavy CPU load from unrelated jobs (unrelated batch jobs, an unrelated test suite at
~32 cores, an unrelated service): load average 32-50 on 64 cores. ms/step 12.7/21.0/35.3 (story u1/u4/u8) vs w4rtn-ml's
10.2/14.1/18.1 in window 1 with identical kernels, placement and acceptance: the excess grows with users (host-side step
work), the signature of CPU contention. Rerun when logs/load.log shows the box quiet.
