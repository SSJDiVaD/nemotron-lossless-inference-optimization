### Side-by-side on a second provider: dedicated Modal 1× H100 80 GB vs our Lambda 1× H100 80 GB

Same NVFP4 checkpoint (same revision), same engine (vLLM 0.33.0), same flags, same traces and client. Each Modal config ran on its own dedicated, pinned H100 (`gpu="H100!"`, one fixed replica).
Network: the client reached Modal over the internet (median TCP connect 31 ms); on Lambda the client ran on the GPU host. So **cross-provider TTFT includes a network/proxy overhead that varied by deployment (~0.15–0.5 s)**. Decode speed, throughput and accuracy are unaffected by it.

#### Agent trace (32 sessions × 5 turns, ~22k-token prompts)

| Config | Users | Aggregate tok/s (Modal / Lambda) | Per-user decode tok/s (Modal / Lambda) | TTFT p50 s (Modal / Lambda) | Speedup vs own baseline, aggregate (Modal / Lambda) |
|---|---|---|---|---|---|
| Baseline | 1 | 77 / 83 | 151 / 153 | 1.59 / 1.41 | 1.00× / 1.00× |
| Baseline | 8 | 148 / 150 | 24 / 21 | 3.47 / 1.51 | 1.00× / 1.00× |
| Baseline | 32 | 178 / 178 | 8 / 8 | 11.55 / 11.55 | 1.00× / 1.00× |
| Prefix caching | 1 | 103 / 127 | 154 / 153 | 0.63 / 0.18 | 1.34× / 1.53× |
| Prefix caching | 8 | 368 / 378 | 66 / 61 | 0.92 / 0.30 | 2.49× / 2.52× |
| Prefix caching | 32 | 376 / 371 | 15 / 13 | 3.67 / 1.63 | 2.12× / 2.09× |
| Prefix caching + MTP k=3 | 1 | 220 / 255 | 356 / 351 | 0.27 / 0.12 | 2.85× / 3.08× |
| Prefix caching + MTP k=3 | 8 | 234 / 329 | 45 / 52 | 2.56 / 1.14 | 1.59× / 2.19× |
| Prefix caching + MTP k=3 | 32 | 268 / 292 | 50 / 44 | 23.20 / 21.11 | 1.51× / 1.64× |

#### LiveCodeBench speed (code generation)

| Config | Users | Aggregate tok/s (Modal / Lambda) | Per-user decode tok/s (Modal / Lambda) | TTFT p50 s (Modal / Lambda) | Speedup vs own baseline, aggregate (Modal / Lambda) |
|---|---|---|---|---|---|
| Baseline | 1 | 150 / 153 | 151 / 154 | 0.26 / 0.11 | 1.00× / 1.00× |
| Baseline | 8 | 523 / 529 | 76 / 77 | 0.45 / 0.28 | 1.00× / 1.00× |
| Prefix caching | 1 | 149 / 152 | 153 / 153 | 0.58 / 0.14 | 1.00× / 0.99× |
| Prefix caching | 8 | 525 / 552 | 76 / 76 | 0.70 / 0.35 | 1.00× / 1.04× |
| Prefix caching + MTP k=3 | 1 | 312 / 324 | 320 / 327 | 0.29 / 0.15 | 2.08× / 2.12× |
| Prefix caching + MTP k=3 | 8 | 975 / 998 | 136 / 139 | 0.38 / 0.20 | 1.86× / 1.88× |

#### LiveCodeBench accuracy, 32k reasoning budget (60 problems, temperature 1.0, 1 sample)

| Config | Modal pass@1 | Lambda pass@1 | Modal easy · medium · hard | Same pass/fail, Modal vs Lambda |
|---|---|---|---|---|
| Baseline | 56.7% | 58.3% | 12/12 · 14/18 · 8/30 | 59/60 |
| Prefix caching | 58.3% | (not run) | 12/12 · 14/18 · 9/30 | - |
| Prefix caching + MTP k=3 | 56.7% | 58.3% | 12/12 · 15/18 · 7/30 | 55/60 |
