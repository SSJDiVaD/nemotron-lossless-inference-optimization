### Dedicated-endpoint comparison: together vs our single H100

- **Provider endpoint:** `<project>/provider-bench-1794756857`; shape `cr_Ch1Mj2AWhF5dHCiw92Dy4`; one replica, autoscaling off.
- **Network round trip from the benchmark runner:** 204 ms (median TCP connect). *Adj.* columns subtract it from the provider's TTFT. Ours were measured with the client on the same host.
- **Same traces, client, sampling and thinking settings as our runs.** Every provider response was checked to report a Nemotron model (`--expect-model`).

- **Models reported by provider responses:** {"<project>/provider-bench-1794756857|None": 150}, {"<project>/provider-bench-1794756857|None": 160}, {"<project>/provider-bench-1794756857|None": 24}, {"<project>/provider-bench-1794756857|None": 40}, {"<project>/provider-bench-1794756857|None": 8}

#### Full agent trace (32 sessions × 5 turns, ~22k-token prompts)

| Concurrency | Config | TTFT p50 | TTFT p50 (adj.) | TTFT p99 | Per-user decode | Aggregate |
|---|---|---|---|---|---|---|
| 1 | **provider (dedicated)** | 0.67 s | 0.47 s | 1.43 s | 550 tok/s | 213 tok/s |
| 1 | baseline | 1.41 s | — | 1.43 s | 153 tok/s | 83 tok/s |
| 1 | ours: prefix caching (multi-user) | 0.18 s | — | 1.73 s | 153 tok/s | 127 tok/s |
| 1 | ours: prefix caching + MTP k=3 (interactive) | 0.12 s | — | 1.57 s | 351 tok/s | 255 tok/s |
| 8 | **provider (dedicated)** | 1.26 s | 1.05 s | 2.57 s | 230 tok/s | 803 tok/s |
| 8 | baseline | 1.51 s | — | 8.73 s | 21 tok/s | 150 tok/s |
| 8 | ours: prefix caching (multi-user) | 0.30 s | — | 6.76 s | 61 tok/s | 378 tok/s |
| 8 | ours: prefix caching + MTP k=3 (interactive) | 1.14 s | — | 6.82 s | 52 tok/s | 329 tok/s |
| 32 | **provider (dedicated)** | 2.47 s | 2.26 s | 7.69 s | 72 tok/s | 1185 tok/s |
| 32 | baseline | 11.55 s | — | 41.62 s | 8 tok/s | 178 tok/s |
| 32 | ours: prefix caching (multi-user) | 1.63 s | — | 19.08 s | 13 tok/s | 371 tok/s |
| 32 | ours: prefix caching + MTP k=3 (interactive) | 21.11 s | — | 26.76 s | 44 tok/s | 292 tok/s |

#### LiveCodeBench speed (full trace)

| Concurrency | Config | TTFT p50 | Per-user decode | Aggregate |
|---|---|---|---|---|
| 1 | **provider (dedicated)** | 0.55 s | 519 tok/s | 481 tok/s |
| 1 | baseline | 0.11 s | 154 tok/s | 153 tok/s |
| 1 | ours: prefix caching (multi-user) | 0.14 s | 153 tok/s | 152 tok/s |
| 1 | ours: prefix caching + MTP k=3 (interactive) | 0.15 s | 327 tok/s | 324 tok/s |
| 8 | **provider (dedicated)** | 0.65 s | 271 tok/s | 1853 tok/s |
| 8 | baseline | 0.28 s | 77 tok/s | 529 tok/s |
| 8 | ours: prefix caching (multi-user) | 0.35 s | 76 tok/s | 552 tok/s |
| 8 | ours: prefix caching + MTP k=3 (interactive) | 0.20 s | 139 tok/s | 998 tok/s |

#### LiveCodeBench accuracy, 32k reasoning budget (60 problems, temperature 1.0, 1 sample)

| Config | pass@1 | Easy · medium · hard | No code block | Same pass/fail as our baseline | Same as our optimized |
|---|---|---|---|---|---|
| **provider (dedicated)** | 55.0% | 12/12 · 15/18 · 6/30 | 25 | 56/60 | 52/60 |
| ours: baseline | 58.3% | 12/12 · 14/18 · 9/30 | 23 | 60/60 | 56/60 |
| ours: prefix caching + MTP k=3 | 58.3% | 12/12 · 14/18 · 9/30 | 23 | 56/60 | 60/60 |
