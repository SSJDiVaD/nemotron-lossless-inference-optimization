# Notes: plan vs. what actually happened

The original plan assumed one 8×B200 Lambda node split into 8 parallel single-GPU "lanes", benchmarked head-to-head
against a Fireworks dedicated deployment of the same checkpoint, within a 4-hour window and a $200 budget covering
all spend (GPU rental plus any inference-provider API usage). This file records every
deviation from that plan, why it happened, and how it affects the results.

## Constraints that changed

| Planned | Actual | Why | Effect on results |
|---|---|---|---|
| 8×B200 node (8 parallel lanes) | **1× H100 SXM**, later **+1× GH200** and **+1× H100 PCIe** | Lambda had no B200/H200/H100 multi-GPU capacity; only A10/A100 were listed at the start. Single GPUs were grabbed by a polling script (`bench/snap_gpus.py`) as they appeared | Lanes ran sequentially per box; each box has its **own baseline**, and speedups are only reported against the same GPU's baseline |
| DeepSeek V4.1 Flash | **Nemotron 3.5 Super VL, NVFP4** | DeepSeek V4.1 Flash is ~511 GB (needs 8× H200/B200) and has no MTP heads; Nemotron fits one GPU and ships MTP heads | — |
| Fireworks dedicated deployment as the comparison | **Together, via OpenRouter** (provider pinned, no fallbacks) | Fireworks offered this model only on dedicated 4× B200 (~$52/hr); not serverless | Provider hardware unknown (likely Blackwell), shared multi-tenant, includes OpenRouter routing overhead. Same NVFP4 precision. Used as a reference point, not an apples-to-apples hardware comparison |
| $200 total budget (Lambda + provider API) | **~$25–30 spent** (est.: ~$22 Lambda GPU-hours + a few dollars of OpenRouter tokens) | Single GPUs are cheap; time and GPU availability, not money, were the constraints | — |

## Setup problems hit (and fixed) — all now automated in `deploy/setup.sh` / `bench/setup_node.sh`

1. **FlashInfer kernels silently disabled** — Lambda Stack has no `nvcc`, so vLLM fell back to slower kernels.
   Fix: `vllm download-kernels` (needed `pip` inside the uv venv).
2. **HUMMING NVFP4 kernel failed to JIT** (`libnvrtc-builtins.so.13.0` not found) — fix: put the venv's
   `nvidia/cu13/lib` on `LD_LIBRARY_PATH`.
3. **Out of memory on 1× H100 80 GB** — 70 GB of weights + 8k-token prefill profiling. Fix: cap prefill chunks to
   2048 tokens and 32 concurrent sequences (scheduling limits only; lossless).
4. **MTP didn't fit on the H100** (KV cache −1.1 GiB). Fix: `--language-model-only` (skip the unused vision encoder)
   + 0.97 memory utilization. Side effect: KV cache grew **6×** (1.0 → 6.3 GiB), and c=8 TTFT improved 3.5× on its own.
   All H100 results were re-run with these settings (the earlier "v1" results are archived in `results/h100_v1_archive`).
5. **GH200: driver 570 (CUDA 12.8) vs CUDA 13 wheels** — fix: NVIDIA's `cuda-compat-13-0` forward-compatibility
   package (no driver upgrade, no reboot). Same on the H100 PCIe box.
6. **GH200 (aarch64): vLLM's video-input profiling triggers a gcc `-march` error** — fix: `--language-model-only`.
7. **vLLM 0.33 flag changes vs. the plan**: `--no-enable-prefix-caching` → `--disable-prefix-caching`;
   `--mamba-cache-mode` deprecated (no-op). Model-card flags for hybrid prefix caching used instead.
8. **Trace token counts**: the first synthetic agent traces were sized by a character heuristic and exceeded the 40k
   context; regenerated with the model's tokenizer (all prompts 21–22k tokens). All boxes used byte-identical traces.

## Bugs in my own tooling (caught and fixed during the run)

- **Greedy-equivalence check was initially vacuous**: with a 256-token cap the model spends every token reasoning, but
  the client saved only the final `content` (empty for ~90% of prompts). Fixed to save and compare reasoning + content;
  H100 captures were redone.
- **`env.sh` ended with a failing `[[ … ]] &&` test**, which made scripts under `set -e` exit silently (cost the
  accuracy box ~18 min).
- **Overwriting a running bash script** corrupts it (bash reads scripts incrementally) — one GH200 job had to be relaunched.

## Methodology decisions worth knowing

- **Lossless definition**: published checkpoint unchanged (NVFP4 experts, FP8 projections, FP8 KV cache with the
  checkpoint's calibrated scales). Excluded as lossy: FP16 Mamba SSM state (model card suggests it), FP8/INT8 MARLIN
  activations, FP16 accumulation.
- **Token-exact greedy matching is not a usable lossless test for this model**: the *same* baseline config diverges
  from itself across batch sizes (GH200: 1/40 exact matches, divergence ~8% into the output) because batch shape
  changes kernel reduction order and long reasoning has many near-ties. Losslessness is argued by construction
  (same weights/KV format; MTP uses rejection sampling, which preserves the output distribution; prefix caching
  reuses KV computed for the identical prefix) and verified empirically by task accuracy at equal budgets.
- **LiveCodeBench**: 60 most recent problems of the public v6 set (2025-03-08 … 2025-04-06; 30 hard / 18 medium / 12
  easy), one sample at temperature 1.0 / top-p 0.95 (model-card sampling), graded by a re-implementation of the LCB
  harness (same grader for every endpoint). Used for **relative** comparison, not to reproduce the model card's 87.4.
  An 8k reasoning budget truncates ~half of the answers; the 32k runs truncate ~a third.
- **Agent trace is synthetic** (not an official dataset): 15.5k-token prefix shared by all sessions + 6k per-session
  files + multi-turn diff edits, canned assistant turns for byte-identical prompts. Prefix-caching gains depend on the
  shared-prefix fraction, which is an assumption.
- **Noise floor**: repeated baselines on the same box agree within ~1.5% (H100) and ~0.3% (GH200).

## Planned but not done

- B200 run (native FP4): no capacity appeared on Lambda during the window.
- SGLang comparison, n-gram speculation, CPU KV offload lane (no spare GPUs; offload irrelevant once the KV cache fit).
- SWE-bench-style real-trajectory replay; vLLM batch-invariant mode for bit-exact verification.

## Post-mortem: the "Together via OpenRouter" comparison (found after publishing)

- **What happened:** the provider comparison was meant to be pinned to Together, via OpenRouter's `provider` field. But `bench_suite.sh` sources `env.sh`, which *unconditionally* reset `BENCH_EXTRA_BODY`, silently dropping the pin. Every recorded request body showed only the thinking flag, and OpenRouter's logs showed requests served by several providers (e.g. CoreWeave).
- **Why it wasn't caught:** we verified the configuration we *set*, not the request actually *sent*, and the client didn't record which provider served each response.
- **Fixes:**
  - `env.sh` now respects a caller's `BENCH_EXTRA_BODY`.
  - `bench.py` records each response's reported model and provider, and `--expect-model` fails a run on any mismatch.
  - The comparison was redone on **dedicated** hardware (see below).
- **The dedicated rerun:** the interviewer asked for the same hardware, a dedicated deployment and a side-by-side comparison.
  - Fireworks offered this checkpoint only on 4× B200 or larger.
  - DeepInfra's dedicated form couldn't select the NVFP4 checkpoint.
  - Hugging Face Endpoints had no H100, and no H200 quota.
  - Together needed a deposit to check its options, and serves a 4-bit KV cache.
  - So our three H100 configs were re-run on **dedicated, pinned Modal H100s** (`bench/provider/`). Decode speed, throughput, speedups and accuracy reproduced within ~1–5% (REPORT.md, "Reproduction on a second provider"). Total Modal spend was ~$10.
- **Tooling lessons from the Modal runs:**
  - Modal printed the endpoint URL wrapped across two lines, so the parser missed it, and teardown was only armed after a *successful* create. The live app was reattached by hand within a minute. Now teardown is armed before create, and wrapped output is parsed.
  - Grading model-written code on a laptop runs in fresh user and network namespaces (`LCB_SANDBOX=unshare`). This was verified to reproduce the GPU-box grades on 60/60 problems.

## The Together dedicated-endpoint comparison (our stack vs a provider's stack)

- **Why Together:** it was the cheapest way to compare against a provider's *own* optimized engine on a dedicated, fixed-size deployment of the same NVFP4 checkpoint. The only config offered was 1× B200 ($8.99/h, Together's MTP, 4-bit KV per its model page). Hugging Face Endpoints and NIM run vLLM, so they would compare vLLM against vLLM.
- **Budget guard:** `CREDIT_USD` caps endpoint time at 85% of prepaid credit. Suites run in priority order, and the 32k accuracy run shrinks its problem count to fit. Not needed in the end: everything finished in 12 minutes, 0.36 h of endpoint time in total (≈ $3.24).
- **Tooling lessons:**
  - Together's CLI needs `--project` for mutating commands in `--json` mode, and deletes only by `ep_…` ID, not by name.
  - Requests use the model name `<project>/<endpoint>`.
  - Deletion is refused (HTTP 409 "failed precondition") while the deployment is still `STOPPING`. The idempotent retry in `endpoint.py delete` handled it, and the endpoint was gone ~30 s later.
  - At 32 concurrent users, 2 of 32 sessions got HTTP 429 on their first request, even on a dedicated endpoint. Our client doesn't retry, so that run has 150/160 requests.
- **Interpretation caveat:** B200 vs Hopper is a hardware-generation gap. REPORT.md gives a rough bandwidth-scaled single-user decode figure; the clean control would be our own stack on a B200.
