# bench/provider: dedicated-endpoint comparison

This compares our single-GPU vLLM configs against a provider's **dedicated** endpoint for the same NVFP4 checkpoint: one fixed-hardware replica. It uses the same traces, client and sampling as our runs.

It replaces an earlier OpenRouter comparison, whose provider pin was silently dropped (see `../../NOTES.md`). It's run interactively from a laptop.

## Run it
```bash
read -s FIREWORKS_API_KEY; export FIREWORKS_API_KEY        # paste key at the blank prompt
export FIREWORKS_ACCOUNT_ID=<your-account-id>
uv run --with httpx python3 bench/provider/endpoint.py discover          # free: lists hardware shapes for the model
```
Pick a Hopper shape (1× H100, then 1× H200) at NVFP4. Then:
```bash
PROVIDER=fireworks SHAPE=<shape> HOURLY_USD=<price> MODE=smoke uv run --with httpx bash bench/provider/run_provider_bench.sh
PROVIDER=fireworks SHAPE=<shape> HOURLY_USD=<price> MODE=full  uv run --with httpx bash bench/provider/run_provider_bench.sh
```
- **`smoke`** (~10–15 min): verifies create → benchmark → delete.
- **`full`**: short + full agent traces, LiveCodeBench speed, and LiveCodeBench accuracy at a 32k budget (cap: 4 h).
- **Output:** results go to `results/provider_<provider>_<timestamp>/`, with `COMPARISON.md` built by `compare.py`.
- **Together:** use `PROVIDER=together`, `TOGETHER_API_KEY`, a `cr_…` config id as `SHAPE` and `MODEL=<modelName>`. Needs the Together `tg` CLI (≥ 3.0).

## Safety
- **No shape, no endpoint.** `create` refuses to run without an explicit shape from `discover`.
- **State saved first.** The endpoint's name is chosen and written to the state file *before* the create call, so teardown works even if the create response is lost.
- **Teardown on any exit.** A shell `trap` deletes the endpoint, with retries; "already gone" counts as success. Check afterwards with `endpoint.py janitor --dry-run`, which lists any leftover `provider-bench-*` endpoint (drop `--dry-run` to delete them).
- **Fireworks scale-to-zero.** Max 1 replica, min 0, 30-minute idle window, so the provider releases the GPU on its own if teardown ever fails.
- **Cost cap.** Use prepaid credit with auto-recharge off.
- **No silent mis-routing.** Every response must report a Nemotron model (`--expect-model`), otherwise the run fails with exit code 3.
- **Grading isolation.** Model-written programs are graded with `LCB_SANDBOX=unshare`: fresh user + network namespaces (no network access), a throwaway temp dir and per-test timeouts. It's not a full sandbox, since the filesystem stays accessible as your user.

## Files
| File | Purpose |
|---|---|
| `endpoint.py` | `discover / create / wait / describe / delete / janitor`: Fireworks via REST, Together via the `tg` CLI, plus `mock` |
| `run_provider_bench.sh` | create → wait → RTT → suites (same `bench_suite.sh`, traces, sampling) → compare → delete |
| `compare.py` | Markdown table: provider vs our H100 baseline / prefix caching / prefix caching + MTP, plus LiveCodeBench 32k agreement |
| `mock_server.py` | Local OpenAI-compatible mock for free end-to-end tests |
