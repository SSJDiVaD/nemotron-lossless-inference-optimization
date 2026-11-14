"""Dedicated 1x H100 vLLM deployment on Modal for the side-by-side comparison.

Same engine version (vLLM 0.33.0), same NVFP4 checkpoint and same flag sets as our Lambda H100 runs.
Deployed/stopped by bench/provider/endpoint.py (provider "modal"); not meant to be run by hand, but you can:
  MODAL_BENCH_CONFIG=baseline MODAL_BENCH_KEY=<random> MODAL_BENCH_APP=provider-bench-baseline modal deploy bench/provider/modal_app.py
  modal app stop provider-bench-baseline

The endpoint is protected by vLLM's --api-key (Modal web endpoints are public by default).
"""
import os
import subprocess

import modal

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
REVISION = "3acb09951cff50cda7be0200ebbad2c15a3e63ba"  # the revision benchmarked on Lambda

# Our H100 flags (bench/h100_flags.sh): text-only + 0.97 memory so the model fits one 80 GB GPU.
COMMON = ("--trust-remote-code --max-model-len 40960 --gpu-memory-utilization 0.97 --max-num-batched-tokens 2048 "
          "--max-num-seqs 32 --reasoning-parser nemotron_v3 --language-model-only")
PC = "--enable-prefix-caching --enable-mamba-shared-prefix-checkpoint --block-size 64 --prefix-match-unit 64"
MTP3 = "--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":3}'"
CONFIGS = {
    "baseline": f"{COMMON} --disable-prefix-caching",
    "pc": f"{COMMON} {PC}",                # our H100 multi-user config
    "pcmtp": f"{COMMON} {PC} {MTP3}",      # our H100 interactive config
}

CONFIG = os.environ.get("MODAL_BENCH_CONFIG", "baseline")
APP_NAME = os.environ.get("MODAL_BENCH_APP", f"provider-bench-{CONFIG}")
app = modal.App(APP_NAME)

# Same install as on Lambda: pip vLLM 0.33.0 (CUDA 13 wheels) on Python 3.12. (Modal can't detect Python in the
# vllm/vllm-openai Docker image, which only ships python3.)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.33.0", "huggingface_hub[hf_xet]", "pip")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
hf_cache = modal.Volume.from_name("provider-bench-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("provider-bench-vllm-cache", create_if_missing=True)

# Values are captured at deploy time (on your machine) and delivered to the container as a private secret.
settings = modal.Secret.from_dict({
    "VLLM_ARGS": CONFIGS[CONFIG],
    "VLLM_API_KEY": os.environ.get("MODAL_BENCH_KEY", ""),
    "BENCH_CONFIG": CONFIG,
})


@app.function(
    image=image,
    gpu="H100!",               # exactly H100 80GB (the "!" forbids Modal's automatic upgrade to H200)
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[settings],
    timeout=24 * 3600,
    scaledown_window=30 * 60,  # safety net: container exits after 30 idle minutes even if `app stop` fails
    min_containers=1,
    max_containers=1,          # one dedicated replica, fixed
)
@modal.concurrent(max_inputs=256)
@modal.web_server(port=8000, startup_timeout=60 * 60)  # first start downloads ~70 GB of weights
def serve():
    subprocess.run(["bash", "-c", "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"])
    # FlashInfer kernels (same fix as on Lambda). Needs a GPU to detect the device, so it runs at startup, not build.
    subprocess.run(["bash", "-c", "vllm download-kernels 2>&1 | tail -n 3 || true; pip list 2>/dev/null | grep -i flashinfer"])
    # NVRTC (HUMMING FP4 kernels) dlopens libnvrtc-builtins by name; put pip-installed CUDA libs on the loader path.
    find = ("python3 -c \"import glob,os;print(':'.join(sorted({os.path.dirname(p) for p in "
            "glob.glob('/usr/local/lib/python3*/dist-packages/nvidia/*/lib/libnvrtc-builtins*')+"
            "glob.glob('/usr/local/lib/python3*/site-packages/nvidia/*/lib/libnvrtc-builtins*')})))\"")
    # eval: VLLM_ARGS contains quoted JSON (MTP config) that must be re-parsed by the shell.
    cmd = (f"export LD_LIBRARY_PATH=$({find}):${{LD_LIBRARY_PATH:-}}; "
           f"eval exec vllm serve {MODEL} --revision {REVISION} --served-model-name nemotron "
           f"--host 0.0.0.0 --port 8000 --api-key \"\\$VLLM_API_KEY\" \"$VLLM_ARGS\"")
    subprocess.Popen(["bash", "-c", cmd])
