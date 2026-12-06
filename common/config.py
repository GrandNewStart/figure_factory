"""Static configuration for the figure_factory GPU service (workstation side)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"

HOST = os.environ.get("FF_HOST", "127.0.0.1")  # bind address; set FF_HOST to the address clients use
PORT = int(os.environ.get("FF_PORT", "8000"))
# Kinds of calls this host would rather not take, reported in /health so consoles send them to another GPU service
# when one is available (comma-separated): control (ControlNet generation, masked area regeneration), refine, flux2.
# E.g. a GPU that loses part of its VRAM to the OS (Windows + WSL) runs ~14 GB jobs 3-4x slower: FF_AVOID=control,refine
AVOID = tuple(x.strip() for x in os.environ.get("FF_AVOID", "").split(",") if x.strip())
# Optional shared secret. When set, every endpoint except /health requires "Authorization: Bearer <token>" (consoles
# send their FF_API_TOKEN). Use it whenever the service listens on an address other machines can reach.
API_TOKEN = os.environ.get("FF_API_TOKEN", "").strip() or None

# VRAM budget the ModelManager plans against (RTX 5060 Ti: 15.48 GiB usable).
# 14.5 (not 15.0): the CUDA context and allocator fragmentation take ~0.5-1GB of the 15.48GB card.
# At 15.0, a job estimated at 14.98GB ran out of memory (2026-11-28).
VRAM_BUDGET_GB = float(os.environ.get("FF_VRAM_BUDGET_GB", "14.5"))

QWEN21 = {
    "base": MODELS_DIR / "Qwen__Qwen-Image-2.1",
    "turbo": MODELS_DIR / "Qwen__Qwen-Image-2.1-Turbo",
}
QWEN21_DEFAULT_STEPS = {"base": 40, "turbo": 8}

# Measured 2026-11-28 (tools/probe_qwen21.py, 1024x1024):
#   FP8 transformer resident 6.6GB + VAE 0.6GB; peak during load/quantize 14.1GB;
#   VAE decode with 768px tiles peaks at 11.0GB total. 256/512px tiles leave visible seams.
QWEN21_RESIDENT_GB = 7.3
# Text encoder pinned in CPU RAM: MemAvailable drops by ~22.5GB once it is loaded (2026-11-28).
QWEN21_TE_RAM_GB = 22.5
QWEN21_TE_RAM_LOAD_PEAK_GB = 1.0
# Pin the whole text encoder up front (fast transfers). WSL caps pinned host memory (~14GB on a 28GB VM),
# so a WSL host sets FF_TE_PIN=0: each layer is pinned only while it is copied (same weights and output, slower).
TE_PIN_MEMORY = os.environ.get("FF_TE_PIN", "1") != "0"

# System RAM that must stay available after any model load (the box froze once when it didn't).
RAM_FLOOR_GB = float(os.environ.get("FF_RAM_FLOOR_GB", "3.0"))
QWEN21_LOAD_PEAK_GB = 14.5
QWEN21_VAE_TILE = 768

# References are resized to this side² area before encoding (see PIPELINE_PLAN.md "VRAM strategy").
DEFAULT_REF_RESOLUTION = 768

# VRAM estimator coefficients (GiB; tokens = (w/16)*(h/16)).
# Fitted 2026-11-28 from tools/probe_refs.py (19 runs, 0-5 refs x 512/768/1024, kv on/off, out 1024²);
# every per-token coefficient was linear to within ±0.000002 across the grid.
QWEN21_VRAM = {
    "resident": 7.3,                  # FP8 transformer + VAE on GPU
    "encode_fixed": 1.18,             # streamed text-encoder layers + text activations
    "encode_per_ref_token": 0.000252, # text encoder's vision tower on the reference images
    "denoise_fixed": 0.0,
    "act_per_token": 0.000245,        # transformer activations over output + reference tokens
    "kv_per_token": 0.000492,         # reference KV cache (theory: 32 x 2 x 4096 x 2B = 0.000488)
    "decode_fixed": 3.7,              # 768px-tiled VAE decode at 1024² (KV cache already freed)
    "decode_per_token": 0.0,          # flat 11.0GB total from 1024² to 2048² (tiled), probe_refs --sizes
    "control_act_per_token": 0.00022, # control stream + skips; fitted from 1 ref@768 + 896x1152 run (denoise 13.93GB)
    # each extra control image (e.g. a normal map next to the skeleton): +0.9GB measured on 1 ref@768 + 896x1152
    # (peak 14.8GB vs 13.9GB estimated without it; two OOMs on 2026-11-30 before this term existed)
    "extra_control_act_per_token": 0.00015,
}

# Native RGBA output carries faint alpha noise (most background pixels at alpha 1-4).
ALPHA_NOISE_FLOOR = 8

MAX_SIDE = 2048

# ControlNet-Union (pose/depth/...). bf16 7.0GB on disk -> FP8 control blocks ~3.6GB on GPU.
CONTROL_RESIDENT_GB = 3.7
CONTROL_LOAD_PEAK_GB = 4.3   # block-by-block load + quantize

# Local planner LLM. Measured 2026-11-28 (tools/probe_llm.py): FP8 load 9.9s, VRAM 10.7GB resident,
# 11.05GB peak with one 1024² image; RAM +0.4GB while loading (mmap -> GPU). Without the
# causal_conv1d kernel: ~5-14 tok/s (non-thinking plan ~30s, thinking ~2min).
LLM_PATH = MODELS_DIR / "Qwen__Qwen3.5-9B"
# SMPL-X browser assets built by tools/build_smplx_assets.py from the owner-downloaded model (research licence)
SMPLX_BUILD_DIR = MODELS_DIR / "smplx" / "build"
LLM_RESIDENT_GB = 10.8
LLM_LOAD_PEAK_GB = 11.2
LLM_RAM_LOAD_PEAK_GB = 1.5
LLM_MAX_IMAGE_SIDE = 1024
