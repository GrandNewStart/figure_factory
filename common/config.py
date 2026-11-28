"""Static configuration for the Vision Factory services (workstation side)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"

HOST = os.environ.get("VF_HOST", "127.0.0.1")  # bind address; set VF_HOST to the address clients use
PORT = int(os.environ.get("VF_PORT", "8000"))

# VRAM budget the ModelManager plans against (RTX 5060 Ti: 15.48 GiB usable).
VRAM_BUDGET_GB = float(os.environ.get("VF_VRAM_BUDGET_GB", "15.0"))

QWEN21 = {
    "base": MODELS_DIR / "Qwen__Qwen-Image-2.1",
    "turbo": MODELS_DIR / "Qwen__Qwen-Image-2.1-Turbo",
}
QWEN21_DEFAULT_STEPS = {"base": 40, "turbo": 8}

# Measured 2026-11-28 (tools/probe_qwen21.py, 1024x1024):
#   FP8 transformer resident 6.6GB + VAE 0.6GB; peak during load/quantize 14.1GB;
#   VAE decode with 768px tiles peaks at 11.0GB total. 256/512px tiles leave visible seams.
QWEN21_RESIDENT_GB = 7.3
QWEN21_LOAD_PEAK_GB = 14.5
QWEN21_VAE_TILE = 768

# Native RGBA output carries faint alpha noise (most background pixels at alpha 1-4).
ALPHA_NOISE_FLOOR = 8

MAX_SIDE = 2048
