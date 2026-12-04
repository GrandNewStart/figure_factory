#!/usr/bin/env bash
# Downloads the GPU service's weights into models/<org>__<repo>. Re-runnable (resumes / skips done files).
# Gated / licensed: FLUX.2 klein needs `hf auth login` with an account that accepted its terms on Hugging Face.
# SMPL-X is not downloaded here: register at https://smpl-x.is.tue.mpg.de, put SMPLX_{NEUTRAL,MALE,FEMALE}.npz in
# models/smplx/ and run `python -I tools/build_smplx_assets.py`.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
HF=${HF:-$ROOT/.venv/bin/hf}
mkdir -p "$ROOT/models" && cd "$ROOT/models"
dl(){ local repo=$1; shift; echo "=== $repo $(date +%T)"; "$HF" download "$repo" --local-dir "${repo/\//__}" "$@"; }
dl Qwen/Qwen-Image-2.1
dl Qwen/Qwen-Image-2.1-Turbo --exclude "text_encoder/*"
[ -e Qwen__Qwen-Image-2.1-Turbo/text_encoder ] || ln -s ../Qwen__Qwen-Image-2.1/text_encoder Qwen__Qwen-Image-2.1-Turbo/text_encoder
dl alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union
dl yzd-v/DWPose --include dw-ll_ucoco_384.onnx --include yolox_l.onnx
dl ZhengPeng7/BiRefNet_HR-matting
dl Bingsu/adetailer --include face_yolov8m.pt --include hand_yolov8s.pt
dl Qwen/Qwen3.5-9B
# optional second image model (selectable per generation); gated: accept the terms first
dl black-forest-labs/FLUX.2-klein-9B --exclude flux-2-klein-9b.safetensors || echo "skipped FLUX.2 klein (gated: accept its terms on Hugging Face, then re-run)"
dl thedeoxen/refcontrol-FLUX.2-klein-9B-reference-pose-lora
echo "=== ALL DONE $(date +%T)"; du -sh ./*
