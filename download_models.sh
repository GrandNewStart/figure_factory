#!/usr/bin/env bash
# Downloads pipeline weights into models/<org>__<repo>. Re-runnable (resumes / skips done files).
set -euo pipefail
cd "$(dirname "$0")/models"
HF=${HF:-$(dirname "$0")/../.venv/bin/hf}
dl(){ local repo=$1; shift; echo "=== $repo $(date +%T)"; $HF download "$repo" --local-dir "${repo/\//__}" "$@"; }
dl Qwen/Qwen-Image-2.1
dl Qwen/Qwen-Image-2.1-Turbo --exclude "text_encoder/*"
[ -e Qwen__Qwen-Image-2.1-Turbo/text_encoder ] || ln -s ../Qwen__Qwen-Image-2.1/text_encoder Qwen__Qwen-Image-2.1-Turbo/text_encoder
dl alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union
dl yzd-v/DWPose --include dw-ll_ucoco_384.onnx --include yolox_l.onnx
dl ZhengPeng7/BiRefNet_HR-matting
dl Bingsu/adetailer --include face_yolov8m.pt --include hand_yolov8s.pt
dl Qwen/Qwen3.5-9B
echo "=== ALL DONE $(date +%T)"; du -sh ./*
