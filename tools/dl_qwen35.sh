#!/usr/bin/env bash
cd "$(dirname "$0")/../models" && ../.venv/bin/hf download Qwen/Qwen3.5-9B --local-dir Qwen__Qwen3.5-9B > ../logs/download_qwen35.log 2>&1
echo "DL_EXIT=$?" >> ../logs/download_qwen35.log
