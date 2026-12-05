# Appendix — Environment

|          | Workstation                                                                                                                                                 | Mac                                              |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| Host     | `ff-ws` (Tailscale `<ff-ws-ip>`). Second: `ff-ws2` (Windows + WSL2, Tailscale `<ff-ws2-ip>`)                        | MacBook (Apple silicon)                           |
| OS       | Ubuntu 24.04.4                                                                                                                                              | macOS                                            |
| Hardware | Ryzen 5 7500F, 30 GB RAM, RTX 5060 Ti 16 GB (Blackwell, sm_120), driver 580.173 (CUDA 13.0). ff-ws2: 16 cores, 31 GB (WSL gets 29), RTX 5060 Ti 16 GB, Windows driver 610.88 | —                                                |
| Python   | 3.12 `.venv`: torch 2.14.1+cu130, diffusers (git main, `QwenImage21Pipeline`), transformers 5.24, torchao 0.18, onnxruntime-gpu 1.32, fla 0.6, kornia, timm | 3.14 `.venv`: fastapi, uvicorn, pydantic, pillow |
| Services | `ff-api.service` (systemd user unit) on :8000; `ff-web.service` (review console + workspace) on <ff-ws-ip>:8765 since 2026-12-02                      | edits + `tools/deploy_ws.sh`; browser only        |
