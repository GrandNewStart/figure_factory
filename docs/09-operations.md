# 9. Operations

| Task                            | Command                                                                                                               |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Connect                         | `ssh vf-ws` · second workstation: `ssh <user>@<vf-ws2-ip>` (WSL; §7.6)                                              |
| Service status / restart        | `ssh vf-ws 'systemctl --user status vf-api'` · `… restart vf-api`                                                     |
| Service log                     | `ssh vf-ws 'tail -f ~/Desktop/vision_factory_services/logs/api.log'`                                                  |
| Health                          | `.venv/bin/python -m vf health` or `curl http://<vf-ws-ip>:8000/health`                                           |
| Free GPU/RAM                    | `curl -X POST -H 'Content-Type: application/json' -d '{}' http://<vf-ws-ip>:8000/admin/unload`                    |
| Start at boot (optional)        | on the workstation: `sudo loginctl enable-linger $USER` (otherwise the service starts at login)                      |
| Re-download / add models        | edit and run `~/Desktop/vision_factory_services/download_models.sh` (resumable; use one `--include` flag per pattern) |
| Smoke tests (Mac)               | `python3 tools/smoke_generate.py` · `python3 tools/smoke_vram.py` (write to `workspace/_smoke`)                       |
| Review UI                       | http://<vf-ws-ip>:8765 · `ssh vf-ws 'systemctl --user status vf-web'` · log `~/Desktop/vision_factory/logs/web.log` |
| Deploy                          | on the Mac (the git repo): `tools/deploy_ws.sh` — rsyncs the console (vf/, docs, tools) and the GPU service (services/, common/, tools/, deploy/) to vf-ws, never workspace/, playground/ or models/; commits each copy there; restarts vf-web only if its Python changed AND no request is running; `--restart-gpu` also restarts vf-api when it is idle. Targets come from the git-ignored `.deploy.env` (`VF_DEPLOY_HOST`, `VF_CONSOLE_URL`, `VF_API_URL`) |
| Console start at boot           | on vf-ws, once: `sudo loginctl enable-linger $USER` (without it vf-web and vf-api only run while someone is logged in) |
| Test without touching real data | on vf-ws: `VF_WORKSPACE=/some/other/dir .venv/bin/python -m vf.web --host <vf-ws-ip> --port 8766`                |

**Safety rules learned in operation**

- Never pin more CPU RAM on the workstation: the text encoder already pins ~21.5 GB of 30 GB. Streaming the transformer from pinned RAM froze the machine once (hard reset). Run memory experiments under `tools/ram_watchdog.sh`.
- Run long jobs on the workstation with `nohup`; the Tailscale link has dropped for long periods before.
