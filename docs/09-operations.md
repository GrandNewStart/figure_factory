# 9. Operations

| Task                            | Command                                                                                                               |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Set up a machine (any layout)   | `tools/setup.sh --role all\|gpu\|console …` (README "Choose a layout"; `--help` for options)                         |
| Connect                         | `ssh ff-ws` · second workstation: `ssh <user>@<ff-ws2-ip>` (WSL; §7.6)                                              |
| Service status / restart        | `ssh ff-ws 'systemctl --user status ff-api'` · `… restart ff-api`                                                     |
| Service log                     | `ssh ff-ws 'tail -f ~/Desktop/vision_factory_services/logs/api.log'`                                                  |
| Health                          | `.venv/bin/python -m ff health` or `curl http://<ff-ws-ip>:8000/health`                                           |
| Free GPU/RAM                    | `curl -X POST -H 'Content-Type: application/json' -d '{}' http://<ff-ws-ip>:8000/admin/unload`                    |
| Start at boot (optional)        | on the workstation: `sudo loginctl enable-linger $USER` (otherwise the service starts at login)                      |
| Re-download / add models        | edit and run `~/Desktop/vision_factory_services/download_models.sh` (resumable; use one `--include` flag per pattern) |
| Smoke tests (Mac)               | `python3 tools/smoke_generate.py` · `python3 tools/smoke_vram.py` (write to `workspace/_smoke`)                       |
| Review UI                       | http://<ff-ws-ip>:8765 · `ssh ff-ws 'systemctl --user status ff-web'` · log `~/Desktop/vision_factory/logs/web.log` |
| Deploy                          | on the Mac (the git repo): `tools/deploy_ws.sh` — rsyncs the console (ff/, docs, tools) and the GPU service (services/, common/, tools/, deploy/) to ff-ws, never workspace/, playground/ or models/; commits each copy there; restarts ff-web only if its Python changed AND no request is running; `--restart-gpu` also restarts ff-api when it is idle. Targets come from the git-ignored `.deploy.env` (`FF_DEPLOY_HOST`, `FF_CONSOLE_URL`, `FF_API_URL`) |
| Console start at boot           | on ff-ws, once: `sudo loginctl enable-linger $USER` (without it ff-web and ff-api only run while someone is logged in) |
| Test without touching real data | on ff-ws: `FF_WORKSPACE=/some/other/dir .venv/bin/python -m ff.web --host <ff-ws-ip> --port 8766`                |

**Safety rules learned in operation**

- Never pin more CPU RAM on the workstation: the text encoder already pins ~21.5 GB of 30 GB. Streaming the transformer from pinned RAM froze the machine once (hard reset). Run memory experiments under `tools/ram_watchdog.sh`.
- Run long jobs on the workstation with `nohup`; the Tailscale link has dropped for long periods before.
