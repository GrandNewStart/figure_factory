# 2. Architecture

```
┌────────────────────────── Mac ──────────────────────────┐        ┌──────── Workstation (GPU) ─────────┐
│  Review UI  (browser, http://127.0.0.1:8765)             │        │  vf-api  (FastAPI, <vf-ws-ip>:8000)│
│    • review cards · history tree · 3D pose editor        │        │    stateless endpoints:            │
│            ▲ decisions                                   │        │    /generate /pose/* /matte        │
│  vf.web server ─► Orchestrator (state machine) ─ REST ───┼──────► │    /refine /identity/analyze       │
│                     │  Agent (prompts, JSON checks)      │◄───────┼─   /llm/chat /health /models       │
│                     ▼ writes                             │ images │  ModelManager                      │
│  Workspace  workspace/requests/{id}/… (Mac only)          │ + meta │    VRAM budget · RAM floor · LRU   │
│  CLI  (python -m vf)                                      │        │  Models: Qwen-Image-2.1, ControlNet│
└──────────────────────────────────────────────────────────┘        │    DWPose, BiRefNet, Qwen3.5-9B     │
                                                                    └────────────────────────────────────┘
                         connection: Tailscale (private network); SSH alias `vf-ws`
```

A second workstation, **vf-ws2** (Windows + WSL Ubuntu, <vf-ws2-ip>:8000), runs the same service and models; the
console spreads work over both (§7.6).

**Since 2026-12-02 the console and the workspace run on vf-ws, not the Mac** (owner requirement). The
diagram's "Mac" box is now the `vf-web` service on vf-ws: the review server, orchestrator, agent prompts and
`workspace/` live in `~/Desktop/vision_factory/` there, next to the GPU service. Any browser on the tailnet opens it
at **http://<vf-ws-ip>:8765** (the Mac, the phone). The GPU services stay stateless; only the console holds data.
The Mac keeps the source copy that is edited and deployed (§9) — since 2026-12-04 the single git repository of
console and GPU service (figure_factory; the workstations keep their two runtime folders, filled by `tools/deploy_ws.sh`) — plus the old workspace as a backup snapshot taken at
the move (not used any more: never start the Mac console against it).

- **Workstation: stateless compute.** Each call carries its inputs (prompt, parameters, base64
  images) and returns outputs (base64 images + metadata). Nothing request-specific is stored. Only
  model weights stay loaded between calls.
- **Console (on vf-ws since 2026-12-02): state and decisions.** The orchestrator runs each request as a sequence of steps, writes
  every input, output and decision to the workspace, and stops for review after each step.
- **Agent.** Writes the plan, revises prompts from feedback, and reads reference images. It runs as
  **Qwen3.5-9B on the workstation** via `/llm/chat`. Prompts and JSON validation live on the Mac
  (`vf/agent.py`). It never approves anything.
