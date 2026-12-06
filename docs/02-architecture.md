# 2. Architecture

```
┌──────────────────────── Console ────────────────────────┐          ┌────────────── GPU service ──────────────┐
│  Web UI (:8765) · review cards · history · 3D editor    │          │  ff-api (FastAPI, :8000), stateless     │
│        ▲ decisions                                      │   REST   │    /generate /inpaint /refine /matte    │
│  ff.web ─► Orchestrator (state machine) ────────────────┼─────────►│    /pose/* /identity/analyze            │
│              │  Agent (prompts, JSON validation)        │◄─────────┼─   /llm/chat /body/* /health /models    │
│              ▼ writes                                   │  images  │  ModelManager: VRAM budget, RAM floor   │
│  Workspace: workspace/requests/{id}/…, library          │  + meta  │  Qwen-Image-2.1, ControlNet, FLUX.2,    │
│  CLI (python -m ff)                                     │          │  DWPose, BiRefNet, Qwen3.5-9B           │
└─────────────────────────────────────────────────────────┘          └─────────────────────────────────────────┘
                                                                         … any number of GPU services (§7.6)
```

- **Console: state and decisions.** The orchestrator runs each request as a sequence of steps, writes every input,
  output and decision to the workspace, and stops for review after each step. Only the console holds data.
- **GPU service: stateless compute.** Each call carries its inputs (prompt, parameters, base64 images) and returns
  outputs (base64 images + metadata). Nothing request-specific is stored; only model weights stay loaded between
  calls.
- **Agent.** Builds the character sheet, writes the generate prompt, revises prompts from feedback and reads reference images. The model (Qwen3.5-9B) runs on
  a GPU service via `/llm/chat`; its prompts and JSON validation live in the console (`ff/agent.py`). It never
  approves anything.
- **Deployment.** The two sides talk only over HTTP, so they can share one machine or run on different ones. One
  console can use any number of GPU services (`FF_API_URLS`) and routes each call to the least busy one that can take
  it (§7.6). A GPU service reachable over a network can require a shared token (`FF_API_TOKEN`, §7.7).
  `tools/setup.sh --role all|gpu|console` sets up each machine (README, "Choose a layout").
