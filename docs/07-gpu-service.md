# 7. Workstation service (GPU)

## 7.1 Layout

```
~/Desktop/vision_factory_services/        (git repository)
  .venv/                     Python 3.12, PyTorch 2.14.1+cu130
  services/api.py            FastAPI app (endpoints below)
  services/stages/           generate.py, controlnet.py, pose.py, matte.py, refine.py, identity.py, llm.py
  common/                    config.py, model_manager.py, gpu.py, imageio.py
  models/                    weights (git-ignored)
  logs/                      api.log, probe outputs (git-ignored)
  tools/                     probes, smoke tests, ram_watchdog.sh
  download_models.sh · requirements.txt · deploy/vf-api.service
```

## 7.2 API reference

Base URL `http://<vf-ws-ip>:8000` (Tailscale address only; no authentication — the tailnet is the
boundary). Images travel as base64 PNG/JPEG.

| Endpoint                                             | Purpose                                          | Main inputs → outputs                                                                                                                                                                                                                                                                                                                         |
| ---------------------------------------------------- | ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /health`                                        | GPU/RAM status, busy job, queue, loaded models   | —                                                                                                                                                                                                                                                                                                                                             |
| `GET /models`                                        | Registered models, residency, VRAM/RAM figures   | —                                                                                                                                                                                                                                                                                                                                             |
| `POST /generate`                                     | Text-to-image, reference-based edits, ControlNet, image-to-image | `prompt`, `model` (`turbo`\|`base`), `references[]` (≤10), `width`/`height`, `steps`, `seed`, `ref_resolution`, `vram_mode` (`auto`\|`standard`\|`no_kv_cache`), `rgba`, `control_image`, `control_scale`, `extra_controls[]` (`image_b64`, `scale`, `kind`, `end`), `init_image` + `strength` (image-to-image: the last `strength` share of the sigma schedule, from the encoded image noised to its first sigma) → `image_png_b64`, `meta` (VRAM mode, estimate, peaks per phase, timings) |
| `POST /pose/extract`                                 | DWPose                                           | `image_b64` → `pose` JSON, `summary`, skeleton PNG, overlay PNG                                                                                                                                                                                                                                                                               |
| `POST /pose/render`                                  | Skeleton image from pose JSON                    | `pose`, `width`, `height`, `background_b64` → PNG                                                                                                                                                                                                                                                                                             |
| `POST /identity/analyze`                             | Mode B identity                                  | `image_b64`, `select` → face PNG, figure PNG, people, warnings                                                                                                                                                                                                                                                                                |
| `POST /refine`                                       | Face/hand restoration (visible parts only)       | `image_b64`, `identity_b64`, `regions`, `style`, `seed`, `verify` (default true), `regions_hint` (3D scene: `pose`, `visibility`) → PNG, overlay, refined `regions`, `skipped` (with reasons), `meta.verify`                                                                                                                                                                                   |
| `POST /inpaint`                                      | Area edit (§3.7)                                 | `image_b64`, `mask_b64` (white = change), `instruction`, `identity_b64`, `method` (`edit`\|`inpaint`), `seed` → PNG, overlay PNG, meta (box, work size, timings) |
| `POST /matte`                                        | Background removal                               | `image_b64`, `method` (`birefnet`\|`qwen`), `resolution`, `decontaminate` → RGBA PNG, alpha stats                                                                                                                                                                                                                                             |
| `GET /body/model?gender=` · `GET /body/meta?gender=` | SMPL-X body assets (static, no GPU)              | `neutral` / `male` / `female` → skinned glTF · joint and shape JSON. 404 until the assets are built                                                                                                                                                                                                                                           |
| `POST /llm/chat`                                     | Local LLM                                        | `messages` (text / `image_b64` parts), `max_new_tokens`, `temperature`, `thinking` → `text`, `reasoning`, `usage`, timings                                                                                                                                                                                                                    |
| `POST /admin/unload`                                 | Free one model or all                            | `name` (optional)                                                                                                                                                                                                                                                                                                                             |

Errors: **413** job too large even in `no_kv_cache` (body includes `max_ref_resolution`), **507** out
of GPU memory / insufficient RAM, **422** bad input, **500** other failures (logged in `logs/api.log`).

## 7.3 ModelManager

- One GPU job at a time; other requests queue.
- Each model declares `resident_gb`, `load_peak_gb`, `ram_gb`, `ram_load_peak_gb`, and dependencies (`requires`, e.g. both Qwen engines need the text encoder).
- Before a load it evicts least-recently-used models until **VRAM ≤ 14.5 GB budget** and **≥ 3 GB system RAM stays available**; otherwise it refuses (507). On an unexpected OOM during load it evicts everything not needed and retries once.
- Big jobs (generate, refine) run **exclusive**: models they don't need are unloaded first.
- Unloading releases PyTorch's pinned host cache (`torch._C._host_emptyCache()`), without which RAM was never returned.

## 7.4 VRAM policy for generation

The service estimates three peaks (encode / denoise / decode) from output size and reference sizes,
with coefficients fitted from measured runs (estimates within ~0.05 GB):

- References resized to `ref_resolution`² (default 768).
- The reference **KV cache is freed after the last denoising step**, and the **ControlNet is released before decode**, so decode stays at ~11 GB.
- Mode choice: `standard` (KV cache on) if it fits, else `no_kv_cache`, else **refuse with 413** and the largest `ref_resolution` that would fit. One automatic retry in `no_kv_cache` on OOM. ControlNet jobs always use `no_kv_cache`.

## 7.5 ControlNet adapter

The Fun ControlNet-Union (VideoX-Fun format) is attached to the diffusers transformer with hooks:
block 0's pre-hook runs the 16 control blocks on block 0's exact inputs, with control features only
on the **target image tokens** (text and reference tokens get zeros — this is what makes control work
together with identity references). Even blocks add the summed control output. Several control images
(skeleton + depth) each get their own pass; outputs are summed with per-control strength and an
optional step window (`end`).

---

## 7.6 Two workstations (`vf/client.py`, `config.API_HOSTS`, `config.HOST_AVOID`)

- **Hosts:** `vf-ws` (Ubuntu, <vf-ws-ip>) and `vf-ws2` (Windows 11 + WSL2 Ubuntu 26.04, <vf-ws2-ip>). Same git
  commit, same package versions (`uv pip freeze` identical), same model revisions (file sizes checked).
  The list comes from `VF_API_URLS="label=url,…"` (set in vf-web's unit on vf-ws); `VF_API_URL` alone means one
  host; with neither, the console uses a GPU service on the same machine (`http://127.0.0.1:8000`). The services
  bind to `VF_HOST` (default `127.0.0.1`), set in each `vf-api` unit to the machine's Tailscale address. No address is
  in the code (since 2026-12-04, for the public repository).
- **Choice per step:** every UI action / CLI command runs in `client.session()`, which picks the reachable host
  with the least work (this process's steps there + its `busy` flag + `queue_depth`; ties go to `vf-ws`) and keeps
  the whole step there, so its models stay loaded. An unreachable host is asked again after 30 s.
- **Heavy calls avoid vf-ws2:** Windows keeps part of that card's VRAM, so jobs that need nearly all 16 GB spill
  into system RAM and run 3–4× slower (measured 2026-12-02: ControlNet generate 140–167 s vs 45 s, refine 144 s vs
  93 s; a plain generate is equal, 16 s warm). `HOST_AVOID = {"vf-ws2": ("control", "refine")}`: a ControlNet
  generate, a masked-generation area edit or a refine from a step on vf-ws2 is sent to vf-ws (queuing there).
- **Logs:** a step's `service.host` lists every host it used, e.g. `vf-ws2+vf-ws`. The UI header shows both hosts.
- **vf-ws2 settings** (in its `vf-api.service`): `VF_RAM_FLOOR_GB=1.5`; `VF_TE_PIN=0` (WSL refuses to pin more than
  ~14 GB, so the text encoder is pinned layer by layer while copied: same output); `PYTORCH_CUDA_ALLOC_CONF=
  garbage_collection_threshold:0.8` (expandable segments fail under WSL: "Failed to create GPU mapping", then an
  allocator assert). Windows `.wslconfig`: `memory=29GB`, `swap=8GB`, `vmIdleTimeout=-1`.
- **vf-ws2 only runs while WSL runs:** after a Windows reboot, open Ubuntu once (linger is on, so the service then
  starts by itself). Until then the Mac uses vf-ws alone.
