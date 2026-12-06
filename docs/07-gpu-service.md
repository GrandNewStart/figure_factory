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
  download_models.sh · requirements.txt · deploy/ff-api.service
```

## 7.2 API reference

Base URL `http://<ff-ws-ip>:8000` (Tailscale address only; no authentication — the tailnet is the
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
| `POST /inpaint`                                      | Area edit (§3.6)                                 | `image_b64`, `mask_b64` (white = change), `instruction`, `identity_b64`, `method` (`edit`\|`inpaint`), `seed` → PNG, overlay PNG, meta (box, work size, timings) |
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

## 7.6 Any number of GPU services (`ff/client.py`, `config.API_HOSTS`)

Since 2026-12-05 the console works with any number of GPU services; nothing in the code names a machine.

- **The list:** `FF_API_URLS="label=url,label=url,…"` (as many as you like); `FF_API_URL` alone means one host;
  with neither, the console uses a GPU service on the same machine (`http://127.0.0.1:8000`). Each service binds to
  `FF_HOST` (default `127.0.0.1`). Services may differ in hardware and in the models they have installed.
- **Choice per step:** every UI action / CLI command runs in `client.session()`, which picks the reachable host with
  the least work (this console's steps there + its `busy` flag + `queue_depth`; ties go to the first listed) and
  keeps the whole step there, so its models stay loaded. Stale hosts are asked together (a dead one doesn't delay
  the choice); an unreachable host is asked again after 30 s.
- **Routing per call** (`_base_for`): a call stays on the step's host unless that host can't or shouldn't take it.
  - *Can't:* a FLUX.2 call goes only to hosts that have FLUX.2 installed (from the `models` list in `/health`, or
    `/models` for older services). If none has it, the step fails with "no reachable GPU service has FLUX.2 klein
    installed".
  - *Shouldn't:* a host lists call kinds it would rather not take in `FF_AVOID` (reported in `/health` as `avoid`):
    `control` (ControlNet generation, masked area regeneration), `refine`, `flux2`. Such a call moves to the least
    busy host that takes it without reservation, and stays when there is none (slower, but it runs).
    `FF_HOST_AVOID="label=control+refine,…"` adds the same from the console side, for services too old to report it.
- **Parallel work:** the console runs up to `FF_WORKERS` actions at once (default: twice the number of hosts, at
  least 4), so every GPU can be busy.
- **Status:** `/api/health` asks all hosts at once; the header shows one dot per host.
- **Logs:** a step's `service.host` lists every host it used, e.g. `ws2+ws1` when a call moved.
- **Deploying:** `tools/deploy_ws.sh` updates the GPU service on every machine in `FF_SERVICE_HOSTS`
  (`"sshalias=url …"`), and with `--restart-gpu` restarts each one that changed, only when it is idle.

**The author's setup** (two machines, `ff-ws` and `ff-ws2`, both RTX 5060 Ti 16 GB):
- `ff-ws2` is Windows 11 + WSL2. Windows keeps part of that card's VRAM, so jobs that need nearly all 16 GB spill
  into system RAM and run 3–4× slower (measured 2026-12-02: ControlNet generate 140–167 s vs 45 s, refine 144 s vs
  93 s; a plain generate is equal, 16 s warm). So it avoids `control` and `refine` (until its service code is
  updated, through `FF_HOST_AVOID` in ff-web's unit; afterwards through `FF_AVOID` in its own unit). FLUX.2 isn't
  installed there, which the console detects by itself.
- WSL settings (in its `ff-api.service`): `FF_RAM_FLOOR_GB=1.5`; `FF_TE_PIN=0` (WSL refuses to pin more than ~14 GB,
  so the text encoder is pinned layer by layer while copied: same output); `PYTORCH_CUDA_ALLOC_CONF=
  garbage_collection_threshold:0.8` (expandable segments fail under WSL: "Failed to create GPU mapping", then an
  allocator assert). Windows `.wslconfig`: `memory=29GB`, `swap=8GB`, `vmIdleTimeout=-1`.
- WSL only runs while it's open: after a Windows reboot, open Ubuntu once (linger is on, so the service then starts by
  itself). Until then the console uses `ff-ws` alone.

## 7.7 Access token (`FF_API_TOKEN`, optional)

A GPU service that listens on a network address can be used by anyone who reaches it. With `FF_API_TOKEN` set, it
refuses every call without `Authorization: Bearer <token>` (HTTP 401), except `/health`, which stays open for probes
and the deploy script. `/health` reports `auth: {required, ok}`, where `ok` says whether the caller's token fits (null when
none was sent). The console sends its own `FF_API_TOKEN` to every service. A health reply with `required` and not
`ok` makes that service unusable for routing, like an unreachable one, with the error "rejected the token". A service
without a token ignores the header, so mixed fleets work. `tools/setup.sh --token new` makes a token and prints it once;
pass it to the other machines with `--token VALUE`. Tested 2026-12-06 on a second service on a spare port: no or wrong
token gave 401, the right one 200, and routing skipped the service with the wrong token and used the other.
