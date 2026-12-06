# Figure Factory

<p align="center">
  <img src="./assets/logo.png" width="50%" title="Figure Factory"/>
</p>

**A light-weight agentic system that consistently generates human figures in instructed poses.**
It targets a 16 GB VRAM system: if you own a GPU that has only 16 GB, that's enough.

You describe a character and a pose. A local agent turns that into prompts; image models create the character, put
it into the pose, fix faces and hands, and cut it out. A person reviews every step in a web console (accept,
adjust in plain words, redo, edit an area, go back), so the same character stays consistent across many poses.
Everything runs on your own hardware: no cloud APIs.

## Workflow Overview

### [STEP 1] IDENTITY

Generate a character from a text prompt or a reference photo, as a standard front image plus left / back /
right turnaround views. Saved to a library and reused in later images.

<p align="center">
  <img src="./assets/01.png" width="20%" title="step 1"/>
  <img src="./assets/02.png" width="20%" title="step 1"/>
  <img src="./assets/03.png" width="20%" title="step 1"/>
  </br>
  You can generate a figure, then adjust certain features on your will.
</p>

<p align="center">
  <img src="./assets/04.png" width="60%" title="step 1"/>
  </br>
  Once you're good with front-facing profile, generate remaining 3 profiles to complete the IDENTITY step.
</p>

### [STEP 2] POSE

Generate a skeleton from a photo, from text, or from a posable 3D body (SMPL-X) with a camera, edited in the
browser by mouse or touch.

<p align="center">
  <img src="./assets/05.png" width="25%" title="step 2" />
</p>

### [STEP 3] GENERATE

Regenerate the saved character in the saved pose (ControlNet, or FLUX.2 klein with a pose LoRA), with the view
and pose also described in words so unusual poses and back views come out right. Estimate a pose-match score from DWPose. Sometimes, the generated image won't match the pose at all.

<p align="center">
  <img src="./assets/06.png" width="25%" title="step 3" />
</p>

### [STEP 4] REFINE

Detect the face and hands of the figure and correct what is not represented properly. This is because image models often struggle with hands.

<p align="center">
  <img src="./assets/07.png" width="25%" title="step 4" />
</p>

### [STEP 5] MATTE

Finally, remove the background and get the cropped-out PNG file of your figure. Enjoy!

<p align="center">
  <img src="./assets/08.png" width="25%" title="step 5" />
</p>

## It Also Supports...

- **Area edits:** paint a region and say what it should become; only that region changes.
- **Agent:** a local vision-language model (Qwen3.5-9B) writes the prompts, revises them from feedback, describes
  poses and checks renders. Every decision and image is logged; nothing is overwritten.
- **Model choice:** every generation can run on Qwen-Image-2.1 Turbo, Qwen-Image-2.1 (40 steps) or FLUX.2 klein 9B,
  per request or per attempt, to compare results side by side.
- **Playground:** free generation with any model, prompt and images, outside the reviewed pipeline.
- **Works on a phone:** the console adapts to small screens (list / request views, touch posing, pinch-zoom editing).

## How it fits in 16 GB

The models used at once would not fit naively. A model manager loads and evicts them per job against a VRAM budget
(14.5 GB of a 16 GB card) and a system-RAM floor, and refuses a job instead of risking an out-of-memory crash:

- image transformers in FP8 (torchao), the 17.5 GB text encoder kept in CPU RAM and streamed to the GPU layer by layer;
- the ControlNet loaded block by block and released before decoding; the VAE decoded in tiles;
- a fitted VRAM estimator picks a memory mode per job, or asks the caller to use smaller reference images;
- the agent LLM (FP8) and the image models take turns on the GPU.

Details, measurements and the experiments behind each choice are in [docs/](docs/README.md).

## Architecture

```mermaid
flowchart LR
  B["Browser / phone<br/>review console UI"] -->|HTTP| C["Console + orchestrator<br/>ff/ (FastAPI)<br/>workspace/ · playground/"]
  C -->|REST, base64 images| G1["GPU service<br/>services/ (FastAPI)<br/>model manager"]
  C -.->|any number of hosts| G2["more GPU services<br/>(one per 16 GB GPU)"]
  G1 --- M["Qwen-Image-2.1 · ControlNet-Union · FLUX.2 klein<br/>DWPose · BiRefNet · Qwen3.5-9B"]
```

- **GPU service** (`services/`, `common/`): stateless FastAPI app that runs the models (`/generate`, `/refine`,
  `/inpaint`, `/matte`, `/pose/extract`, `/llm/chat`, `/identity/analyze`, …). Run as many as you have GPUs.
- **Console** (`ff/`): the orchestrator (steps, review state machine, agent prompts), the web console and a CLI. It
  owns all data (`workspace/`) and picks the least busy GPU service for each step. The Python package is `ff`.

## Requirements

|        | GPU service                                                                  | Console                  |
| ------ | ---------------------------------------------------------------------------- | ------------------------ |
| OS     | Linux (tested on Ubuntu 24.04; WSL2 works)                                   | anything with Python     |
| GPU    | NVIDIA, **16 GB VRAM**; Ada or Blackwell for FP8 (tested: RTX 5060 Ti 16 GB) | none                     |
| Driver | CUDA 13 capable                                                              | —                        |
| RAM    | ~30 GB system RAM                                                            | small                    |
| Disk   | ~110 GB for the model weights                                                | small (plus your images) |
| Python | 3.12                                                                         | 3.12+                    |

Both can run on the same machine.

## How to run

### 1. Clone

```bash
git clone https://github.com/<you>/figure_factory.git ~/figure_factory
cd ~/figure_factory
```

**Choose a layout.** The console and the GPU service talk only over HTTP, so they can share one machine or run on
different ones. `tools/setup.sh` sets up one role per machine: it creates `.venv` with only that role's packages,
writes that role's settings to `~/.config/figure_factory.env`, installs only that role's systemd unit, and (for a
console) checks that the GPU services answer. It never downloads model weights or runs `sudo`.

| Layout                     | On each machine                                                                                                                                                                 |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| One machine                | `tools/setup.sh --role all`                                                                                                                                                     |
| Console and GPU apart      | GPU box: `tools/setup.sh --role gpu --listen <its LAN/VPN IP> --token new` (prints a token)<br>console: `tools/setup.sh --role console --gpu ws1=http://<GPU IP>:8000 --token <token>` |
| One console, several GPUs  | each GPU box: `--role gpu --listen <its IP> --token <same token>`<br>console: `--role console --gpu ws1=http://…:8000,ws2=http://…:8000 --token <token>`                         |

The console needs no GPU and runs on any OS with Python 3.12+ (without systemd, the script prints the start command).
`--token` sets `FF_API_TOKEN` on both sides: the GPU service then refuses calls without it. Use it whenever the
service listens on a network address. Options: `tools/setup.sh --help`. The steps below are the same thing by hand.

### 2. GPU service

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

Download the weights (~110 GB) into `models/`:

```bash
.venv/bin/hf auth login     # needed for FLUX.2 klein: accept its terms on Hugging Face first
./download_models.sh        # resumable; skips files already there
```

Optional, for the 3D posing tools: register at [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de), download
SMPL-X (v1.x) and copy `SMPLX_NEUTRAL.npz`, `SMPLX_MALE.npz` and `SMPLX_FEMALE.npz` to `models/smplx/`, then:

```bash
.venv/bin/python -I tools/build_smplx_assets.py
```

Start it:

```bash
.venv/bin/python -m services.api                       # listens on 127.0.0.1:8000
FF_HOST=0.0.0.0 .venv/bin/python -m services.api       # reachable from other machines: set FF_API_TOKEN too
                                                       # (here and on the console), and prefer a private
                                                       # network or a VPN such as Tailscale
curl http://127.0.0.1:8000/health
```

### 3. Console

On the same machine the GPU service's `.venv` already has everything the console needs. On another machine:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Start it and open the printed address:

```bash
.venv/bin/python -m ff.web                                              # GPU service on this machine
FF_API_URLS="gpu=http://10.0.0.2:8000" .venv/bin/python -m ff.web --host 0.0.0.0   # GPU service elsewhere
```

Then: **New request → Identity** (describe a character), review it, then **Pose** and **Generate**. The library
keeps accepted identities, poses and images. On a phone, use "Add to Home Screen" to open it like an app.

The same requests can be driven from the terminal: `.venv/bin/python -m ff --help` (`new`, `session`, `accept`,
`adjust "…"`, `redo`, `undo`, `status`, `list`, `assets`, `health`).

### 4. Run as services (optional)

```bash
mkdir -p ~/.config/systemd/user
cp deploy/ff-api.service deploy/ff-web.service ~/.config/systemd/user/
cp deploy/figure_factory.env.example ~/.config/figure_factory.env      # edit addresses here
systemctl --user daemon-reload && systemctl --user enable --now ff-api ff-web
sudo loginctl enable-linger $USER     # keep them running without a login session, and start them at boot
```

Without `enable-linger`, user services stop when you log out, and any step that is running is cut off (the console
then offers **Recover** on that request).

### More GPUs: any number of GPU services

Run the GPU service on as many machines (or GPUs) as you have and list them all for the console:

```bash
FF_API_URLS="ws1=http://10.0.0.2:8000,ws2=http://10.0.0.3:8000,ws3=http://10.0.0.4:8000"
```

Each step goes to the least busy service. The services don't need identical setups: a call that needs FLUX.2 goes
only to services that have it downloaded, and a weaker machine can set `FF_AVOID=control,refine` so those heavy jobs
go elsewhere when another service is free. Details: [docs §7.6](docs/07-gpu-service.md).

## Configuration

| Variable                     | Used by        | Default                 | Meaning                                                                                  |
| ---------------------------- | -------------- | ----------------------- | ---------------------------------------------------------------------------------------- |
| `FF_HOST`, `FF_PORT`         | GPU service    | `127.0.0.1`, `8000`     | listen address                                                                           |
| `FF_VRAM_BUDGET_GB`          | GPU service    | `14.5`                  | VRAM the model manager plans against                                                     |
| `FF_RAM_FLOOR_GB`            | GPU service    | `3.0`                   | system RAM that must stay free after any model load                                      |
| `FF_TE_PIN`                  | GPU service    | `1`                     | `0` on WSL (it caps pinned memory): pin the text encoder layer by layer                  |
| `FF_AVOID`                   | GPU service    | —                       | call kinds this host should get only when no other is free: `control`, `refine`, `flux2` |
| `FF_API_TOKEN`               | both           | —                       | shared secret: a GPU service with it refuses calls without it (except `/health`); consoles send it to every service |
| `FF_WEB_HOST`, `FF_WEB_PORT` | console        | `127.0.0.1`, `8765`     | listen address                                                                           |
| `FF_API_URLS`                | console        | —                       | GPU services, `label=url,label=url,…` (any number)                                       |
| `FF_HOST_AVOID`              | console        | —                       | the same as `FF_AVOID`, set from the console: `label=control+refine,…`                   |
| `FF_WORKERS`                 | console        | 2 × hosts (≥ 4)         | actions the console runs at once                                                         |
| `FF_API_URL`                 | console, tools | `http://127.0.0.1:8000` | a single GPU service                                                                     |
| `FF_WORKSPACE`               | console        | `./workspace`           | requests and the library (use another folder for tests)                                  |
| `FF_PLAYGROUND`              | console        | `./playground`          | playground runs                                                                          |

## Project structure

```
ff/                 console: orchestrator (steps.py, orchestrator.py), agent prompts (agent.py), REST client,
                    playground, CLI; ff/web/ the FastAPI console and its static UI (no build step; three.js vendored)
services/           GPU service: api.py and stages/ (generate, controlnet, flux2, pose, refine, inpaint, matte, llm, …)
common/             GPU service: configuration and the VRAM/RAM-aware model manager
tools/              SMPL-X asset builder, smoke tests, probes, deploy script
deploy/             systemd user units and an environment file template
download_models.sh  model weights
docs/               the full system documentation and design record, one file per section
```

## Models and licenses

The code is MIT-licensed ([LICENSE](LICENSE)). The model weights are **not** part of this repository and keep their
own licenses, several of them non-commercial:

| Model                                           | Use                             | License                                 |
| ----------------------------------------------- | ------------------------------- | --------------------------------------- |
| Qwen-Image-2.1 / -Turbo, Fun ControlNet-Union   | generation, edits, pose control | Qwen Research (non-commercial)          |
| FLUX.2 klein 9B (optional)                      | generation, edits               | FLUX Non-Commercial (gated)             |
| RefControl pose LoRA for FLUX.2 klein           | pose from a skeleton            | Apache-2.0                              |
| Qwen3.5-9B                                      | agent (vision-language)         | Apache-2.0                              |
| DWPose                                          | whole-body keypoints            | Apache-2.0                              |
| BiRefNet HR matting                             | background removal              | MIT                                     |
| SMPL-X (optional, not downloaded by the script) | 3D body for posing              | research license, registration required |

So the system as configured is for personal and research use.

## Documentation

[docs/](docs/README.md) covers every step, the review rules, the log format, the GPU service API, the
VRAM policy, performance numbers and the experiments behind the design (pose control, 3D-scene strategies, area
edits, other image models). It was written while the system was built.
