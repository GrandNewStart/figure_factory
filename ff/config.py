"""Console / orchestrator configuration (figure_factory). Override with environment variables where noted."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("FF_WORKSPACE", REPO / "workspace"))
REQUESTS = WORKSPACE / "requests"   # one folder per request; identities/ and poses/ sit next to it

# GPU service hosts (label -> URL). Each step runs on one of them (ff/client.py `session`): the one with the fewest
# jobs; they hold the same services and models. FF_API_URLS="label=url,label=url" (e.g.
# "ff-ws=http://10.0.0.2:8000,ff-ws2=http://10.0.0.3:8000"); FF_API_URL alone = one host; default: this machine.
API_URL = os.environ.get("FF_API_URL", "http://127.0.0.1:8000")
API_HOSTS = dict(x.strip().split("=", 1) for x in os.environ["FF_API_URLS"].split(",") if x.strip()) \
    if os.environ.get("FF_API_URLS") else {"local": API_URL}
# Shared secret sent to every GPU service (Authorization: Bearer); needed when a service sets FF_API_TOKEN.
API_TOKEN = os.environ.get("FF_API_TOKEN", "").strip() or None
# Any number of GPU services can be listed. Each call goes to the step's host unless that host can't or shouldn't
# take it (ff/client.py `_base_for`): a host without FLUX.2 installed never gets a FLUX.2 call (from its /health
# "models"), and a host that declares FF_AVOID (e.g. control,refine on a GPU that loses VRAM to Windows + WSL: such
# jobs ran 3-4x slower there, 2026-12-02) gets those calls only when no other host is reachable.
# FF_HOST_AVOID adds avoid lists from the console side, for services too old to report one:
# "label=control+refine,label2=flux2".
HOST_AVOID = {k.strip(): tuple(x for x in v.split("+") if x) for k, v in
              (e.split("=", 1) for e in os.environ.get("FF_HOST_AVOID", "").split(",") if "=" in e)}
API_TIMEOUT_S = 900
LLM_TIMEOUT_S = 300           # LLM replies take < 2 min; a lost reply is retried once (ff.client.llm_chat)

# Steps of the old all-in-one requests (before 2026-12-01). Only a fallback for an old request whose summary has no
# "pipeline": every request stores its own step list.
PIPELINE = ["identity", "pose", "generate", "refine", "matte"]   # their "plan" step was removed (2026-12-06)


# Request categories (owner requirement 2026-12-01; docs §3.0): every request is ONE reviewed step. Sources come
# from the libraries (identities/, poses/, images/) or the user's disk and are recorded as system-accepted logs.
CATEGORIES = {"identity": "identity", "pose": "scene", "generate": "generate", "refine": "refine", "matte": "matte"}
# An identity request reviews its turnaround one image at a time (owner request 2026-12-01): first the character
# (its front), then each further view only after the one before was accepted, so a wrong character costs one image.
IDENTITY_VIEW_STEPS = ["view_left", "view_back", "view_right"]


def category_pipeline(category: str) -> list[str]:
    return [CATEGORIES[category]] + (IDENTITY_VIEW_STEPS if category == "identity" else [])


# Turnaround views of the older pipeline: its identity step also shows the character standing still from the front,
# left, back and right (4 extra generations, ~40 s each). Identity requests use IDENTITY_VIEW_STEPS instead. A profile that faces the wrong way is generated again up to RETRIES times.
IDENTITY_VIEWS = True
IDENTITY_VIEW_RETRIES = 2

# Generation defaults used by the steps (the reviewer can change them through "adjust").
IDENTITY_SIZE = (896, 1152)   # portrait, full body
GENERATE_SIZE = (896, 1152)
DRAFT_MODEL = "turbo"         # fast attempts during review
# Image models the reviewer can choose for every generation: the default for a new request, and per attempt on each
# generating step's card and in the area editor (owner requests 2026-12-02 / 2026-12-03; comparison in §11.10).
GENERATE_MODELS = {
    "turbo": "Qwen-Image-2.1 Turbo (default, fast)",
    "base": "Qwen-Image-2.1 base, 40 steps (about 4x slower)",
    "flux2": "FLUX.2 klein 9B (experimental; pose LoRA when a skeleton is used)",
}
REF_RESOLUTION = 768
POSE_SIZE = (896, 1152)       # generated pose sources (portrait, full body)
SCENE_SIZE = (896, 1152)      # 3D scene shot (portrait); generate follows its aspect ratio
# The scene step's maps are rendered by the review UI's browser page (body3d.js), which polls for render jobs.
SCENE_CLAIM_TIMEOUT_S = 90    # no open review page picked the job up -> fail with a hint (hidden tabs poll ~1/min)
SCENE_RENDER_TIMEOUT_S = 120
# Exact skeleton from the 3D scene, hands/face/feet included (strategy A: skeleton only, full strength).
CONTROL_SCALE_SCENE = 1.0
# When the vision LLM says a scene render misses the request, its complaint goes back to the LLM as a correction
# and the scene is rendered again, at most this many times (0 = off). Each round costs ~20-40 s (LLM + render).
SCENE_CHECK_ROUNDS = 2
# How generate puts the character onto a 3D scene (phase-4 comparison, docs §11.7):
#   "AN" (default) skeleton + the scene's normal map, soft (NORMAL_SCALE for the first NORMAL_END of the steps)
#   "A"  skeleton only (most freedom)
#   "B"  edit a grey version of the 3D render into the character, plus the skeleton (closest to the 3D body, but
#        Turbo often leaves grey mannequin parts or makes clothes skin-tight: a warning flags leftovers)
SCENE_STRATEGY = "AN"
SCENE_NORMAL_SCALE = 0.4
SCENE_NORMAL_END = 0.5
# Refine on 3D-scene requests uses the scene's face/hand visibility instead of the LLM check, but only when the
# generated image follows the scene: pose match (generate advisory) at least this much.
SCENE_REFINE_MIN_POSE = 0.85
# Area edits (inpainting) on the identity and generate steps: "edit" (crop, Qwen edit, paste) or "inpaint" (masked
# generation through the ControlNet's inpaint inputs). See docs §11.8.
INPAINT_METHOD = "edit"
SCENE_EDIT_REF_RESOLUTION = 640   # two references + control: 768 exceeds the 14.5 GB budget at 896x1152
CONTROL_SCALE = 1.0           # ControlNet strength for the accepted skeleton (0.7 looked the same in tests)
# Poses edited in the 3D editor. Body-only skeletons needed more strength (at 1.0: pose match 0.74-0.82
# and an extra leg; at 1.4: 0.98). Since hands/face/feet ride along (2026-11-29), 1.0 also matches
# (0.98-0.99 on 3 seeds); 1.4 stays as margin for sources whose hands weren't detected.
CONTROL_SCALE_EDITED = 1.4
# Depth map of the 3D editor's mannequin, sent as a second ControlNet pass next to the skeleton. OPT-IN
# (off by default in the editor). Tested 2026-11-29 on an arm reaching toward the camera, 2 seeds:
# sharp depth at 1.0 renders a wooden mannequin; at 0.5 no benefit and some clothing damage; applying it
# only in the first 25-40% of steps is worse (Turbo decides the layout early); blurred (24px) at
# 0.35-0.6 is harmless but showed no visible effect. When enabled, the harmless setting is used.
DEPTH_SCALE = 0.5
DEPTH_BLUR_PX = 24

# Agent: a local LLM on the workstation (Qwen3.5-9B via /llm/chat). Everything stays local.
# FF_AGENT=rules switches to the deterministic fallback (no LLM).
AGENT_DISABLED = os.environ.get("FF_AGENT", "").lower() in ("off", "0", "false", "rules")
AGENT_THINKING = os.environ.get("FF_AGENT_THINKING", "0").lower() in ("1", "true", "on")
AGENT_MAX_TOKENS = 6144
