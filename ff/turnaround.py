"""Turnaround views of the identity (docs §3.1): the character standing still, seen from the front, left,
back and right.

Each view is one Qwen-Image generation: the identity image as reference + a standing skeleton seen from that side
(ControlNet). Findings (§11.9):
  * Profiles: the model draws a side view facing image-right whatever the skeleton's nose says, and wording ("faces
    the left edge of the image") changes nothing. So both profiles are generated facing right: the right view
    directly, the left view from the MIRRORED identity image, then mirrored back. That is exact, not a cheat: the
    mirrored person's right side is the real person's left side, and asymmetric details (hair parting, logos,
    a bag on one shoulder) end up on the correct side after the second flip.
  * The facing direction is checked on DWPose (nose vs ears, toes vs heels); a profile facing the wrong way is
    generated again with another seed.
  * Without the skeleton (an edit of the identity image "seen from behind") the outfit drifted (a hoodie became a
    yellow coat in the back view).
"""
from __future__ import annotations

import io
import math

from PIL import Image, ImageOps

from . import client, config

VIEWS = ("front", "left", "back", "right")
STAND = "standing still and upright, arms relaxed at the sides, feet slightly apart"
VIEW_TEXT = {
    "front": "front view, facing the camera",
    "side": "side view, full profile: the person is turned 90 degrees and faces the right edge of the image; we see "
            "the right side of the body",
    "back": "back view, seen from directly behind: the back of the head, the back of the body and the back of the "
            "outfit; the face is not visible",
}
PROMPT = ("the person in the reference image, {desc}, {stand}, {view}, full body in frame, plain light-grey studio "
          "background, {style}")
DEFAULT_STYLE = "photorealistic studio photo"

# ---- standing skeleton seen from 4 sides --------------------------------------------------------------------------
# A canonical 3D figure (m, y up, facing +z = the camera; image x right = +x, so the person's right side is at -x),
# turned around the vertical axis and projected. DWPose layout: 18 body points + 6 foot points.
_J = {
    "nose": (0, 1.60, 0.10), "neck": (0, 1.45, 0),
    "rsh": (-0.19, 1.42, 0), "rel": (-0.23, 1.13, -0.01), "rwr": (-0.25, 0.86, 0.02),
    "lsh": (0.19, 1.42, 0), "lel": (0.23, 1.13, -0.01), "lwr": (0.25, 0.86, 0.02),
    "rhip": (-0.10, 0.93, 0), "rkn": (-0.10, 0.50, 0.01), "rank": (-0.10, 0.08, -0.01),
    "lhip": (0.10, 0.93, 0), "lkn": (0.10, 0.50, 0.01), "lank": (0.10, 0.08, -0.01),
    "reye": (-0.035, 1.645, 0.085), "leye": (0.035, 1.645, 0.085), "rear": (-0.075, 1.62, 0.0),
    "lear": (0.075, 1.62, 0.0),
}
_BODY = ["nose", "neck", "rsh", "rel", "rwr", "lsh", "lel", "lwr", "rhip", "rkn", "rank", "lhip", "lkn", "lank",
         "reye", "leye", "rear", "lear"]
_FEET = [(0.09, 0.02, 0.16), (0.14, 0.02, 0.13), (0.10, 0.02, -0.05),     # left big toe, small toe, heel
         (-0.09, 0.02, 0.16), (-0.14, 0.02, 0.13), (-0.10, 0.02, -0.05)]   # right
_YAW = {"front": 0, "left": -90, "back": 180, "right": 90}   # "right": faces image-right, the right side is seen


def skeleton(view: str, width: int, height: int) -> dict:
    """DWPose JSON of the standing figure seen from `view` (front / left / back / right)."""
    t = math.radians(_YAW[view])
    rot = lambda p: (p[0] * math.cos(t) + p[2] * math.sin(t), p[1], -p[0] * math.sin(t) + p[2] * math.cos(t))
    top, bottom = 0.07, 0.95                 # head top and soles, as fractions of the frame height
    s = (bottom - top) * height / 1.78       # px per m
    body = []
    for name in _BODY:
        x, y, z = rot(_J[name])
        c = 1.0
        if name in ("nose", "reye", "leye"):
            c = 1.0 if z > 0.03 else 0.0     # the face is hidden from behind and half hidden in profile
        if name in ("rear", "lear"):
            c = 1.0 if z > -0.04 else 0.0
        body.append([round((width / 2 + x * s) / width, 5), round((bottom * height - y * s) / height, 5), c])
    feet = []
    for p in _FEET:
        x, y, _ = rot(p)
        feet.append([round((width / 2 + x * s) / width, 5), round((bottom * height - y * s) / height, 5), 1.0])
    zeros = lambda n: [[0, 0, 0] for _ in range(n)]
    return {"width": width, "height": height,
            "people": [{"body": body, "feet": feet, "face": zeros(68), "left_hand": zeros(21), "right_hand": zeros(21),
                        "score": 1.0, "box": [0.3, 0.05, 0.7, 0.96]}]}


def facing(pose: dict) -> str | None:
    """Which way the person in a side view faces in the image: "left", "right" or None (unclear / front / back).
    Votes: nose vs ears, big toe vs heel on each foot."""
    people = pose.get("people") or []
    if not people:
        return None
    b, f = people[0]["body"], people[0].get("feet") or []
    ok = lambda k: k is not None and k[2] >= 0.3
    votes = []
    ears = [b[i] for i in (16, 17) if ok(b[i])]
    if ok(b[0]) and ears:
        votes.append(b[0][0] - sum(k[0] for k in ears) / len(ears))
    for toe, heel in ((0, 2), (3, 5)):
        if len(f) > heel and ok(f[toe]) and ok(f[heel]):
            votes.append(f[toe][0] - f[heel][0])
    s = sum(1 if v > 0 else -1 for v in votes if abs(v) > 0.003)
    return "right" if s > 0 else "left" if s < 0 else None


def _mirror(png: bytes) -> bytes:
    buf = io.BytesIO()
    ImageOps.mirror(Image.open(io.BytesIO(png)).convert("RGB")).save(buf, "PNG")
    return buf.getvalue()


_skeleton_cache: dict = {}


def _control(kind: str, w: int, h: int) -> bytes:
    key = (kind, w, h)
    if key not in _skeleton_cache:
        _skeleton_cache[key] = client.pose_render(skeleton("right" if kind == "side" else kind, w, h), w, h)
    return _skeleton_cache[key]


def _style(style: str | None) -> str:
    """The identity's style for the view prompt (an anime identity got photoreal views before); the rules plan's
    placeholder style means nothing to the image model."""
    s = (style or "").strip().rstrip(".")
    return s if s and s.lower() != "as described in the request" else DEFAULT_STYLE


def generate_views(identity: bytes, description: str | None, seed: int, views=VIEWS, model: str | None = None,
                   style: str | None = None, prompt: str | None = None) -> dict:
    """{view: {"png", "seed", "tries", "facing", "gpu_seconds", "meta"}}; a view that failed has "error" instead.
    `prompt`: a complete prompt to use instead of PROMPT (the identity's JSON character sheet for the front image)."""
    w, h = config.IDENTITY_SIZE
    desc = (description or "").strip().rstrip(".")
    out = {}
    for i, view in enumerate(views):
        kind = "side" if view in ("left", "right") else view
        ref = _mirror(identity) if view == "left" else identity
        text = prompt or PROMPT.format(desc=desc or "the same person", stand=STAND, view=VIEW_TEXT[kind],
                                       style=_style(style))
        tries, gpu, faced, png, meta = 0, 0.0, None, None, {}
        try:
            for k in range(1 + (config.IDENTITY_VIEW_RETRIES if kind == "side" else 0)):
                s = (seed + 101 * i + 7919 * k) % (2 ** 31)
                params = dict(model=model or config.DRAFT_MODEL, prompt=text, references=[ref], control_image=_control(kind, w, h),
                              control_scale=1.0, width=w, height=h, seed=s, ref_resolution=config.REF_RESOLUTION)
                try:
                    png, meta = client.generate(**params)
                except client.ServiceError as e:
                    fit = e.detail.get("max_ref_resolution") if isinstance(e.detail, dict) else None
                    if e.status != 413 or not fit:
                        raise
                    params["ref_resolution"] = fit
                    png, meta = client.generate(**params)
                tries, gpu = tries + 1, gpu + meta.get("gpu_seconds", 0)
                if kind != "side":
                    break
                faced = facing(client.pose_extract(png)["pose"])
                if faced == "right":
                    break
        except client.ServiceError as e:
            out[view] = {"error": str(e), "tries": tries, "gpu_seconds": gpu}
            continue
        if view == "left":   # generated from the mirrored identity, facing right: flip back
            png = _mirror(png)
            faced = {"right": "left", "left": "right"}.get(faced, faced)
        want = {"left": "left", "right": "right"}.get(view)
        out[view] = {"png": png, "seed": s, "tries": tries, "gpu_seconds": round(gpu, 1), "meta": meta,
                     "facing": faced, "facing_ok": (faced == want) if want else None}
    return out


def sheet(images: list[bytes], gap: int = 16, background=(236, 236, 236)) -> bytes:
    """One image with the views side by side (front, left, back, right), each at its own resolution, scaled to the
    tallest height."""
    ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
    h = max(im.height for im in ims)
    ims = [im if im.height == h else im.resize((round(im.width * h / im.height), h), Image.LANCZOS) for im in ims]
    out = Image.new("RGB", (sum(im.width for im in ims) + gap * (len(ims) + 1), h + 2 * gap), background)
    x = gap
    for im in ims:
        out.paste(im, (x, gap))
        x += im.width + gap
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()
