"""Detail refinement of small regions (face, hands), ADetailer-style.

Regions come from DWPose's face/hand keypoints (ONNX), not from YOLO .pt detectors (pickles).
Each region is cropped with margin, upscaled to 1024², restored by Qwen-Image-2.1 as an edit (the
identity image is passed as a second reference for faces), scaled back and blended in with a
feathered elliptical mask.
"""
from __future__ import annotations

import logging

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from services.stages.pose import KP_THRESHOLD

log = logging.getLogger("vf.refine")

PROMPTS = {
    "face": ("Restore image 1, a close-up of a face: render the eyes, eyebrows, nose, mouth and skin with clean, "
             "natural detail. Keep the identity, expression, head angle, gaze, hair, lighting, colours and framing "
             "exactly the same{style}.{idref}"),
    "hand": ("Restore image 1, a close-up of a hand: correct the anatomy to a natural hand with five fingers and "
             "proper joints. Keep the hand's position, gesture, size, skin tone, lighting, sleeves and framing "
             "exactly the same{style}."),
}
EXPAND = {"face": 1.9, "hand": 2.4}
MIN_SIDE = {"face": 48, "hand": 40}  # skip regions too small to be meaningful


def _box(points: list, w: int, h: int):
    pts = [(p[0] * w, p[1] * h) for p in points if p[2] >= KP_THRESHOLD]
    if len(pts) < 4:
        return None
    xs, ys = zip(*pts)
    return min(xs), min(ys), max(xs), max(ys)


def regions(pose: dict, kinds: list[str]) -> list[dict]:
    w, h = pose["width"], pose["height"]
    out = []
    if not pose["people"]:
        return out
    p = pose["people"][0]
    cand = []
    if "face" in kinds:
        cand.append(("face", p["face"]))
    if "hands" in kinds:
        cand += [("hand", p["left_hand"]), ("hand", p["right_hand"])]
    for kind, pts in cand:
        b = _box(pts, w, h)
        if b is None:
            continue
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        side = max(b[2] - b[0], b[3] - b[1], MIN_SIDE[kind]) * EXPAND[kind]
        side = min(side, w, h)
        x0 = int(round(min(max(cx - side / 2, 0), w - side)))
        y0 = int(round(min(max(cy - side / 2, 0), h - side)))
        out.append({"kind": kind, "box": [x0, y0, x0 + int(side), y0 + int(side)], "source_px": int(side)})
    return out


def _match_colors(patch: Image.Image, ref: Image.Image) -> Image.Image:
    """Per-channel mean/std transfer from the original crop: the edit model tends to shift the background
    brightness, which shows up as light circles around pasted regions."""
    p = np.asarray(patch, np.float32)
    r = np.asarray(ref, np.float32)
    out = (p - p.mean((0, 1))) / (p.std((0, 1)) + 1e-6) * r.std((0, 1)) + r.mean((0, 1))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _feather_mask(size: int) -> Image.Image:
    m = Image.new("L", (size, size), 0)
    inset = int(size * 0.12)
    ImageDraw.Draw(m).ellipse([inset, inset, size - inset, size - inset], fill=255)
    return m.filter(ImageFilter.GaussianBlur(size * 0.07))


def refine(engine, dw, img: Image.Image, *, kinds: list[str], identity: Image.Image | None, style: str,
           seed: int) -> tuple[Image.Image, Image.Image, list[dict]]:
    """Returns (refined image, review overlay with region boxes, per-region info)."""
    base = img.convert("RGB")
    pose = dw.extract(base, max_people=1)
    regs = regions(pose, kinds)
    out = base.copy()
    style_txt = f", in the same {style} style" if style else ""
    for r in regs:
        x0, y0, x1, y1 = r["box"]
        crop = base.crop((x0, y0, x1, y1)).resize((1024, 1024), Image.LANCZOS)
        refs = [crop]
        idref = ""
        if r["kind"] == "face" and identity is not None:
            refs.append(identity.convert("RGB"))
            idref = " The face must match the person in image 2."
        prompt = PROMPTS[r["kind"]].format(style=style_txt, idref=idref)
        fixed, meta = engine.generate(prompt=prompt, negative_prompt=None, references=refs, width=1024, height=1024,
                                      steps=None, seed=seed, true_cfg_scale=1.0, rgba=False, ref_resolution=768)
        side = x1 - x0
        patch = _match_colors(fixed.convert("RGB").resize((side, side), Image.LANCZOS),
                              base.crop((x0, y0, x1, y1)))
        out.paste(patch, (x0, y0), _feather_mask(side))
        r.update(gpu_seconds=meta.get("gpu_seconds"), vram_mode=meta.get("vram_mode"))
    overlay = out.copy()
    d = ImageDraw.Draw(overlay)
    for r in regs:
        d.rectangle(r["box"], outline=(255, 64, 64) if r["kind"] == "face" else (64, 160, 255),
                    width=max(2, out.width // 300))
    return out, overlay, regs
