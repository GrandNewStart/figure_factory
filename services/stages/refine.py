"""Detail refinement of small regions (face, hands), ADetailer-style.

Regions come from DWPose's face/hand keypoints (ONNX), not from YOLO .pt detectors (pickles).
Each region is cropped with margin, upscaled to 1024², restored by Qwen-Image-2.1 as an edit (the
identity image is passed as a second reference for faces), scaled back and blended in with a
feathered elliptical mask.

Only parts that are actually visible are refined. DWPose always predicts face and hand keypoints,
even for a hand in a pocket or behind the back, and an edit of such a region paints a hand where
there is none. Two gates, cheapest first:
  1. confidence: mean keypoint confidence of the part >= MIN_MEAN_CONF (drops clearly hidden parts);
  2. visibility: the local vision LLM is shown each remaining crop and answers yes/no.
Skipped parts are returned with a reason and drawn as grey boxes on the review overlay.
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
# Mean DWPose confidence over the part's keypoints. Measured (2026-11-30): visible hands 0.78-0.98,
# hands behind the back 0.36-0.46. Hidden hands in pockets/under arms still reach 0.70-0.77, which is
# why the LLM visibility check follows.
MIN_MEAN_CONF = 0.5
# Used only when the LLM check fails: then a part must be this confident to be refined.
FALLBACK_MEAN_CONF = 0.85
SAME_HAND_IOU = 0.5  # both hand predictions on one hand: keep the more confident one

# Partly visible parts (from a 3D scene): tell the editor not to complete what is hidden.
PARTIAL_NOTE = {
    "hand": " Part of the hand is hidden (behind the body, clothing or an object): keep that part hidden and do not "
            "add fingers that are not visible.",
    "face": " Part of the face is hidden or turned away: keep it that way.",
}
# A detected part is trusted to be the scene's part when its centre is within this share of the scene box's side.
HINT_MAX_OFFSET = 0.6

VISIBLE_Q = {
    "face": ("Look at this image crop. Is a human face actually visible in it, with the eyes, nose or mouth "
             "showing (not the back of the head, not covered, not out of frame)? "
             "Answer with exactly one word: yes or no."),
    "hand": ("Look at this image crop. Is a human hand with fingers actually visible in it (not hidden in a "
             "pocket, behind the body, under an arm or out of frame)? Answer with exactly one word: yes or no."),
}


def _box(points: list, w: int, h: int):
    pts = [(p[0] * w, p[1] * h) for p in points if p[2] >= KP_THRESHOLD]
    if len(pts) < 4:
        return None
    xs, ys = zip(*pts)
    return min(xs), min(ys), max(xs), max(ys)


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def regions(pose: dict, kinds: list[str]) -> tuple[list[dict], list[dict]]:
    """-> (candidates, skipped). Each entry: kind, part, box, source_px, conf; skipped ones also a reason."""
    w, h = pose["width"], pose["height"]
    out, skipped = [], []
    if not pose["people"]:
        return out, skipped
    p = pose["people"][0]
    cand = []
    if "face" in kinds:
        cand.append(("face", "face", p["face"]))
    if "hands" in kinds:
        cand += [("hand", "left_hand", p["left_hand"]), ("hand", "right_hand", p["right_hand"])]
    for kind, part, pts in cand:
        conf = round(float(np.mean([k[2] for k in pts])), 3) if pts else 0.0
        b = _box(pts, w, h)
        if b is None:
            skipped.append({"kind": kind, "part": part, "conf": conf, "reason": "not detected"})
            continue
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        side = max(b[2] - b[0], b[3] - b[1], MIN_SIDE[kind]) * EXPAND[kind]
        side = min(side, w, h)
        x0 = int(round(min(max(cx - side / 2, 0), w - side)))
        y0 = int(round(min(max(cy - side / 2, 0), h - side)))
        r = {"kind": kind, "part": part, "box": [x0, y0, x0 + int(side), y0 + int(side)], "source_px": int(side),
             "conf": conf}
        if conf < MIN_MEAN_CONF:
            skipped.append({**r, "reason": f"low keypoint confidence ({conf:.2f} < {MIN_MEAN_CONF})"})
        else:
            out.append(r)
    hands = [r for r in out if r["kind"] == "hand"]
    if len(hands) == 2 and _iou(hands[0]["box"], hands[1]["box"]) > SAME_HAND_IOU:
        weak = min(hands, key=lambda r: r["conf"])
        out.remove(weak)
        skipped.append({**weak, "reason": "same hand as the other prediction"})
    return out, skipped


def apply_hint(regs: list[dict], skipped: list[dict], hint: dict, kinds: list[str], w: int, h: int
               ) -> tuple[list[dict], list[dict], list[dict]]:
    """Use a 3D scene's per-part visibility instead of asking the LLM. -> (keep, skipped, uncertain).
    hint = {"pose": the scene's skeleton (normalised, same aspect), "visibility": {part: visible|partial|hidden}}.
    Hidden parts are skipped. A visible/partial part is kept when DWPose found it where the scene has it. If DWPose
    found it elsewhere (the image drifted from the 3D pose) or not at all, it is returned as uncertain, for the LLM
    check: refining an empty scene box paints in a part the image doesn't have."""
    scene_regs, scene_missing = regions({**hint["pose"], "width": w, "height": h}, kinds)
    scene_box = {r["part"]: r for r in scene_regs + [x for x in scene_missing if "box" in x]}
    found = {r["part"]: r for r in regs}
    weak = {r["part"]: r for r in skipped if "box" in r}
    vis = hint.get("visibility") or {}
    parts = (["face"] if "face" in kinds else []) + (["left_hand", "right_hand"] if "hands" in kinds else [])
    keep, out_skipped, uncertain = [], [], []
    for part in parts:
        state, sr, r = vis.get(part, "visible"), scene_box.get(part), found.get(part) or weak.get(part)
        kind = "face" if part == "face" else "hand"
        if state == "hidden":
            out_skipped.append({**(r or {"kind": kind, "part": part, "conf": 0.0}), "reason": "hidden in the 3D scene"})
            continue
        tag = {"visibility": state, "partial": state == "partial"}
        if sr is None:   # out of the scene's frame (or no points): only the LLM can tell
            if part in found:
                uncertain.append(found[part])
            elif r:
                out_skipped.append(r)
            else:
                out_skipped.append({"kind": kind, "part": part, "conf": 0.0, "reason": "not detected"})
            continue
        if r is None:   # DWPose missed it although the scene has it: the image may not (seen: a hand at the chin
            # that the generated image left at the side got painted in) -> the LLM looks at the scene's box
            uncertain.append({**sr, **tag, "box_from": "3d scene", "note": "not detected; the 3D scene has it here"})
            continue
        (ax, ay), (bx, by) = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in (r["box"], sr["box"])]
        if ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 > HINT_MAX_OFFSET * (sr["box"][2] - sr["box"][0]):
            uncertain.append({**{k: v for k, v in r.items() if k != "reason"}, **tag, "note": "not where the 3D scene has it"})
        else:
            keep.append({**{k: v for k, v in r.items() if k != "reason"}, **tag, "box_from": "dwpose"})
    return keep, out_skipped, uncertain


def verify_visible(llm, img: Image.Image, regs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Ask the vision LLM, per crop, whether the part is really visible. -> (visible, skipped)."""
    keep, skipped = [], []
    for r in regs:
        crop = img.crop(tuple(r["box"])).resize((384, 384), Image.LANCZOS)
        msg = [{"role": "user", "content": [{"type": "image", "image": crop},
                                            {"type": "text", "text": VISIBLE_Q[r["kind"]]}]}]
        ans = llm.chat(msg, max_new_tokens=8, temperature=0.0, thinking=False)["text"].strip().lower()
        r = {**r, "visible_answer": ans}
        if ans.startswith("yes"):
            keep.append(r)
        else:
            skipped.append({**r, "reason": f"not visible (LLM answered {ans!r})"})
    return keep, skipped


def confidence_fallback(regs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Without the LLM check, only refine parts DWPose is very sure about."""
    keep = [r for r in regs if r["conf"] >= FALLBACK_MEAN_CONF]
    skipped = [{**r, "reason": f"visibility check unavailable and confidence {r['conf']:.2f} < "
                              f"{FALLBACK_MEAN_CONF}"} for r in regs if r["conf"] < FALLBACK_MEAN_CONF]
    return keep, skipped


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


def refine(engine, base: Image.Image, regs: list[dict], *, identity: Image.Image | None, style: str,
           seed: int) -> Image.Image:
    """Edit each region in `regs` (already located and checked) and paste it back."""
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
        prompt = PROMPTS[r["kind"]].format(style=style_txt, idref=idref) + (PARTIAL_NOTE[r["kind"]] if r.get("partial") else "")
        fixed, meta = engine.generate(prompt=prompt, negative_prompt=None, references=refs, width=1024, height=1024,
                                      steps=None, seed=seed, true_cfg_scale=1.0, rgba=False, ref_resolution=768)
        side = x1 - x0
        patch = _match_colors(fixed.convert("RGB").resize((side, side), Image.LANCZOS),
                              base.crop((x0, y0, x1, y1)))
        out.paste(patch, (x0, y0), _feather_mask(side))
        r.update(gpu_seconds=meta.get("gpu_seconds"), vram_mode=meta.get("vram_mode"))
    return out


def overlay(img: Image.Image, regs: list[dict], skipped: list[dict]) -> Image.Image:
    """Review overlay: refined regions in colour (face red, hands blue), skipped ones in grey."""
    ov = img.copy()
    d = ImageDraw.Draw(ov)
    lw = max(2, img.width // 300)
    for r in skipped:
        if "box" in r:
            d.rectangle(r["box"], outline=(150, 150, 150), width=max(1, lw // 2))
    for r in regs:
        d.rectangle(r["box"], outline=(255, 64, 64) if r["kind"] == "face" else (64, 160, 255), width=lw)
    return ov
