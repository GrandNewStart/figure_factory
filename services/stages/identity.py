"""Identity analysis of a user-supplied reference image (Mode B).

DWPose finds the people; the chosen person's face is cropped from its face keypoints and the figure
is cut out with BiRefNet (on a light-grey background, which is what the generator sees best).
The caption (hair, outfit, style) is written by the local LLM in the plan step, which sees the
same image. Output: face crop, figure cutout, people list, warnings.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from services.stages.pose import KP_THRESHOLD

BG = (235, 235, 235)


def _face_box(person: dict, w: int, h: int, expand: float = 1.8):
    pts = [(p[0] * w, p[1] * h) for p in person["face"] if p[2] >= KP_THRESHOLD]
    if len(pts) < 10:
        return None
    xs, ys = zip(*pts)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2 - 0.08 * (max(ys) - min(ys))  # include forehead/hair
    side = min(max(max(xs) - min(xs), max(ys) - min(ys)) * expand, w, h)
    x0 = int(round(min(max(cx - side / 2, 0), w - side)))
    y0 = int(round(min(max(cy - side / 2, 0), h - side)))
    return [x0, y0, x0 + int(side), y0 + int(side)]


def choose(people: list[dict], select: str) -> int:
    if not people:
        return -1
    if select.isdigit():
        return min(int(select), len(people) - 1)
    area = lambda p: (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1])
    cx = lambda p: (p["box"][0] + p["box"][2]) / 2
    if select == "left":
        return min(range(len(people)), key=lambda i: cx(people[i]))
    if select == "right":
        return max(range(len(people)), key=lambda i: cx(people[i]))
    if select == "center":
        return min(range(len(people)), key=lambda i: abs(cx(people[i]) - 0.5))
    return max(range(len(people)), key=lambda i: area(people[i]))  # "largest"


def analyze(dw, matter, img: Image.Image, select: str = "largest") -> dict:
    rgb = img.convert("RGB")
    w, h = rgb.size
    pose = dw.extract(rgb, max_people=6)
    people = pose["people"]
    idx = choose(people, select)
    warnings = []
    if not people:
        warnings.append("no person detected")
    elif len(people) > 1:
        warnings.append(f"{len(people)} people detected; using #{idx} ({select}). Adjust with 'left'/'right'/'center'.")
    if min(w, h) < 512:
        warnings.append(f"low resolution ({w}x{h})")
    face_img = figure = None
    info = {"people": [{"box": p["box"], "score": round(p["score"], 3)} for p in people], "chosen": idx}
    if idx >= 0:
        person = people[idx]
        fb = _face_box(person, w, h)
        if fb is None:
            warnings.append("face not visible enough to crop")
        else:
            face_img = rgb.crop(fb)
            info["face_box"], info["face_px"] = fb, fb[2] - fb[0]
            if fb[2] - fb[0] < 128:
                warnings.append(f"face is small ({fb[2] - fb[0]}px); identity may be weak")
        # figure: alpha matte of the whole image, cropped to the chosen person's box (+margin), on grey
        alpha = matter.alpha(rgb, 1024)
        bx = person["box"]
        mx, my = 0.08 * (bx[2] - bx[0]), 0.05 * (bx[3] - bx[1])
        box = [max(0, int((bx[0] - mx) * w)), max(0, int((bx[1] - my) * h)),
               min(w, int((bx[2] + mx) * w)), min(h, int((bx[3] + my) * h))]
        a = (alpha * 255).astype(np.uint8)
        bg = np.full((h, w, 3), BG, np.uint8)
        comp = (np.asarray(rgb) * (a[..., None] / 255) + bg * (1 - a[..., None] / 255)).astype(np.uint8)
        figure = Image.fromarray(comp).crop(box)
        info["figure_box"] = box
    return {"face": face_img, "figure": figure, "info": info, "warnings": warnings}
