"""Advisory checks: numbers shown to the reviewer. They never accept or reject anything.

pose_similarity: DWPose on the generated image vs. the target skeleton. Both skeletons are moved to
the torso centre and scaled by torso length (neck to hip centre), so position and size don't
matter, only the pose. Per-keypoint similarity is OKS-like: exp(-d² / 2σ²) with σ = 0.25 torso lengths.
"""
from __future__ import annotations

import math

KP = 0.3
NECK, RHIP, LHIP = 1, 8, 11
SIGMA = 0.25


def _norm(person: dict, w: int, h: int):
    pts = [(p[0] * w, p[1] * h, p[2]) for p in person["body"]]
    neck, rh, lh = pts[NECK], pts[RHIP], pts[LHIP]
    if min(neck[2], rh[2], lh[2]) < KP:
        return None
    hip = ((rh[0] + lh[0]) / 2, (rh[1] + lh[1]) / 2)
    cx, cy = (neck[0] + hip[0]) / 2, (neck[1] + hip[1]) / 2
    torso = math.hypot(neck[0] - hip[0], neck[1] - hip[1]) or 1.0
    return [((x - cx) / torso, (y - cy) / torso, c) for x, y, c in pts]


def pose_similarity(target: dict, result: dict) -> dict:
    if not target.get("people") or not result.get("people"):
        return {"pose_similarity": None, "note": "no person in " + ("target" if not target.get("people") else "result")}
    a = _norm(target["people"][0], target["width"], target["height"])
    b = _norm(result["people"][0], result["width"], result["height"])
    if a is None or b is None:
        return {"pose_similarity": None, "note": "torso not visible enough to compare"}
    sims, worst = [], []
    names = ["nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist", "r_hip",
             "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear"]
    for i, (p, q) in enumerate(zip(a, b)):
        if p[2] < KP or q[2] < KP or i >= 14:  # body joints only (eyes/ears are noisy)
            continue
        d = math.hypot(p[0] - q[0], p[1] - q[1])
        s = math.exp(-d * d / (2 * SIGMA * SIGMA))
        sims.append(s)
        worst.append((s, names[i]))
    if not sims:
        return {"pose_similarity": None, "note": "no comparable joints"}
    worst.sort()
    return {"pose_similarity": round(sum(sims) / len(sims), 3), "joints_compared": len(sims),
            "least_matching": [n for s, n in worst[:3] if s < 0.6]}
