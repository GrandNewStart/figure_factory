"""DWPose whole-body pose extraction (ONNX) and OpenPose-style skeleton rendering.

Pipeline: YOLOX-L person detection -> top-down DWPose-L (COCO-WholeBody, 133 keypoints, SimCC head)
-> OpenPose-18 body + 2x21 hand + 68 face keypoints.

Pose JSON (resolution-independent, coordinates normalized to 0..1):
    {"width": W, "height": H, "people": [{"body": [[x, y, conf] x18], "left_hand": [...x21],
     "right_hand": [...x21], "face": [...x68], "feet": [...x6], "box": [x0, y0, x1, y1], "score": s}]}
A point with conf < KP_THRESHOLD is treated as missing.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from common import config
from common.model_manager import ModelSpec

log = logging.getLogger("ff.pose")
NAME = "dwpose"
KP_THRESHOLD = 0.3

# COCO-WholeBody body (17) -> OpenPose-18 order. Index 1 (neck) is the shoulder midpoint.
COCO_TO_OP = [0, None, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]

# OpenPose drawing tables (1-indexed limb pairs, as in the original renderer).
LIMBS = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], [10, 11], [2, 12], [12, 13], [13, 14],
         [2, 1], [1, 15], [15, 17], [1, 16], [16, 18]]
COLORS = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0],
          [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255],
          [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]]
HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12],
              [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20]]


def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        iou = inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter + 1e-9)
        order = order[1:][iou <= thr]
    return keep


@dataclass
class DWPose:
    det: object
    pose: object
    det_size: tuple = (640, 640)
    pose_size: tuple = (288, 384)  # (w, h)

    # ---- detection (YOLOX) ---------------------------------------------------------------------
    def detect(self, bgr: np.ndarray, score_thr: float = 0.3) -> list[tuple[np.ndarray, float]]:
        h, w = bgr.shape[:2]
        r = min(self.det_size[0] / h, self.det_size[1] / w)
        padded = np.full((*self.det_size, 3), 114, dtype=np.uint8)
        padded[: int(h * r), : int(w * r)] = cv2.resize(bgr, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        x = padded.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.det.run(None, {self.det.get_inputs()[0].name: x})[0][0]  # (N, 85) raw YOLOX head
        grids, strides = [], []
        for s in (8, 16, 32):
            hs, ws = self.det_size[0] // s, self.det_size[1] // s
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2)); strides.append(np.full((hs * ws, 1), s))
        grids, strides = np.concatenate(grids), np.concatenate(strides)
        out[:, :2] = (out[:, :2] + grids) * strides
        out[:, 2:4] = np.exp(out[:, 2:4]) * strides
        boxes = np.empty((len(out), 4), np.float32)
        boxes[:, 0] = out[:, 0] - out[:, 2] / 2; boxes[:, 1] = out[:, 1] - out[:, 3] / 2
        boxes[:, 2] = out[:, 0] + out[:, 2] / 2; boxes[:, 3] = out[:, 1] + out[:, 3] / 2
        boxes /= r
        scores = out[:, 4] * out[:, 5]  # objectness x person-class score
        m = scores > score_thr
        boxes, scores = boxes[m], scores[m]
        keep = _nms(boxes, scores, 0.45) if len(boxes) else []
        return [(boxes[i], float(scores[i])) for i in keep]

    # ---- top-down keypoints (DWPose SimCC) ------------------------------------------------------
    def keypoints(self, bgr: np.ndarray, box: np.ndarray) -> np.ndarray:
        pw, ph = self.pose_size
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bw, bh = (x1 - x0) * 1.25, (y1 - y0) * 1.25
        if bw > bh * pw / ph:
            bh = bw * ph / pw
        else:
            bw = bh * pw / ph
        src = np.array([[cx, cy], [cx, cy - bh / 2], [cx - bw / 2, cy - bh / 2]], np.float32)
        dst = np.array([[pw / 2, ph / 2], [pw / 2, 0], [0, 0]], np.float32)
        warp = cv2.warpAffine(bgr, cv2.getAffineTransform(src, dst), (pw, ph), flags=cv2.INTER_LINEAR)
        rgb = warp[..., ::-1].astype(np.float32)
        rgb = (rgb - np.array([123.675, 116.28, 103.53])) / np.array([58.395, 57.12, 57.375])
        x = rgb.transpose(2, 0, 1)[None].astype(np.float32)
        sx, sy = self.pose.run(None, {self.pose.get_inputs()[0].name: x})
        locx, locy = sx[0].argmax(-1) / 2.0, sy[0].argmax(-1) / 2.0
        conf = np.minimum(sx[0].max(-1), sy[0].max(-1))
        kx = locx / pw * bw + cx - bw / 2
        ky = locy / ph * bh + cy - bh / 2
        return np.stack([kx, ky, conf], -1)  # (133, 3) in image pixels

    def extract(self, img: Image.Image, max_people: int = 4) -> dict:
        rgb = np.array(img.convert("RGB"))
        bgr = rgb[..., ::-1].copy()
        h, w = bgr.shape[:2]
        people = []
        for box, score in sorted(self.detect(bgr), key=lambda d: -d[1])[:max_people]:
            k = self.keypoints(bgr, box)
            body = []
            for idx in COCO_TO_OP:
                if idx is None:  # neck = shoulder midpoint
                    a, b = k[5], k[6]
                    body.append([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, min(a[2], b[2])])
                else:
                    body.append(list(k[idx]))
            norm = lambda pts: [[float(p[0] / w), float(p[1] / h), float(p[2])] for p in pts]
            people.append({"body": norm(body), "feet": norm(k[17:23]), "face": norm(k[23:91]),
                           "left_hand": norm(k[91:112]), "right_hand": norm(k[112:133]),
                           "box": [float(box[0] / w), float(box[1] / h), float(box[2] / w), float(box[3] / h)],
                           "score": score})
        return {"width": w, "height": h, "people": people}


# ---- rendering -----------------------------------------------------------------------------------
def render(pose: dict, width: int | None = None, height: int | None = None, *, hands: bool = True,
           face: bool = True, background: Image.Image | None = None) -> Image.Image:
    """OpenPose-style skeleton on black (or over `background` for review overlays)."""
    W, H = width or pose["width"], height or pose["height"]
    canvas = np.zeros((H, W, 3), np.uint8) if background is None else np.array(
        background.convert("RGB").resize((W, H)))[..., ::-1].copy()
    scale = math.sqrt(W * H) / 1024
    stick = max(2, int(round(4 * scale)))
    ok = lambda p: p[2] >= KP_THRESHOLD
    px = lambda p: (p[0] * W, p[1] * H)
    for person in pose["people"]:
        body = person["body"]
        for i, (a, b) in enumerate(LIMBS):
            pa, pb = body[a - 1], body[b - 1]
            if not (ok(pa) and ok(pb)):
                continue
            (xa, ya), (xb, yb) = px(pa), px(pb)
            mx, my = (xa + xb) / 2, (ya + yb) / 2
            length = math.hypot(xa - xb, ya - yb)
            angle = math.degrees(math.atan2(ya - yb, xa - xb))
            poly = cv2.ellipse2Poly((int(mx), int(my)), (int(length / 2), stick), int(angle), 0, 360, 1)
            layer = canvas.copy()
            cv2.fillConvexPoly(layer, poly, COLORS[i][::-1])
            canvas = cv2.addWeighted(canvas, 0.4, layer, 0.6, 0)
        for i, p in enumerate(body):
            if ok(p):
                cv2.circle(canvas, tuple(int(v) for v in px(p)), stick, COLORS[i][::-1], -1)
        if hands:
            for hand in (person.get("left_hand"), person.get("right_hand")):
                if not hand:
                    continue
                for e, (a, b) in enumerate(HAND_EDGES):
                    if ok(hand[a]) and ok(hand[b]):
                        hsv = np.uint8([[[int(180 * e / len(HAND_EDGES)), 255, 255]]])
                        col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].tolist()
                        cv2.line(canvas, tuple(int(v) for v in px(hand[a])), tuple(int(v) for v in px(hand[b])),
                                 col, max(1, stick // 2))
                for p in hand:
                    if ok(p):
                        cv2.circle(canvas, tuple(int(v) for v in px(p)), max(1, stick // 2), (255, 0, 0), -1)
        if face and person.get("face"):
            for p in person["face"]:
                if ok(p):
                    cv2.circle(canvas, tuple(int(v) for v in px(p)), max(1, stick // 2), (255, 255, 255), -1)
    return Image.fromarray(canvas[..., ::-1])


def visible_summary(pose: dict) -> dict:
    """Counts used by reviewers and the agent: people found and how complete each skeleton is."""
    out = []
    for p in pose["people"]:
        out.append({"body_points": sum(1 for k in p["body"] if k[2] >= KP_THRESHOLD),
                    "hand_points": sum(1 for h in ("left_hand", "right_hand") for k in p[h] if k[2] >= KP_THRESHOLD),
                    "score": round(p["score"], 3)})
    return {"people": len(pose["people"]), "detail": out}


def _load(mm) -> DWPose:
    import onnxruntime as ort

    d = config.MODELS_DIR / "yzd-v__DWPose"
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    t0 = time.time()
    det = ort.InferenceSession(str(d / "yolox_l.onnx"), providers=providers)
    pose = ort.InferenceSession(str(d / "dw-ll_ucoco_384.onnx"), providers=providers)
    log.info("DWPose ready in %.1fs on %s", time.time() - t0, det.get_providers()[0])
    return DWPose(det, pose)


def specs() -> list[ModelSpec]:
    return [ModelSpec(name=NAME, loader=_load, resident_gb=1.0, ram_gb=0.5, ram_load_peak_gb=1.0,
                      description="DWPose-L whole-body keypoints (ONNX) + YOLOX-L person detector")]
