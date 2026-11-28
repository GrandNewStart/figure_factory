"""Background removal with BiRefNet_HR-matting (alpha matte, trained at 2048²).

The model ships as remote code inside its HF repo (birefnet.py). It was read before use on
2026-11-28: no network or file access at runtime (`bb_pretrained: false`), and the one eval()
builds a backbone from a fixed name in its own config.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from common import config
from common.imageio import alpha_stats
from common.model_manager import ModelSpec

log = logging.getLogger("vf.matte")
NAME = "birefnet-hr-matting"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _blur_fusion(image, fg, bg, alpha, r):
    import cv2
    ba = cv2.blur(alpha, (r, r))[..., None]
    bf = cv2.blur(fg * alpha[..., None], (r, r)) / (ba + 1e-5)
    bb = cv2.blur(bg * (1 - alpha[..., None]), (r, r)) / ((1 - ba) + 1e-5)
    a = alpha[..., None]
    return np.clip(bf + a * (image - a * bf - (1 - a) * bb), 0, 1), bb


def estimate_foreground(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Fast foreground colour estimation (blur fusion, as in BiRefNet's refine_foreground): removes the
    background colour mixed into semi-transparent edge pixels (hair halos)."""
    img = rgb.astype(np.float32) / 255
    fg, bb = _blur_fusion(img, img, img, alpha, 90)
    fg, _ = _blur_fusion(img, fg, bb, alpha, 6)
    return (fg * 255).round().astype(np.uint8)


@dataclass
class Matter:
    model: object

    def alpha(self, img: Image.Image, size: int) -> np.ndarray:
        rgb = img.convert("RGB")
        x = torch.from_numpy(np.asarray(rgb.resize((size, size), Image.BICUBIC))).permute(2, 0, 1)[None].float() / 255
        x = ((x - MEAN) / STD).to("cuda", torch.float16)
        with torch.inference_mode():
            pred = self.model(x)[-1].sigmoid().float()
        pred = torch.nn.functional.interpolate(pred, size=(img.height, img.width), mode="bilinear", align_corners=False)
        return pred[0, 0].clamp(0, 1).cpu().numpy()

    def cutout(self, img: Image.Image, size: int = 2048, floor: int = config.ALPHA_NOISE_FLOOR,
               decontaminate: bool = True) -> tuple[Image.Image, dict]:
        t0 = time.time()
        af = self.alpha(img, size)
        a = (af * 255).round().astype(np.uint8)
        a[a <= floor] = 0
        rgb = np.asarray(img.convert("RGB"))
        if decontaminate:
            rgb = estimate_foreground(rgb, a.astype(np.float32) / 255)
        rgba = np.dstack([rgb, a])
        rgba[a == 0, :3] = 0
        out = Image.fromarray(rgba, "RGBA")
        return out, {"method": "birefnet_hr_matting", "resolution": size, "decontaminate": decontaminate,
                     "seconds": round(time.time() - t0, 2),
                     "alpha": alpha_stats(out)}


def _load(mm) -> Matter:
    from transformers import AutoModelForImageSegmentation

    path = config.MODELS_DIR / "ZhengPeng7__BiRefNet_HR-matting"
    model = AutoModelForImageSegmentation.from_pretrained(str(path), trust_remote_code=True)
    return Matter(model.to("cuda", torch.float16).eval())


def specs() -> list[ModelSpec]:
    return [ModelSpec(name=NAME, loader=_load, resident_gb=1.0, load_peak_gb=1.5, ram_gb=0.3, ram_load_peak_gb=1.5,
                      description="BiRefNet_HR-matting: alpha matte at 2048² for background removal")]
