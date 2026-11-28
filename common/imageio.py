"""Image (de)serialization helpers. The API moves images as base64-encoded PNG/JPEG."""
import base64
import io

import numpy as np
from PIL import Image


def b64_to_image(data: str) -> Image.Image:
    if "," in data[:64] and data.startswith("data:"):
        data = data.split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(data)))
    img.load()
    return img


def image_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def clean_alpha(img: Image.Image, floor: int) -> Image.Image:
    """Zero out alpha values at or below `floor` (removes the faint haze native RGBA output leaves)."""
    if img.mode != "RGBA":
        return img
    arr = np.array(img)
    a = arr[..., 3]
    a[a <= floor] = 0
    arr[..., :3][a == 0] = 0
    return Image.fromarray(arr, "RGBA")


def alpha_stats(img: Image.Image) -> dict:
    if img.mode != "RGBA":
        return {}
    a = np.asarray(img.getchannel("A"))
    n = a.size
    return {
        "transparent_pct": round(100 * float((a == 0).sum()) / n, 1),
        "opaque_pct": round(100 * float((a == 255).sum()) / n, 1),
        "partial_pct": round(100 * float(((a > 0) & (a < 255)).sum()) / n, 1),
    }
