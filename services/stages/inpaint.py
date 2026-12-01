"""Area edits (inpainting): change only the masked part of an image.

The mask (white = change) is cleaned up, a box around it (+25%, min 64 px) is cropped and scaled to ~1 MP, and one of
two engines produces a new crop:
  edit     Qwen-Image-2.1 edits the crop from an instruction (the refine step's crop-edit-paste pattern)
  inpaint  masked generation through Fun ControlNet-Union's inpaint inputs (keep-mask + masked-image latents); the
           latents outside the mask follow the original at every step
The new crop is colour-corrected from a ring just OUTSIDE the mask (a whole-crop match would undo a requested colour
change), then pasted through the feathered mask. Pixels beyond the feather are the original's, bit for bit.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

EDIT_TEMPLATE = ("Change only this part of image 1: {instruction}. Keep everything else in image 1 exactly the same: "
                 "framing, pose, body, lighting, colours and every detail outside the change.{idref}")
# masked generation needs a description of what is there, not an instruction ("a bright red raincoat", not "make the
# raincoat red"); the caller passes a description when it has one
INPAINT_TEMPLATE = "{instruction}. Seamless, consistent with the surrounding image, same lighting and style.{idref}"
PAD, MIN_PAD = 0.25, 64
AREA = 1024 * 1024


class MaskError(ValueError):
    pass


def clean_mask(mask: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Binary L mask at the image size; small holes and specks removed (closing then opening, 5 px)."""
    m = mask.convert("L").resize(size, Image.NEAREST).point(lambda v: 255 if v > 127 else 0)
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    m = m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    if m.getbbox() is None:
        raise MaskError("the mask is empty: paint the area to change")
    return m


def crop_box(mask: Image.Image) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = mask.getbbox()
    w, h = mask.size
    px, py = max(MIN_PAD, int((x1 - x0) * PAD)), max(MIN_PAD, int((y1 - y0) * PAD))
    return max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)


def work_size(box) -> tuple[int, int]:
    """The crop's working size: ~1 MP, multiples of 32 (no more than 4x upscaling)."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    s = min((AREA / (bw * bh)) ** 0.5, 4.0)
    return max(256, int(round(bw * s / 32)) * 32), max(256, int(round(bh * s / 32)) * 32)


def ring_match(patch: Image.Image, orig: Image.Image, mask: Image.Image, width: int) -> Image.Image:
    """Brightness/colour offset measured on a ring just outside the mask, using only the ring pixels the model left
    (nearly) unchanged. The edit model sometimes shifts a crop's overall brightness, which would show as a halo; but
    when it also changed things outside the mask (e.g. the sleeves of a re-coloured coat), those pixels say nothing
    about a shift and are ignored. Too few unchanged pixels: no correction. Mean offset only (a std transfer
    exaggerated contrast)."""
    ring = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(2 * width + 1)), mask)
    r = np.asarray(ring) > 127
    p, o = np.asarray(patch, np.float32), np.asarray(orig, np.float32)
    if r.sum() < 50:
        return patch
    diff = np.abs(p - o).mean(2)
    same = r & (diff < 40)
    if same.sum() < max(50, 0.3 * r.sum()):
        return patch
    shift = (o[same] - p[same]).mean(0)
    return Image.fromarray(np.clip(p + shift, 0, 255).astype(np.uint8))


def edit_area(engine, base: Image.Image, mask: Image.Image, instruction: str, *, method: str = "edit",
              control=None, identity: Image.Image | None = None, seed: int = 0) -> tuple[Image.Image, dict]:
    base = base.convert("RGB")
    mask = clean_mask(mask, base.size)
    box = crop_box(mask)
    ww, wh = work_size(box)
    crop = base.crop(box).resize((ww, wh), Image.LANCZOS)
    mcrop = mask.crop(box).resize((ww, wh), Image.NEAREST)
    idref = " If the change involves the face, it must match the person in image 2." if identity is not None else ""
    refs = [identity.convert("RGB")] if identity is not None else []
    if method == "edit":
        prompt = EDIT_TEMPLATE.format(instruction=instruction.strip().rstrip("."), idref=idref)
        new, meta = engine.generate(prompt=prompt, negative_prompt=None, references=[crop] + refs, width=ww, height=wh,
                                    steps=None, seed=seed, true_cfg_scale=1.0, rgba=False, ref_resolution=768)
    elif method == "inpaint":
        if control is None:
            raise ValueError("the inpaint method needs the ControlNet")
        from services.stages.generate import JobTooLarge
        idref = idref.replace("image 2", "the reference image")
        prompt = INPAINT_TEMPLATE.format(instruction=instruction.strip().rstrip("."), idref=idref)
        ref_res = 768
        for _ in range(3):   # control + reference + ~1 MP work area sits at the VRAM budget: shrink until it fits
            try:
                new, meta = engine.generate(prompt=prompt, negative_prompt=None, references=refs, width=ww, height=wh,
                                            steps=None, seed=seed, true_cfg_scale=1.0, rgba=False, ref_resolution=ref_res,
                                            control=control, control_scale=1.0, inpaint={"image": crop, "mask": mcrop})
                break
            except JobTooLarge as e:
                if refs and e.max_ref_resolution:
                    ref_res = e.max_ref_resolution
                else:
                    ww, wh = max(256, int(ww * 0.85 / 32) * 32), max(256, int(wh * 0.85 / 32) * 32)
                    crop = base.crop(box).resize((ww, wh), Image.LANCZOS)
                    mcrop = mask.crop(box).resize((ww, wh), Image.NEAREST)
        else:
            raise
    else:
        raise ValueError(f"unknown method {method!r}")
    bw, bh = box[2] - box[0], box[3] - box[1]
    patch = new.convert("RGB").resize((bw, bh), Image.LANCZOS)
    mbox = mask.crop(box)
    feather = max(2, int(max(bw, bh) * 0.015))
    patch = ring_match(patch, base.crop(box), mbox, feather * 3)
    # grow the mask by the feather first, so the painted area is fully replaced and the blend happens just outside it
    alpha = mbox.filter(ImageFilter.MaxFilter(2 * feather + 1)).filter(ImageFilter.GaussianBlur(feather))
    out = base.copy()
    out.paste(patch, box[:2], alpha)
    meta = {**meta, "box": list(box), "work_size": [ww, wh], "feather_px": feather, "method": method,
            "mask_area_pct": round(100 * np.count_nonzero(np.asarray(mask)) / (mask.width * mask.height), 2)}
    return out, meta


def overlay(img: Image.Image, mask: Image.Image) -> Image.Image:
    """The result with the edited area outlined in red."""
    m = clean_mask(mask, img.size)
    edge = ImageChops.subtract(m.filter(ImageFilter.MaxFilter(5)), m)
    out = img.convert("RGB").copy()
    out.paste((230, 40, 40), (0, 0), edge)
    return out
