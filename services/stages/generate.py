"""Qwen-Image-2.1 generation engine (text-to-image and reference-image editing).

Memory layout (validated by tools/probe_qwen21.py):
- Text encoder (Qwen3-VL, 17.5GB bf16) lives in CPU RAM and is streamed to the GPU layer by layer
  (diffusers group offloading). It is shared by the base and turbo variants (same weights).
- Transformer is loaded in bf16, then quantized to FP8 (dynamic activation, per-row) on the GPU.
- VAE stays on the GPU and decodes in 768px tiles.
"""
from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass

import torch
from PIL import Image

from common import config
from common.imageio import alpha_stats, clean_alpha
from common.model_manager import ModelSpec

log = logging.getLogger("vf.generate")

RGBA_PREFIX = "This is an RGBA image with transparency. "
RGBA_SUFFIX = " The image has alpha channel and the background is transparent."

_te_lock = threading.Lock()
_shared: dict = {}


def _text_encoder():
    """Load the shared text encoder + processor once (CPU-resident, streamed to GPU)."""
    with _te_lock:
        if "te" not in _shared:
            from diffusers.hooks import apply_group_offloading
            from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

            t0 = time.time()
            path = config.QWEN21["base"]
            te = Qwen3VLForConditionalGeneration.from_pretrained(path / "text_encoder", dtype=torch.bfloat16)
            te.eval()
            apply_group_offloading(te, onload_device=torch.device("cuda"), offload_type="leaf_level", use_stream=True)
            _shared["te"] = te
            _shared["processor"] = Qwen3VLProcessor.from_pretrained(path / "processor")
            log.info("text encoder ready in %.1fs (CPU-resident, streamed)", time.time() - t0)
        return _shared["te"], _shared["processor"]


@dataclass
class Qwen21Engine:
    variant: str
    pipe: object

    def generate(self, *, prompt: str, negative_prompt: str | None, references: list[Image.Image],
                 width: int | None, height: int | None, steps: int | None, seed: int | None,
                 true_cfg_scale: float, rgba: bool) -> tuple[Image.Image, dict]:
        steps = steps or config.QWEN21_DEFAULT_STEPS[self.variant]
        seed = seed if seed is not None else random.randrange(2**31)
        full_prompt = f"{RGBA_PREFIX}{prompt.strip()}{RGBA_SUFFIX}" if rgba else prompt
        kwargs = dict(
            prompt=full_prompt,
            num_inference_steps=steps,
            generator=torch.Generator("cpu").manual_seed(seed),
            true_cfg_scale=true_cfg_scale,
        )
        if negative_prompt:
            kwargs["negative_prompt"] = negative_prompt
        if references:
            kwargs["image"] = references
        if width and height:
            kwargs.update(width=width, height=height)
        elif not references:
            kwargs.update(width=1024, height=1024)

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.inference_mode():
            img = self.pipe(**kwargs).images[0]
        torch.cuda.synchronize()
        elapsed = time.time() - t0

        if rgba:
            img = clean_alpha(img.convert("RGBA"), config.ALPHA_NOISE_FLOOR)
        else:
            img = img.convert("RGB")  # pipeline always returns RGBA; alpha is ~opaque noise here
        meta = {
            "model": f"Qwen-Image-2.1{'-Turbo' if self.variant == 'turbo' else ''}",
            "variant": self.variant,
            "precision": "transformer fp8 (torchao dynamic, per-row); text encoder bf16",
            "seed": seed,
            "steps": steps,
            "true_cfg_scale": true_cfg_scale,
            "width": img.width,
            "height": img.height,
            "rgba": rgba,
            "n_references": len(references),
            "prompt_sent": full_prompt,
            "gpu_seconds": round(elapsed, 2),
            "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        }
        if rgba:
            meta["alpha"] = alpha_stats(img)
        return img, meta


def _load(variant: str) -> Qwen21Engine:
    from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow, quantize_

    te, processor = _text_encoder()
    path = config.QWEN21[variant]
    tf = QwenImage21Transformer2DModel.from_pretrained(path / "transformer", torch_dtype=torch.bfloat16)
    tf.to("cuda")
    quantize_(tf, Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()))
    pipe = QwenImage21Pipeline.from_pretrained(
        path, transformer=tf, text_encoder=te, processor=processor, torch_dtype=torch.bfloat16
    )
    pipe.vae.to("cuda")
    t = config.QWEN21_VAE_TILE
    pipe.vae.enable_tiling(t, t, t * 3 // 4, t * 3 // 4)
    pipe.set_progress_bar_config(disable=True)
    return Qwen21Engine(variant, pipe)


def _unload(engine: Qwen21Engine) -> None:
    # The text encoder is shared and stays in CPU RAM (held by _shared); dropping the pipeline
    # releases the transformer and VAE, the only GPU-resident parts.
    engine.pipe = None


def specs() -> list[ModelSpec]:
    return [
        ModelSpec(
            name=f"qwen21-{v}",
            loader=lambda v=v: _load(v),
            unloader=_unload,
            resident_gb=config.QWEN21_RESIDENT_GB,
            load_peak_gb=config.QWEN21_LOAD_PEAK_GB,
            description=d,
        )
        for v, d in (
            ("turbo", "Qwen-Image-2.1-Turbo, 8 steps (~13s @1024²). Fast attempts during review."),
            ("base", "Qwen-Image-2.1, 40 steps (~61s @1024²). Final quality."),
        )
    ]
