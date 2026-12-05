"""Qwen-Image-2.1 generation engine (text-to-image and reference-image editing).

Memory layout (validated by tools/probe_qwen21.py, see PIPELINE_PLAN.md "VRAM strategy"):
- Text encoder (Qwen3-VL, 17.5GB bf16) lives in CPU RAM and is streamed to the GPU layer by layer
  (diffusers group offloading). Shared by the base and turbo variants (same weights).
- Transformer: bf16 -> FP8 (torchao dynamic activation, per-row), resident on GPU (6.6GB).
- VAE resident on GPU, decodes in 768px tiles.

Per-job VRAM policy:
- References are resized to `ref_resolution`² area (default 768) independently of the output size.
- The reference KV cache is freed at the end of the last denoising step, before VAE decode.
- Modes: standard -> no_kv_cache. `auto` picks the cheapest mode whose estimated peak fits the
  budget and retries in no_kv_cache on OOM. If neither fits, the job is refused (JobTooLarge)
  with the largest ref_resolution that would fit.
- A transformer-streaming mode was tried and removed (2026-11-28): with the text encoder already
  pinned in RAM (17.5GB of 30GB), pinning the transformer as well froze the workstation.
"""
from __future__ import annotations

import gc
import logging
import math
import random
import time
from dataclasses import dataclass

import torch
from PIL import Image

from common import config
from common.imageio import alpha_stats, clean_alpha
from common.model_manager import ModelSpec

log = logging.getLogger("ff.generate")

RGBA_PREFIX = "This is an RGBA image with transparency. "
RGBA_SUFFIX = " The image has alpha channel and the background is transparent."
MODES = ("standard", "no_kv_cache")
GB = 1024**3
PATCH = 16  # one transformer token per 16x16 pixel tile



# ---- KV cache tracking (so it can be freed before VAE decode) ------------------------------------
_live_caches: list = []


def _install_kv_tracking() -> None:
    import diffusers.pipelines.qwenimage21.pipeline_qwenimage21 as pmod
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

    if getattr(pmod.QwenImage21KVCache, "_ff_tracking", False):
        return

    class TrackingKVCache(QwenImage21KVCache):
        _ff_tracking = True

        def __init__(self, num_layers: int):
            super().__init__(num_layers)
            _live_caches.append(self)

    pmod.QwenImage21KVCache = TrackingKVCache


def _free_kv_caches() -> None:
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVLayerCache

    for c in _live_caches:
        c.layer_caches = [QwenImage21KVLayerCache() for _ in c.layer_caches]
    _live_caches.clear()


class JobTooLarge(Exception):
    def __init__(self, estimates: dict, max_ref_resolution: int | None):
        self.estimates = estimates
        self.max_ref_resolution = max_ref_resolution
        super().__init__(
            f"estimated peak {estimates['no_kv_cache']['peak_gb']}GB exceeds the {config.VRAM_BUDGET_GB}GB budget "
            f"even without KV cache; "
            + (f"retry with ref_resolution <= {max_ref_resolution}" if max_ref_resolution
               else "use fewer reference images or a smaller output"))


# ---- sizing helpers ------------------------------------------------------------------------------
def fit_area(area_side: int, ratio: float) -> tuple[int, int]:
    """Same rounding the pipeline uses (calculate_dimensions): w*h ≈ side², multiples of 32."""
    w = math.sqrt(area_side * area_side * ratio)
    h = w / ratio
    return round(w / 32) * 32, round(h / 32) * 32


def tokens(w: int, h: int) -> int:
    return (w // PATCH) * (h // PATCH)


def estimate_peak_gb(mode: str, out_wh: tuple[int, int], ref_whs: list[tuple[int, int]],
                     extra_resident_gb: float = 0.0, control: bool = False, n_extra: int = 0) -> dict:
    """Estimated VRAM peaks (GiB) for one job. Coefficients come from tools/probe_refs.py."""
    c = config.QWEN21_VRAM
    out_t = tokens(*out_wh)
    ref_t = sum(tokens(*wh) for wh in ref_whs)
    resident = c["resident"] + extra_resident_gb + (config.CONTROL_RESIDENT_GB if control else 0.0)
    act = c["act_per_token"] * (out_t + ref_t)
    if control:  # parallel control stream + 16 stacked skips over the whole joint sequence
        act += c["control_act_per_token"] * (out_t + ref_t)
        act += c.get("extra_control_act_per_token", 0.0) * n_extra * (out_t + ref_t)
    kv = c["kv_per_token"] * ref_t if mode == "standard" else 0.0
    denoise = resident + c["denoise_fixed"] + act + kv
    # the ControlNet is released at the end of denoising, so decode never pays for it
    decode = c["resident"] + extra_resident_gb + c["decode_fixed"] + c["decode_per_token"] * out_t
    encode = resident + c["encode_fixed"] + c["encode_per_ref_token"] * ref_t
    return {"encode_gb": round(encode, 2), "denoise_gb": round(denoise, 2), "decode_gb": round(decode, 2),
            "peak_gb": round(max(encode, denoise, decode), 2), "out_tokens": out_t, "ref_tokens": ref_t}


# ---- model loading -------------------------------------------------------------------------------
TE_NAME = "qwen21-text-encoder"


def _load_text_encoder(mm) -> tuple:
    """Shared text encoder + processor: bf16 in pinned CPU RAM, streamed to the GPU per layer."""
    from diffusers.hooks import apply_group_offloading
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    path = config.QWEN21["base"]
    te = Qwen3VLForConditionalGeneration.from_pretrained(path / "text_encoder", dtype=torch.bfloat16)
    te.eval()
    apply_group_offloading(te, onload_device=torch.device("cuda"), offload_type="leaf_level", use_stream=True,
                           low_cpu_mem_usage=not config.TE_PIN_MEMORY)
    return te, Qwen3VLProcessor.from_pretrained(path / "processor")


@dataclass
class Qwen21Engine:
    variant: str
    pipe: object

    # -- one job --------------------------------------------------------------------------------
    def plan(self, references: list[Image.Image], width: int | None, height: int | None,
             ref_resolution: int, mode: str, control: bool = False, n_extra: int = 0) -> dict:
        ref_whs = [fit_area(ref_resolution, r.width / r.height) for r in references]
        if width and height:
            out_wh = (width, height)
        elif references:  # match the last reference's aspect ratio at a 1024² area (pipeline default)
            out_wh = fit_area(1024, references[-1].width / references[-1].height)
        else:
            out_wh = (1024, 1024)
        modes = ("no_kv_cache",) if control else MODES  # ControlNet needs the full joint stream every step
        estimates = {m: estimate_peak_gb(m, out_wh, ref_whs, control=control, n_extra=n_extra) for m in modes}
        fits = [m for m in modes if estimates[m]["peak_gb"] <= config.VRAM_BUDGET_GB]
        if mode == "auto":
            if not fits:
                raise JobTooLarge(estimates, self.max_ref_resolution(references, out_wh, control, n_extra))
            chosen = fits[0]
        else:
            chosen = "no_kv_cache" if control else mode
        return {"out_wh": out_wh, "ref_whs": ref_whs, "mode": chosen, "estimates": estimates}

    def max_ref_resolution(self, references: list[Image.Image], out_wh: tuple[int, int],
                           control: bool = False, n_extra: int = 0) -> int | None:
        """Largest ref_resolution (multiple of 64) at which the job fits in no_kv_cache mode."""
        for res in range(1536, 255, -64):
            whs = [fit_area(res, r.width / r.height) for r in references]
            if estimate_peak_gb("no_kv_cache", out_wh, whs, control=control, n_extra=n_extra)["peak_gb"] <= config.VRAM_BUDGET_GB:
                return res
        return None

    def generate(self, *, prompt: str, negative_prompt: str | None, references: list[Image.Image],
                 width: int | None, height: int | None, steps: int | None, seed: int | None,
                 true_cfg_scale: float, rgba: bool, ref_resolution: int = config.DEFAULT_REF_RESOLUTION,
                 mode: str = "auto", control=None, control_image: Image.Image | None = None,
                 control_scale: float = 1.0, extra_controls: list | None = None,
                 on_denoise_end=None, init_image: Image.Image | None = None,
                 strength: float = 1.0, inpaint: dict | None = None) -> tuple[Image.Image, dict]:
        """inpaint = {"image": PIL, "mask": PIL L (255 = regenerate)} with `control` = the ControlNet: masked
        generation through the ControlNet's inpaint inputs; outside the mask the latents follow the original."""
        steps = steps or config.QWEN21_DEFAULT_STEPS[self.variant]
        seed = seed if seed is not None else random.randrange(2**31)
        self._inpaint = inpaint if (inpaint and control is not None) else None
        use_control = control is not None and (control_image is not None or self._inpaint is not None)
        plan = self.plan(references, width, height, ref_resolution, mode, control=use_control,
                         n_extra=len(extra_controls or []) if use_control else 0)
        # [(image, scale)]: the primary control (pose) plus any extra ones (e.g. a depth map)
        controls = ([(control_image, control_scale, 1.0)] + list(extra_controls or [])) if use_control else []
        self._control = (control, controls) if use_control else None
        self._on_denoise_end = on_denoise_end
        self._init = (init_image, strength) if init_image is not None and strength < 1.0 else None
        full_prompt = f"{RGBA_PREFIX}{prompt.strip()}{RGBA_SUFFIX}" if rgba else prompt

        attempts, img, run = [], None, None
        order = list(MODES[MODES.index(plan["mode"]):])
        for i, m in enumerate(order):
            try:
                img, run = self._run(m, full_prompt, negative_prompt, references, plan["out_wh"],
                                     ref_resolution, steps, seed, true_cfg_scale)
                attempts.append({"mode": m, "ok": True})
                break
            except torch.OutOfMemoryError:
                _free_kv_caches()
                gc.collect()
                torch.cuda.empty_cache()
                attempts.append({"mode": m, "ok": False, "error": "OOM"})
                log.warning("OOM in mode %s", m)
                if mode != "auto" or i == len(order) - 1:
                    raise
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
            "ref_resolution": ref_resolution,
            "ref_sizes": plan["ref_whs"],
            "prompt_sent": full_prompt,
            "vram_mode_requested": mode,
            "vram_mode": attempts[-1]["mode"],
            "vram_attempts": attempts,
            "vram_estimate": plan["estimates"][attempts[-1]["mode"]],
            "inpaint": bool(self._inpaint),
            "control": {"scale": control_scale, "size": list(control_image.size) if control_image is not None else None,
                        "extra": [{"scale": s, "end": e, "size": list(im.size)} for im, s, e in (extra_controls or [])]}
            if use_control else None,
            "img2img": {"strength": strength, "steps_run": run.pop("steps_run", None),
                        "start_sigma": run.pop("start_sigma", None)} if self._init else None,
            **run,
        }
        if rgba:
            meta["alpha"] = alpha_stats(img)
        return img, meta

    def _img2img(self, init: Image.Image, strength: float, out_wh, steps: int, seed: int) -> dict:
        """Image-to-image (flow matching): keep the last `strength` fraction of the sigma schedule and start from
        the encoded init image noised to that schedule's first (shifted) sigma: x = (1 - s) * x0 + s * noise."""
        import copy

        import numpy as np
        import diffusers.pipelines.qwenimage21.pipeline_qwenimage21 as pmod

        pipe, (w, h) = self.pipe, out_wh
        base = pipe.config.sample_sigmas or list(np.linspace(1.0, 1 / steps, steps))
        k = min(len(base) - 1, max(0, int(round(len(base) * (1.0 - strength)))))
        sigmas = [float(x) for x in base[k:]]
        dev = pipe._execution_device
        gen = torch.Generator("cpu").manual_seed(seed)
        with torch.inference_mode():
            t = pipe.image_processor.preprocess(init.convert("RGBA"), width=w, height=h).unsqueeze(2)   # the 2.1 VAE is RGBA
            noise, x0 = pipe.prepare_latents([t], 1, pipe.transformer.config.in_channels, h, w, torch.bfloat16, dev, gen)
            sched = copy.deepcopy(pipe.scheduler)
            mu = pmod.calculate_shift(noise.shape[1], sched.config.get("base_image_seq_len", 256),
                                      sched.config.get("max_image_seq_len", 4096), sched.config.get("base_shift", 0.5),
                                      sched.config.get("max_shift", 1.15))
            sched.set_timesteps(sigmas=sigmas, device="cpu", mu=mu)
            s0 = float(sched.sigmas[0])
            latents = (1.0 - s0) * x0.to(noise.dtype) + s0 * noise
        return {"sigmas": sigmas, "latents": latents, "num_inference_steps": len(sigmas), "_start_sigma": round(s0, 4)}

    def _run(self, mode, prompt, negative_prompt, references, out_wh, ref_resolution, steps, seed, cfg):
        marks = {}

        blend = None   # inpainting: outside the mask, latents follow the original noised to the next sigma

        def on_step_end(pipe, i, t, kw):
            if blend is not None and "latents" in kw:
                m, x0, noise = blend
                s_next = float(pipe.scheduler.sigmas[i + 1]) if i + 1 < len(pipe.scheduler.sigmas) else 0.0
                orig = (1.0 - s_next) * x0 + s_next * noise
                kw["latents"] = m * kw["latents"] + (1.0 - m) * orig
            ctl_ = getattr(self, "_control", None)
            if ctl_ is not None:
                ctl_[0].state.progress = (i + 1) / pipe.num_timesteps
            if i == pipe.num_timesteps - 1:
                torch.cuda.synchronize()
                marks["denoise_peak"] = torch.cuda.max_memory_allocated()
                marks["denoise_end"] = time.time()
                _free_kv_caches()  # references' KV cache is not needed for decode
                ctl = getattr(self, "_control", None)
                if ctl is not None:  # control skips are not needed for decode either
                    ctl[0].state.hints = []
                    ctl[0].state.contexts = []
                if getattr(self, "_on_denoise_end", None):
                    self._on_denoise_end()  # e.g. release the ControlNet before the VAE decode peak
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.reset_peak_memory_stats()
            return kw

        ctrl = getattr(self, "_control", None)
        if ctrl is not None:
            from services.stages import controlnet as cn

            controller, controls = ctrl
            controller.attach(self.pipe.transformer)
            ip = getattr(self, "_inpaint", None)
            if ip is not None:   # the ControlNet's inpaint inputs: keep-mask + the image with the area greyed out
                from PIL import ImageOps
                keep = ImageOps.invert(ip["mask"].convert("L"))
                grey = Image.new("RGB", ip["image"].size, (128, 128, 128))
                masked = Image.composite(grey, ip["image"].convert("RGB"), ip["mask"].convert("L"))
                controller.state.contexts = [(cn.build_context(self.pipe, im, out_wh[0], out_wh[1], keep_mask=keep,
                                                               masked_image=masked), sc, end) for im, sc, end in controls]
            else:
                controller.state.contexts = [(cn.build_context(self.pipe, im, out_wh[0], out_wh[1]), sc, end)
                                             for im, sc, end in controls]
            controller.state.progress = 0.0
        kwargs = dict(prompt=prompt, num_inference_steps=steps, true_cfg_scale=cfg,
                      generator=torch.Generator("cpu").manual_seed(seed),
                      width=out_wh[0], height=out_wh[1], output_resolution=ref_resolution,
                      use_kv_cache=(mode == "standard"), callback_on_step_end=on_step_end)
        if negative_prompt:
            kwargs["negative_prompt"] = negative_prompt
        if references:
            kwargs["image"] = references
        extra_run = {}
        ip = getattr(self, "_inpaint", None)
        if ip is not None:
            import torch.nn.functional as F
            w, h = out_wh
            gen = torch.Generator("cpu").manual_seed(seed)
            with torch.inference_mode():
                t = self.pipe.image_processor.preprocess(ip["image"].convert("RGBA"), width=w, height=h).unsqueeze(2)
                noise, x0 = self.pipe.prepare_latents([t], 1, self.pipe.transformer.config.in_channels, h, w,
                                                      torch.bfloat16, self.pipe._execution_device, gen)
                lat_h = 2 * (h // (self.pipe.vae_scale_factor * 2))
                lat_w = 2 * (w // (self.pipe.vae_scale_factor * 2))
                import numpy as np
                mk = torch.from_numpy(np.asarray(ip["mask"].convert("L"), dtype="float32") / 255.0)[None, None]
                mk = F.max_pool2d(F.interpolate(mk, size=(lat_h, lat_w), mode="area"), 3, 1, 1)   # a little margin
                m = mk.reshape(1, lat_h * lat_w, 1).to(device=noise.device, dtype=noise.dtype)
            blend = (m, x0.to(noise.dtype), noise)
            kwargs["latents"] = noise
        init = getattr(self, "_init", None)
        if init is not None:
            kwargs.update(self._img2img(init[0], init[1], out_wh, steps, seed))
            extra_run = {"steps_run": len(kwargs["sigmas"]), "start_sigma": kwargs.pop("_start_sigma")}

        orig_encode = self.pipe.encode_prompt

        def encode_and_mark(*a, **k):
            out = orig_encode(*a, **k)
            torch.cuda.synchronize()
            marks["encode_peak"] = max(marks.get("encode_peak", 0), torch.cuda.max_memory_allocated())
            marks["encode_end"] = time.time()
            torch.cuda.reset_peak_memory_stats()
            return out

        _live_caches.clear()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        self.pipe.encode_prompt = encode_and_mark
        try:
            with torch.inference_mode():
                img = self.pipe(**kwargs).images[0]
            torch.cuda.synchronize()
        finally:
            del self.pipe.encode_prompt  # drop the instance override, back to the class method
            _live_caches.clear()
            if ctrl is not None:
                controller.state.contexts, controller.state.hints = [], []
        t1 = time.time()
        return img, {
            **extra_run,
            "gpu_seconds": round(t1 - t0, 2),
            "encode_seconds": round(marks.get("encode_end", t0) - t0, 2),
            "denoise_seconds": round(marks.get("denoise_end", t1) - marks.get("encode_end", t0), 2),
            "decode_seconds": round(t1 - marks.get("denoise_end", t1), 2),
            "vram_peak_encode_gb": round(marks.get("encode_peak", 0) / GB, 2),
            "vram_peak_denoise_gb": round(marks.get("denoise_peak", 0) / GB, 2),
            "vram_peak_decode_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
            "vram_peak_gb": round(max(marks.get("encode_peak", 0), marks.get("denoise_peak", 0),
                                      torch.cuda.max_memory_allocated()) / GB, 2),
        }


def _load(variant: str, mm) -> Qwen21Engine:
    from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow, quantize_

    _install_kv_tracking()
    te, processor = mm.get(TE_NAME)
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
    # The text encoder is a separate managed model (TE_NAME); dropping the pipeline releases the
    # transformer and VAE, the only GPU-resident parts.
    engine.pipe = None


def specs() -> list[ModelSpec]:
    te = ModelSpec(
        name=TE_NAME,
        loader=_load_text_encoder,
        resident_gb=0.0,  # streamed: ~1.2GB transient during encode, counted in the job estimate
        ram_gb=config.QWEN21_TE_RAM_GB,
        ram_load_peak_gb=config.QWEN21_TE_RAM_LOAD_PEAK_GB,
        description="Qwen-Image-2.1 text encoder (Qwen3-VL fine-tune), bf16 pinned in CPU RAM, streamed",
    )
    return [te] + [
        ModelSpec(
            name=f"qwen21-{v}",
            loader=lambda mm, v=v: _load(v, mm),
            unloader=_unload,
            resident_gb=config.QWEN21_RESIDENT_GB,
            load_peak_gb=config.QWEN21_LOAD_PEAK_GB,
            requires=[TE_NAME],
            description=d,
        )
        for v, d in (
            ("turbo", "Qwen-Image-2.1-Turbo, 8 steps (~13s @1024²). Fast attempts during review."),
            ("base", "Qwen-Image-2.1, 40 steps (~61s @1024²). Final quality."),
        )
    ]
