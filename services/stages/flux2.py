"""FLUX.2 [klein] 9B (4-step distilled), selectable per call next to Qwen-Image (owner request 2026-12-03).

Used through `Flux2Engine.generate(...)`, which takes the same arguments as the Qwen engine's `generate`, so
/generate, /refine and /inpaint (edit method) can run on it unchanged:
- no references, no skeleton  -> text-to-image
- references                  -> multi-reference edit (image 1, image 2, ...)
- a skeleton (`control_image`) -> RefControl pose LoRA switched on: "apply pose from image 1 with reference from
  image 2", image 1 = the skeleton, then the references.
Not supported (refused before running): native RGBA, image-to-image (init_image), ControlNet masked inpainting.
Ignored: extra controls (normal / depth maps), ref_resolution (references are capped at 1 MP by the pipeline).

Memory (16 GB GPU, 30 GB RAM):
- Transformer: read in bf16 into CPU RAM (~18 GB), moved to the GPU and quantized to FP8 block by block (~9.5 GB).
- Pose LoRA: kept separate (A/B matrices on the GPU, ~0.2 GB) and added in forward hooks only while switched on.
- Text encoder (Qwen3-8B): bf16 in CPU RAM (~16 GB), streamed to the GPU layer by layer (accelerate cpu_offload), so
  it never competes with the transformer for VRAM. The transformer must load first (its 18 GB bf16 read needs the
  RAM): `use()` unloads the text encoder when the transformer isn't loaded.
"""
from __future__ import annotations

import contextlib
import logging
import time

import torch
import torch.nn.functional as F

from common import config
from common.model_manager import ModelSpec

log = logging.getLogger("ff.flux2")
PATH = config.MODELS_DIR / "black-forest-labs__FLUX.2-klein-9B"
LORA_DIR = config.MODELS_DIR / "thedeoxen__refcontrol-FLUX.2-klein-9B-reference-pose-lora"
TE_NAME, DIT_NAME = "flux2-te", "flux2-dit"
LORA_SCALE = 0.9
TRIGGER = "apply pose from image 1 with reference from image 2"
DEFAULT_STEPS = 4
PEAK_GB = 12.6   # measured at 896x1152 with skeleton + one reference (2026-12-02)


class Unsupported(ValueError):
    pass


def _fp8():
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow
    return Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())


# ---- text encoder: bf16 in RAM, streamed ---------------------------------------------------------------------
def _load_te(mm):
    from accelerate import cpu_offload
    from diffusers import Flux2KleinPipeline
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    te = Qwen3ForCausalLM.from_pretrained(PATH / "text_encoder", dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    cpu_offload(te, execution_device=torch.device("cuda"))
    tok = AutoTokenizer.from_pretrained(PATH / "tokenizer")
    return Flux2KleinPipeline.from_pretrained(PATH, text_encoder=te, tokenizer=tok, transformer=None, vae=None,
                                              torch_dtype=torch.bfloat16)


# ---- transformer + switchable pose LoRA ------------------------------------------------------------------------
class _Lora:
    """RefControl pose LoRA as forward hooks (no peft): out += s * B(A(x)) while `on`."""

    def __init__(self):
        self.on = False
        self.layers = 0

    def attach(self, tf, path, scale: float) -> None:
        from diffusers import Flux2KleinPipeline
        sd = Flux2KleinPipeline.lora_state_dict(str(path))
        sd = sd[0] if isinstance(sd, tuple) else sd
        mods = dict(tf.named_modules())
        for k, a in sd.items():
            if ".lora_A." not in k:
                continue
            stem = k.split(".lora_A.")[0]
            b, m = sd.get(k.replace(".lora_A.", ".lora_B.")), mods.get(stem.removeprefix("transformer."))
            if b is None or m is None:
                log.warning("LoRA key not matched: %s", stem)
                continue
            alpha = sd.get(f"{stem}.alpha")
            s = scale * (float(alpha) / a.shape[0] if alpha is not None else 1.0)
            A, B = a.to("cuda", torch.bfloat16), b.to("cuda", torch.bfloat16)

            def hook(mod, inp, out, A=A, B=B, s=s):
                if not self.on:
                    return out
                x = inp[0]
                return out + (s * F.linear(F.linear(x.to(A.dtype), A), B)).to(out.dtype)

            m.register_forward_hook(hook)
            self.layers += 1


def _load_dit(mm):
    from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
    from torchao.quantization import quantize_
    t0 = time.time()
    tf = Flux2Transformer2DModel.from_pretrained(PATH / "transformer", torch_dtype=torch.bfloat16)
    blocks = [b for attr in ("transformer_blocks", "single_transformer_blocks") for b in getattr(tf, attr)]
    for mod in tf.children():          # everything outside the block lists: small, bf16 on the GPU
        if not isinstance(mod, torch.nn.ModuleList):
            mod.to("cuda")
    for b in blocks:                   # blocks: to the GPU one at a time, FP8 right away
        b.to("cuda")
        quantize_(b, _fp8())
    for p in tf.parameters():
        if p.device.type != "cuda":
            p.data = p.data.to("cuda")
    lora = _Lora()
    files = sorted(LORA_DIR.glob("*.safetensors"))
    if files:
        lora.attach(tf, files[0], LORA_SCALE)
    pipe = Flux2KleinPipeline.from_pretrained(PATH, transformer=tf, text_encoder=None, tokenizer=None,
                                              torch_dtype=torch.bfloat16)
    pipe.vae.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    log.info("flux2: transformer ready in %.0fs, pose LoRA on %d layers", time.time() - t0, lora.layers)
    return {"pipe": pipe, "lora": lora}


def _unload(obj) -> None:
    pipe = obj["pipe"] if isinstance(obj, dict) else obj
    for n in ("transformer", "text_encoder", "vae"):
        if getattr(pipe, n, None) is not None:
            setattr(pipe, n, None)


def specs() -> list[ModelSpec]:
    return [
        ModelSpec(name=TE_NAME, loader=_load_te, unloader=_unload, resident_gb=0.0, ram_gb=16.5, ram_load_peak_gb=1.5,
                  description="FLUX.2 klein text encoder (Qwen3-8B), bf16 in CPU RAM, streamed per layer"),
        ModelSpec(name=DIT_NAME, loader=_load_dit, unloader=_unload, resident_gb=10.0, load_peak_gb=12.0,
                  ram_gb=0.0, ram_load_peak_gb=20.0,
                  description="FLUX.2 klein 9B (4 steps), FP8 on GPU, + switchable RefControl pose LoRA"),
    ]


class Flux2Engine:
    def __init__(self, dit: dict, te_pipe):
        self.pipe, self.lora, self.te = dit["pipe"], dit["lora"], te_pipe
        self.variant = "flux2"

    def generate(self, *, prompt: str, references=(), width: int | None = None, height: int | None = None,
                 steps: int | None = None, seed: int | None = None, control_image=None, rgba: bool = False,
                 init_image=None, inpaint: dict | None = None, extra_controls=None, on_denoise_end=None, **_ignored):
        if rgba:
            raise Unsupported("FLUX.2 can't generate RGBA; use Qwen-Image for native RGBA")
        if init_image is not None:
            raise Unsupported("FLUX.2 has no image-to-image mode here; use Qwen-Image")
        if inpaint is not None:
            raise Unsupported("masked generation ('regenerate the area from scratch') needs Qwen-Image's ControlNet")
        pose = control_image is not None
        images = ([control_image] if pose else []) + list(references or [])
        if pose and not references:
            raise Unsupported("the pose LoRA needs an identity reference next to the skeleton")
        text = f"{TRIGGER}. {prompt}" if pose else prompt
        w, h = (int(round((v or 1024) / 16)) * 16 for v in (width, height))
        seed = seed if seed is not None else int(torch.randint(0, 2**31 - 1, (1,)))
        t0 = time.time()
        with torch.inference_mode():
            pe, _ = self.te.encode_prompt(prompt=text, device="cuda")
        t_enc = time.time() - t0
        self.lora.on = pose
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        try:
            with torch.inference_mode():
                img = self.pipe(image=[im.convert("RGB") for im in images] or None, prompt_embeds=pe, width=w, height=h,
                                num_inference_steps=steps or DEFAULT_STEPS, guidance_scale=1.0,
                                generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        finally:
            self.lora.on = False
            # give the cached activations back: the next model in the same step (e.g. DWPose checking a turnaround
            # view, ONNX Runtime with its own allocator) failed to start with this memory still reserved (2026-12-03)
            torch.cuda.empty_cache()
        ignored = [k for k, v in (("extra_controls", extra_controls),) if v]
        meta = {"model": "FLUX.2 klein 9B" + (" + RefControl pose LoRA" if pose else ""), "seed": seed,
                "steps": steps or DEFAULT_STEPS, "width": w, "height": h, "references": len(references or []),
                "pose_lora": pose, "prompt_sent": text, "ignored": ignored or None,
                "encode_seconds": round(t_enc, 2), "gpu_seconds": round(time.time() - t1 + t_enc, 2),
                "vram_mode": "flux2", "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                "vram_estimate": {"peak_gb": PEAK_GB}}
        if on_denoise_end:   # the caller frees a ControlNet here; FLUX used none, but keep the contract
            with contextlib.suppress(Exception):
                on_denoise_end()
        return img, meta


@contextlib.contextmanager
def use(mm, job: str):
    """Hold the GPU with FLUX.2 loaded. The transformer loads before the text encoder (see the module notes)."""
    with mm.gpu_lock:
        if DIT_NAME not in mm.loaded and TE_NAME in mm.loaded:
            mm.evict(TE_NAME)
        with mm.use([DIT_NAME, TE_NAME], job=job, exclusive=True) as (dit, te):
            yield Flux2Engine(dit, te)


def run_batch(mm, items: list[dict], call_id: str) -> list[dict]:
    """The bake-off endpoint: items {prompt, images: [PIL], width, height, seed, steps}. images[0] = skeleton."""
    out = []
    with use(mm, f"flux2-batch:{call_id}") as eng:
        for it in items:
            img, meta = eng.generate(prompt=it["prompt"].removeprefix(TRIGGER).lstrip(". "), references=it["images"][1:],
                                     control_image=it["images"][0], width=it["width"], height=it["height"],
                                     seed=it.get("seed") or 0, steps=it.get("steps"))
            out.append({"image": img, "seconds": meta["gpu_seconds"], "vram_peak_gb": meta["vram_peak_gb"]})
    return out
