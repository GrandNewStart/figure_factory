"""FLUX.2 [klein] 9B (4-step distilled) + RefControl pose LoRA: EXPERIMENTAL, for the pose bake-off (2026-12-02).

"apply pose from image 1 with reference from image 2": image 1 = DWPose skeleton, image 2 = the identity. Identity and
pose come from one edit pass instead of a ControlNet.

Memory (16 GB GPU, 30 GB RAM):
- Text encoder (Qwen3-8B) and transformer (9B) never sit on the GPU together: a batch first encodes every prompt with
  the text encoder (FP8 on GPU, ~9 GB), then the manager evicts it and loads the transformer (FP8 on GPU, ~9.5 GB).
- The transformer is read in bf16 into CPU RAM (~18 GB), the pose LoRA is merged into those weights, then it is moved
  to the GPU and quantized block by block (bf16 9B doesn't fit on the GPU at once). The manager evicts the Qwen-Image
  text encoder (pinned ~21.5 GB) first so the RAM floor holds.
"""
from __future__ import annotations

import logging
import time

import torch
from safetensors.torch import load_file

from common import config
from common.model_manager import ModelSpec

log = logging.getLogger("vf.flux2")
PATH = config.MODELS_DIR / "black-forest-labs__FLUX.2-klein-9B"
LORA_DIR = config.MODELS_DIR / "thedeoxen__refcontrol-FLUX.2-klein-9B-reference-pose-lora"
TE_NAME, DIT_NAME = "flux2-te", "flux2-dit"
LORA_SCALE = 0.9
TRIGGER = "apply pose from image 1 with reference from image 2"


def _fp8():
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow
    return Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())


def _load_te(mm):
    from diffusers import Flux2KleinPipeline
    from transformers import AutoTokenizer, Qwen3ForCausalLM, TorchAoConfig
    te = Qwen3ForCausalLM.from_pretrained(PATH / "text_encoder", dtype=torch.bfloat16, device_map="cuda",
                                          quantization_config=TorchAoConfig(quant_type=_fp8())).eval()
    tok = AutoTokenizer.from_pretrained(PATH / "tokenizer")
    return Flux2KleinPipeline.from_pretrained(PATH, text_encoder=te, tokenizer=tok, transformer=None, vae=None,
                                              torch_dtype=torch.bfloat16)


def _lora_files():
    return sorted(p for p in LORA_DIR.glob("*.safetensors"))


def _merge_lora(tf, path, scale: float) -> int:
    """Merge a LoRA into the bf16 transformer on the CPU (no peft). Keys are converted to diffusers names by the
    pipeline's own lora_state_dict (handles the ComfyUI/BFL layout)."""
    from diffusers import Flux2KleinPipeline
    sd = Flux2KleinPipeline.lora_state_dict(str(path))
    sd = sd[0] if isinstance(sd, tuple) else sd
    mods = dict(tf.named_modules())
    merged = 0
    for k, a in sd.items():
        if ".lora_A." not in k:
            continue
        name = k.split(".lora_A.")[0].removeprefix("transformer.")
        b = sd.get(k.replace(".lora_A.", ".lora_B."))
        m = mods.get(name)
        if b is None or m is None or not hasattr(m, "weight"):
            log.warning("LoRA key not matched: %s", name)
            continue
        alpha = sd.get(f"{k.split('.lora_A.')[0]}.alpha")
        r = a.shape[0]
        s = scale * (float(alpha) / r if alpha is not None else 1.0)
        with torch.no_grad():
            m.weight += (s * (b.float() @ a.float())).to(m.weight.dtype)
        merged += 1
    return merged


def _load_dit(mm):
    from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
    from torchao.quantization import quantize_
    t0 = time.time()
    tf = Flux2Transformer2DModel.from_pretrained(PATH / "transformer", torch_dtype=torch.bfloat16)
    files = _lora_files()
    n = _merge_lora(tf, files[0], LORA_SCALE) if files else 0
    log.info("flux2: transformer read in %.0fs, LoRA %s merged into %d layers", time.time() - t0,
             files[0].name if files else None, n)
    if files and n == 0:
        raise RuntimeError("pose LoRA matched no layers")
    blocks = [b for attr in ("transformer_blocks", "single_transformer_blocks") for b in getattr(tf, attr)]
    block_ids = {id(b) for b in blocks}
    for mod in tf.children():          # everything outside the block lists: small, bf16 on the GPU
        if not isinstance(mod, torch.nn.ModuleList):
            mod.to("cuda")
    for b in blocks:                   # blocks: to the GPU one at a time, FP8 right away
        b.to("cuda")
        quantize_(b, _fp8())
    assert all(id(b) in block_ids for b in blocks)
    for p in tf.parameters():
        if p.device.type != "cuda":
            p.data = p.data.to("cuda")
    pipe = Flux2KleinPipeline.from_pretrained(PATH, transformer=tf, text_encoder=None, tokenizer=None,
                                              torch_dtype=torch.bfloat16)
    pipe.vae.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _unload(pipe) -> None:
    for n in ("transformer", "text_encoder", "vae"):
        if getattr(pipe, n, None) is not None:
            setattr(pipe, n, None)


def specs() -> list[ModelSpec]:
    return [
        ModelSpec(name=TE_NAME, loader=_load_te, unloader=_unload, resident_gb=9.0, load_peak_gb=11.0,
                  ram_gb=0.0, ram_load_peak_gb=4.0,
                  description="EXPERIMENTAL FLUX.2 klein text encoder (Qwen3-8B), FP8 on GPU"),
        ModelSpec(name=DIT_NAME, loader=_load_dit, unloader=_unload, resident_gb=11.0, load_peak_gb=12.0,
                  ram_gb=0.0, ram_load_peak_gb=20.0,
                  description="EXPERIMENTAL FLUX.2 klein 9B (4 steps) + RefControl pose LoRA, FP8 on GPU"),
    ]


def run_batch(mm, items: list[dict], call_id: str) -> list[dict]:
    """items: {prompt, images: [PIL], width, height, seed, steps, guidance}. Encodes all prompts first, then
    generates all images, so each model loads once per batch."""
    t0 = time.time()
    with mm.use(TE_NAME, job=f"flux2-te:{call_id}", exclusive=True) as tp:
        embeds = []
        with torch.inference_mode():
            for it in items:
                pe, _ = tp.encode_prompt(prompt=it["prompt"], device="cuda")
                embeds.append(pe.to("cpu"))
    mm.evict(TE_NAME)
    t_enc = time.time() - t0
    out = []
    with mm.use(DIT_NAME, job=f"flux2:{call_id}", exclusive=True) as pipe:
        for it, pe in zip(items, embeds):
            torch.cuda.reset_peak_memory_stats()
            t1 = time.time()
            with torch.inference_mode():
                img = pipe(image=it["images"], prompt_embeds=pe.to("cuda"), width=it["width"], height=it["height"],
                           num_inference_steps=it.get("steps") or 4, guidance_scale=it.get("guidance") or 1.0,
                           generator=torch.Generator("cuda").manual_seed(it.get("seed") or 0)).images[0]
            out.append({"image": img, "seconds": round(time.time() - t1, 2),
                        "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)})
    log.info("[%s] flux2 batch of %d: encode %.0fs, total %.0fs", call_id, len(items), t_enc, time.time() - t0)
    return out
