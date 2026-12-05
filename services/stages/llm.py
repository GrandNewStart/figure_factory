"""Local planner LLM (Qwen3.5-9B, vision-language), loaded on demand and evicted for image work.

Stateless chat endpoint: the Mac-side agent sends the full conversation (system + user turns,
optionally with base64 images) and gets the reply text back. Prompts and JSON validation live on
the Mac (ff/agent.py); the workstation only runs the model.

FP8 weights (torchao, quantized while loading straight to the GPU) keep VRAM at ~10GB, so the
ModelManager evicts the Qwen-Image engine (7.3GB) first; the next /generate reloads it.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import torch
from PIL import Image

from common import config
from common.model_manager import ModelSpec

log = logging.getLogger("ff.llm")
NAME = "qwen35-9b"


@dataclass
class LLM:
    model: object
    processor: object

    def chat(self, messages: list[dict], *, max_new_tokens: int, temperature: float,
             thinking: bool) -> dict:
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            enable_thinking=thinking).to("cuda")
        gen = dict(max_new_tokens=max_new_tokens)
        if temperature > 0:
            gen.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen.update(do_sample=False)
        n_in = inputs["input_ids"].shape[1]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen)
        dt = time.time() - t0
        new = out[0, n_in:]
        raw = self.processor.decode(new, skip_special_tokens=True)
        reasoning, text = "", raw
        if "</think>" in raw:  # thinking mode: split the reasoning from the answer
            reasoning, text = raw.split("</think>", 1)
            reasoning = reasoning.replace("<think>", "").strip()
        return {
            "text": text.strip(),
            "reasoning": reasoning or None,
            "finish": "length" if len(new) >= max_new_tokens else "stop",
            "usage": {"input_tokens": n_in, "output_tokens": int(len(new))},
            "seconds": round(dt, 2),
            "tokens_per_s": round(len(new) / dt, 1) if dt else None,
            "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            "model": "Qwen3.5-9B (fp8)",
        }


def to_hf_messages(messages: list[dict], decode_image) -> list[dict]:
    """API message format -> processor chat format. Content is a string or a list of
    {type: text, text} / {type: image, image_b64}."""
    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        parts = []
        for c in content:
            if c["type"] == "text":
                parts.append({"type": "text", "text": c["text"]})
            elif c["type"] == "image":
                img: Image.Image = decode_image(c["image_b64"]).convert("RGB")
                img.thumbnail((config.LLM_MAX_IMAGE_SIDE, config.LLM_MAX_IMAGE_SIDE))
                parts.append({"type": "image", "image": img})
        out.append({"role": m["role"], "content": parts})
    return out


def _load(mm) -> LLM:
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, TorchAoConfig

    path = config.LLM_PATH
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, device_map="cuda",
        quantization_config=TorchAoConfig(quant_type=Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())),
    ).eval()
    return LLM(model, AutoProcessor.from_pretrained(path))


def _unload(llm: LLM) -> None:
    llm.model = None


def specs() -> list[ModelSpec]:
    return [ModelSpec(
        name=NAME, loader=_load, unloader=_unload,
        resident_gb=config.LLM_RESIDENT_GB, load_peak_gb=config.LLM_LOAD_PEAK_GB,
        ram_gb=0.0, ram_load_peak_gb=config.LLM_RAM_LOAD_PEAK_GB,
        description="Qwen3.5-9B (vision-language), FP8 on GPU. Local planner/agent; evicts image engines.",
    )]
