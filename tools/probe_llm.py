"""Probe the local planner LLM (Qwen3.5-9B): load cost (RAM/VRAM/time), speed, JSON quality.

Run under the RAM watchdog:
    .venv/bin/python -m tools.probe_llm --quant fp8 & tools/ram_watchdog.sh $!
"""
import argparse
import json
import sys
import time
from pathlib import Path

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

GB = 1024**3
PLAN_SCHEMA = {
    "title": "short title", "style": "visual style", "character_description": "face, hair, body, outfit",
    "identity_prompt": "full body, front view, neutral standing pose, plain light-grey studio background",
    "pose_description": "target pose in concrete body terms",
    "generation_prompt": "prompt that refers to 'the person in the reference image', describes the pose, "
                         "keeps identity/outfit, plain light-grey studio background",
    "notes": "assumptions",
}
SYSTEM = ("You plan image-generation requests: one character in a requested pose on a plain background. "
          "Separate WHO the character is from the POSE. Reply with one JSON object with exactly these keys: "
          + json.dumps(PLAN_SCHEMA) + ". Plain descriptive English, no markdown.")
USER = ("a young woman with short silver hair wearing a red bomber jacket, white t-shirt, black jeans and white "
        "sneakers, jumping with both arms raised")


def mark(tag, t0=None):
    vm = psutil.virtual_memory()
    s = (f"[{tag}] rss {psutil.Process().memory_info().rss / GB:.1f}GB  avail {vm.available / GB:.1f}GB  "
         f"vram {torch.cuda.memory_allocated() / GB:.2f}GB (peak {torch.cuda.max_memory_allocated() / GB:.2f})")
    if t0:
        s += f"  {time.time() - t0:.1f}s"
    print(s, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="fp8", choices=["fp8", "bf16", "nf4"])
    ap.add_argument("--image", default=None, help="optional image to describe")
    a = ap.parse_args()
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    path = config.MODELS_DIR / "Qwen__Qwen3.5-9B"
    kw = dict(dtype=torch.bfloat16, device_map="cuda")
    if a.quant == "fp8":
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow
        from transformers import TorchAoConfig
        kw["quantization_config"] = TorchAoConfig(quant_type=Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()))
    elif a.quant == "nf4":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                        bnb_4bit_compute_dtype=torch.bfloat16)
    mark("start")
    t0 = time.time()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(path, **kw).eval()
    proc = AutoProcessor.from_pretrained(path)
    mark(f"loaded {a.quant}", t0)

    for think in (False, True):
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "text", "text": USER}]}]
        inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                          return_tensors="pt", enable_thinking=think).to("cuda")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=4096 if think else 1024, do_sample=False)
        n = out.shape[1] - inputs["input_ids"].shape[1]
        dt = time.time() - t0
        text = proc.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        mark(f"generate think={think} {n} tokens, {n / dt:.1f} tok/s", t0)
        print("-----\n" + text[-2500:] + "\n-----", flush=True)

    if a.image:
        from PIL import Image
        img = Image.open(a.image).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": "Describe this person's appearance and "
                                              "outfit in two sentences for an image-generation prompt."}]}]
        inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                          return_tensors="pt", enable_thinking=False).to("cuda")
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=300, do_sample=False)
        mark("vision", t0)
        print(proc.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True), flush=True)
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
