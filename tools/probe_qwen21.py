"""VRAM/RAM/speed probe for Qwen-Image-2.1 on a 16GB GPU.

Text encoder stays in CPU RAM (bf16) and is streamed to the GPU with diffusers group offloading.
Transformer is tested in bf16 and in FP8 (torchao). Prompt embeddings are computed first, so the
text encoder's activations never coexist with the transformer's.

Usage: python tools/probe_qwen21.py --model turbo|base --tf bf16|fp8w|fp8dq [--size 1024] [--rgba]
"""
import argparse, gc, json, os, time
from pathlib import Path

import psutil
import torch
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
from diffusers.hooks import apply_group_offloading

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"turbo": ROOT / "models/Qwen__Qwen-Image-2.1-Turbo", "base": ROOT / "models/Qwen__Qwen-Image-2.1"}
OUT = ROOT / "logs/probe"
GB = 1024**3


def mem(tag, stats):
    torch.cuda.synchronize()
    s = {
        "vram_alloc_gb": round(torch.cuda.memory_allocated() / GB, 2),
        "vram_peak_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
        "vram_reserved_peak_gb": round(torch.cuda.max_memory_reserved() / GB, 2),
        "ram_rss_gb": round(psutil.Process().memory_info().rss / GB, 2),
        "ram_avail_gb": round(psutil.virtual_memory().available / GB, 2),
    }
    stats[tag] = s
    print(f"[{tag}] {s}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="turbo", choices=MODELS)
    ap.add_argument("--tf", default="bf16", choices=["bf16", "fp8w", "fp8dq"])
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--rgba", action="store_true")
    ap.add_argument("--vae-tiling", action="store_true")
    ap.add_argument("--tile", type=int, default=512, help="VAE tile size (stride = 3/4 of it)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    path = MODELS[a.model]
    steps = a.steps or (8 if a.model == "turbo" else 40)
    stats, t = {"args": vars(a)}, {}
    OUT.mkdir(parents=True, exist_ok=True)

    # 1) Transformer first, straight to GPU (avoids holding it and the text encoder in RAM at once).
    t0 = time.time()
    tf = QwenImage21Transformer2DModel.from_pretrained(path / "transformer", torch_dtype=torch.bfloat16)
    if a.tf != "bf16":
        from torchao.quantization import quantize_
        if a.tf == "fp8w":
            from torchao.quantization import Float8WeightOnlyConfig as C
            cfg = C()
        else:
            from torchao.quantization import Float8DynamicActivationFloat8WeightConfig as C, PerRow
            cfg = C(granularity=PerRow())
        tf.to("cuda")
        quantize_(tf, cfg)
    tf.to("cuda")
    gc.collect(); torch.cuda.empty_cache()
    t["load_transformer_s"] = round(time.time() - t0, 1)
    mem("after_transformer_load", stats)

    # 2) Rest of the pipeline; text encoder stays on CPU, streamed per layer.
    t0 = time.time()
    pipe = QwenImage21Pipeline.from_pretrained(path, transformer=tf, torch_dtype=torch.bfloat16)
    pipe.vae.to("cuda")
    if a.vae_tiling:
        pipe.vae.enable_tiling(a.tile, a.tile, a.tile * 3 // 4, a.tile * 3 // 4)
    apply_group_offloading(pipe.text_encoder, onload_device=torch.device("cuda"),
                           offload_type="leaf_level", use_stream=True)
    t["load_rest_s"] = round(time.time() - t0, 1)
    mem("after_pipeline_load", stats)

    prompt = ("A full-body photo of a young woman with short silver hair, wearing a red bomber jacket, "
              "white t-shirt, black jeans and sneakers, standing in a relaxed contrapposto pose, "
              "plain light-grey studio background, soft key light, 50mm lens")
    if a.rgba:
        prompt = ("This is an RGBA image with transparency. " + prompt.replace(
            "plain light-grey studio background", "isolated subject") +
            ". The image has alpha channel and the background is transparent.")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.inference_mode():
        pe, pm, ipm = pipe.encode_prompt(prompt=prompt, device=torch.device("cuda"))
    torch.cuda.synchronize()
    t["encode_s"] = round(time.time() - t0, 1)
    mem("after_encode", stats)

    for run in range(2):  # run 0 includes warmup / kernel selection
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.inference_mode():
            img = pipe(prompt_embeds=pe, prompt_embeds_mask=pm, width=a.size, height=a.size,
                       num_inference_steps=steps,
                       generator=torch.Generator("cpu").manual_seed(a.seed + run)).images[0]
        torch.cuda.synchronize()
        t[f"generate_run{run}_s"] = round(time.time() - t0, 1)
        mem(f"after_generate_run{run}", stats)
        name = f"{a.model}_{a.tf}_{a.size}{'_rgba' if a.rgba else ''}{f'_tiled{a.tile}' if a.vae_tiling else ''}_run{run}.png"
        img.save(OUT / name)
        print("saved", OUT / name, img.mode, img.size, flush=True)

    stats["timing"] = t
    (OUT / f"{a.model}_{a.tf}_{a.size}{'_rgba' if a.rgba else ''}{f'_tiled{a.tile}' if a.vae_tiling else ''}.json").write_text(json.dumps(stats, indent=2))
    print("RESULT", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
