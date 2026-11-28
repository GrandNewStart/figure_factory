"""Does FP8 quantization of the vision tower break image understanding? Compare fp8-all vs fp8 with visual kept bf16."""
import sys, time, torch, gc
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, TorchAoConfig
from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow
P = "models/Qwen__Qwen3.5-9B"
proc = AutoProcessor.from_pretrained(P)
img = Image.open("logs/probe/ref_person.png").convert("RGB")
msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe this person (gender, hair, clothing, pose, art style) in two sentences."}]}]
inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False)
for label, skip in (("fp8 except visual", ["visual"]), ("fp8 all", None)):
    q = TorchAoConfig(quant_type=Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()), modules_to_not_convert=skip)
    m = Qwen3_5ForConditionalGeneration.from_pretrained(P, dtype=torch.bfloat16, device_map="cuda", quantization_config=q).eval()
    if label.startswith("fp8 except"):
        print("visual module path:", [n for n, _ in m.named_children()], [n for n, _ in m.model.named_children()])
    x = inputs.to("cuda")
    t0 = time.time()
    with torch.inference_mode():
        out = m.generate(**x, max_new_tokens=120, do_sample=False)
    print(f"== {label} ({time.time()-t0:.1f}s, vram {torch.cuda.memory_allocated()/2**30:.2f}GB):", proc.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True), flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
print("VIS_DONE")
