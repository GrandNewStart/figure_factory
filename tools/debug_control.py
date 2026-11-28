import sys, torch
sys.path.insert(0, ".")
from PIL import Image
from services.stages import generate as g, controlnet as cn
te = g._load_text_encoder(None)
class MM:
    def get(self, n): return te
eng = g._load("turbo", MM())
ctrl = cn._load(None)
pipe = eng.pipe
skel = Image.open("logs/pose_test/ref_person_skel.png")
W, H = 896, 1152
ctx = cn.build_context(pipe, skel, W, H)
st = lambda t: f"shape {tuple(t.shape)} dtype {t.dtype} nan {torch.isnan(t).any().item()} absmax {t.float().abs().max().item():.3g} mean {t.float().abs().mean().item():.3g}"
print("ctx", st(ctx))
step = {"i": 0}
def blk_hook(name):
    def h(m, a, out):
        if step["i"] == 0:
            o = out
            print(f"  {name}: {st(o)}", flush=True)
    return h
hs = [pipe.transformer.transformer_blocks[i].register_forward_hook(blk_hook(f"base{i}")) for i in (0, 1, 2, 30, 31)]
orig_run = cn.ControlBlock.run
def run_dbg(self, c, x, skips, **kw):
    out = orig_run(self, c, x, skips, **kw)
    if step["i"] == 0:
        print(f"  ctrl{len(skips)-1}: c {st(out)} | skip {st(skips[-1])}", flush=True)
    return out
cn.ControlBlock.run = run_dbg
def cb(p, i, t, kw):
    step["i"] = i + 1
    return kw
ctrl.attach(pipe.transformer)
ctrl.state.context, ctrl.state.scale = ctx, 1.0
with torch.inference_mode():
    lat = pipe(prompt="a woman standing with arms crossed, plain background", width=W, height=H, num_inference_steps=2,
               use_kv_cache=False, output_type="latent", callback_on_step_end=cb).images
print("latents", st(lat))
print("DEBUG_DONE")
