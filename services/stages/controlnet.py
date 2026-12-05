"""Qwen-Image-2.1-Fun-ControlNet-Union (VACE-style), attached to the diffusers transformer with hooks.

The checkpoint (alibaba-pai, trained with VideoX-Fun) holds `control_img_in` (129 -> 4096) and 16 control
blocks that run in parallel with the base blocks and add a skip after every 2nd base block
(layers 0, 2, ..., 30). VideoX-Fun forks the transformer; here the diffusers blocks are identical, so
instead of a fork:

- a forward-pre-hook on base block 0 runs the control chain on exactly the inputs block 0 receives
  (same joint stream, modulation, rotary embedding, block-causal segments), and
- forward hooks on the even base blocks add `hint * scale` to their output.

Difference from VideoX-Fun: their control pipeline is text-to-image only (no reference images). Here
reference images may be present, so the control features are scattered onto the TARGET image tokens
only (the tail of the joint sequence); reference and text positions get zeros. KV caching is off
while control is active (VideoX-Fun does the same), so control jobs run in `no_kv_cache` mode.

Control input (129 ch per latent token): VAE latents of the control image (64) + inpaint keep-mask (1,
all 0 = regenerate everything) + masked-image latents (64, zeros). Pure pose/depth control, no inpaint.
"""
from __future__ import annotations

import logging
import time
import weakref
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock
from PIL import Image

from common import config
from common.model_manager import ModelSpec

log = logging.getLogger("ff.control")
NAME = "qwen21-control"
CONTROL_LAYERS = list(range(0, 32, 2))
CKPT = "alibaba-pai__Qwen-Image-2.1-Fun-Controlnet-Union/Qwen-Image-2.1-Fun-Controlnet-Union.safetensors"


class ControlBlock(QwenImage21TransformerBlock):
    def __init__(self, dim, heads, head_dim, mlp_ratio, eps, first: bool):
        super().__init__(dim, heads, head_dim, mlp_ratio, eps)
        self.first = first
        if first:
            self.before_proj = nn.Linear(dim, dim)
        self.after_proj = nn.Linear(dim, dim)

    def run(self, c, x, skips: list, **kw):
        if self.first:
            c = self.before_proj(c) + x
        c = super().forward(c, **kw)
        skips.append(self.after_proj(c))
        return c


class ControlNet(nn.Module):
    def __init__(self, dim=4096, heads=32, head_dim=128, mlp_ratio=3, eps=1e-6, in_dim=129):
        super().__init__()
        self.control_img_in = nn.Linear(in_dim, dim)
        self.control_blocks = nn.ModuleList(
            [ControlBlock(dim, heads, head_dim, mlp_ratio, eps, first=(i == 0)) for i in range(len(CONTROL_LAYERS))])


@dataclass
class ControlState:
    """Per-job control input, set by the engine around one pipeline call.
    contexts: [(control context (B, target_tokens, 129), scale)], e.g. an OpenPose skeleton and a depth map.
    Each runs its own pass through the 16 control blocks; the skips are summed (weighted) into `hints`."""
    contexts: list = field(default_factory=list)   # [(context, scale, end_fraction)]
    hints: list = field(default_factory=list)
    progress: float = 0.0                          # fraction of denoising steps done (set by the engine)

    @property
    def active(self) -> bool:
        return bool(self.contexts)


class Controller:
    """Owns the control weights and the hooks on one transformer."""

    def __init__(self, net: ControlNet):
        self.net = net
        self.state = ControlState()
        self._handles: list = []
        self._attached_to = None

    def attach(self, transformer) -> None:
        # Weak reference only: a strong one kept an evicted engine's transformer (6.6GB) alive on the GPU.
        if self._attached_to is not None and self._attached_to() is transformer:
            return
        self.detach()
        blocks = transformer.transformer_blocks
        self._handles.append(blocks[0].register_forward_pre_hook(self._pre_block0, with_kwargs=True))
        for j, layer in enumerate(CONTROL_LAYERS):
            self._handles.append(blocks[layer].register_forward_hook(self._make_add(j)))
        self._attached_to = weakref.ref(transformer)

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles, self._attached_to = [], None

    def _pre_block0(self, module, args, kwargs):
        st = self.state
        if not st.active:
            return None
        x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        if kwargs.get("kv_cache_mode") is not None:
            raise RuntimeError("ControlNet requires use_kv_cache=False")
        block_kw = {k: kwargs.get(k) for k in ("modulation", "rotary_emb", "attention_mask", "target_token_mask",
                                              "segments", "key_valid")}
        total = None
        for context, scale, end in st.contexts:  # passes run one after another; only the running sum is kept
            if st.progress >= end:                # e.g. depth guides the layout in the first steps only
                continue
            ctx = context.to(device=x.device, dtype=x.dtype)
            if ctx.shape[0] != x.shape[0]:
                ctx = ctx.expand(x.shape[0], -1, -1)
            t = ctx.shape[1]
            c = torch.zeros_like(x)
            c[:, -t:] = self.net.control_img_in(ctx)  # target image tokens are the tail of the joint sequence
            skips: list = []
            for blk in self.net.control_blocks:
                c = blk.run(c, x, skips, **block_kw)
            del c
            if total is None:
                total = [s.mul_(scale) for s in skips]
            else:
                for acc, s in zip(total, skips):
                    acc.add_(s, alpha=scale)
            del skips
        st.hints = total or []
        return None

    def _make_add(self, j: int):
        def hook(module, args, output):
            st = self.state
            if not st.active or not st.hints:
                return output
            return output + st.hints[j]  # scales were applied when the passes were summed
        return hook


def build_context(pipe, control_image: Image.Image | None, width: int, height: int,
                  keep_mask: Image.Image | None = None, masked_image: Image.Image | None = None) -> torch.Tensor:
    """129-channel control conditioning, packed per target latent token: control latents (64) + keep-mask (1) +
    masked-image latents (64). Pure control (pose/depth): keep-mask 0 and masked latents 0. Inpainting:
    keep_mask (L, 255 = keep) and masked_image (the image with the area to regenerate greyed out); control_image may
    then be None (zeros)."""
    import torch.nn.functional as F

    device = pipe.vae.device
    dtype = torch.bfloat16
    lat_h = 2 * (height // (pipe.vae_scale_factor * 2))
    lat_w = 2 * (width // (pipe.vae_scale_factor * 2))

    def encode(im: Image.Image) -> torch.Tensor:
        t = pipe.image_processor.preprocess(im.convert("RGB"), height=height, width=width)
        t = torch.cat([t, torch.ones_like(t[:, :1])], dim=1)  # the 2.1 VAE reads RGBA
        with torch.inference_mode():
            return pipe._encode_vae_image(t.unsqueeze(2).to(device=device, dtype=dtype), generator=None)

    masked = encode(masked_image) if masked_image is not None else None
    ctrl = encode(control_image) if control_image is not None else torch.zeros_like(masked)
    if keep_mask is not None:
        m = torch.from_numpy(__import__("numpy").asarray(keep_mask.convert("L"), dtype="float32") / 255.0)
        m = F.interpolate(m[None, None], size=(lat_h, lat_w), mode="area")[:, :, None].to(device=device, dtype=dtype)
    else:
        m = torch.zeros(1, 1, 1, lat_h, lat_w, device=device, dtype=dtype)       # 1 - ones(regenerate all)
    inpaint = masked if masked is not None else torch.zeros_like(ctrl)
    ctx = torch.cat([ctrl, m, inpaint], dim=1)                                  # (1, 129, 1, lat_h, lat_w)
    return pipe._pack_latents(ctx, 1, ctx.shape[1], lat_h, lat_w).to(dtype)


def _load(mm) -> Controller:
    """Block-by-block: each block's bf16 weights go straight from the file to the GPU and are quantized
    before the next block loads, so the load peak is ~3.6GB (FP8 so far) + one bf16 block, not the
    whole 7GB bf16 checkpoint (which didn't fit next to the engine within the 14.5GB budget)."""
    from safetensors import safe_open
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow, quantize_

    t0 = time.time()
    with torch.device("meta"):
        net = ControlNet()
    fp8 = Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
    # FP8 like the base transformer, except two layers that stay bf16:
    # - control_img_in (K=129, not FP8-friendly), and
    # - before_proj: its input is the control stream, which is exactly zero on every text/reference token.
    #   Per-row dynamic FP8 then gets a zero scale for those rows -> 0/0 -> NaN (seen 2026-11-28).
    keep_bf16 = lambda m, fqn: isinstance(m, nn.Linear) and "before_proj" not in fqn
    with safe_open(str(config.MODELS_DIR / CKPT), framework="pt", device="cuda") as f:
        keys = list(f.keys())
        groups = [("control_img_in.", net.control_img_in)] + [
            (f"control_blocks.{i}.", blk) for i, blk in enumerate(net.control_blocks)]
        for prefix, module in groups:
            sd = {k[len(prefix):]: f.get_tensor(k).to(torch.bfloat16) for k in keys if k.startswith(prefix)}
            module.load_state_dict(sd, assign=True, strict=True)
            del sd
            if prefix != "control_img_in.":
                quantize_(module, fp8, filter_fn=keep_bf16)
            torch.cuda.empty_cache()
    net.eval()
    torch.cuda.empty_cache()
    log.info("ControlNet loaded in %.1fs, VRAM %.2fGB", time.time() - t0, torch.cuda.memory_allocated() / 1024**3)
    return Controller(net)


def _unload(ctrl: Controller) -> None:
    ctrl.detach()
    ctrl.net = None


def specs() -> list[ModelSpec]:
    return [ModelSpec(name=NAME, loader=_load, unloader=_unload, resident_gb=config.CONTROL_RESIDENT_GB,
                      load_peak_gb=config.CONTROL_LOAD_PEAK_GB, ram_gb=0.0, ram_load_peak_gb=0.5,
                      description="Qwen-Image-2.1 Fun ControlNet-Union (pose/depth/canny/...), FP8, hooked into "
                                  "the active engine")]
