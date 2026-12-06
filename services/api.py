"""figure_factory GPU service (workstation side).

Stateless: every request carries its own inputs (prompt, params, base64 images) and gets its
outputs back in the response. Nothing request-specific is written to disk; the only state kept
between calls is cached model weights in RAM/VRAM.

Run:  .venv/bin/python -m services.api        (binds to the Tailscale IP, see common/config.py)
"""
from __future__ import annotations

import hmac
import logging
import time
import uuid
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from common import config, gpu
from common.imageio import b64_to_image, image_to_b64_png
from common.model_manager import InsufficientMemory, ModelManager
from services.stages import generate as gen_stage
from services.stages import controlnet as cn_stage
from services.stages import identity as identity_stage
from services.stages import llm as llm_stage
from services.stages import matte as matte_stage
from services.stages import pose as pose_stage
from services.stages import refine as refine_stage
from services.stages import flux2 as flux2_stage

config.LOGS_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(config.LOGS_DIR / "api.log")],
)
log = logging.getLogger("ff.api")

STARTED = time.time()
mm = ModelManager(config.VRAM_BUDGET_GB, config.RAM_FLOOR_GB)
for spec in gen_stage.specs() + cn_stage.specs() + pose_stage.specs() + matte_stage.specs() + llm_stage.specs():
    mm.register(spec)
if flux2_stage.PATH.exists():   # EXPERIMENTAL (pose bake-off, 2026-12-02): only when the weights are downloaded
    for spec in flux2_stage.specs():
        mm.register(spec)

app = FastAPI(title="figure_factory GPU service", version="0.1.0")


def _token_ok(request: Request) -> bool | None:
    """None = no token sent; else whether it matches FF_API_TOKEN."""
    auth = request.headers.get("authorization", "")
    if not auth:
        return None
    sent = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    return bool(config.API_TOKEN) and hmac.compare_digest(sent.encode(), config.API_TOKEN.encode())


@app.middleware("http")
async def require_token(request: Request, call_next):
    """With FF_API_TOKEN set, everything but /health needs the token (/health tells a console whether its token fits)."""
    if config.API_TOKEN and request.url.path != "/health" and _token_ok(request) is not True:
        return JSONResponse({"detail": "missing or wrong FF_API_TOKEN"}, status_code=401)
    return await call_next(request)


# ---- schemas -------------------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    negative_prompt: str | None = None
    model: Literal["turbo", "base", "flux2"] = "turbo"
    references: list[str] = Field(default_factory=list, max_length=10,
                                  description="base64 PNG/JPEG reference images (identity, outfit, etc.)")
    width: int | None = Field(None, ge=256, le=config.MAX_SIDE)
    height: int | None = Field(None, ge=256, le=config.MAX_SIDE)
    steps: int | None = Field(None, ge=1, le=100)
    seed: int | None = Field(None, ge=0, lt=2**31)
    true_cfg_scale: float = Field(1.0, ge=1.0, le=10.0)
    rgba: bool = Field(False, description="Generate with a transparent background (native RGBA)")
    ref_resolution: int = Field(config.DEFAULT_REF_RESOLUTION, ge=256, le=1536,
                                description="References are resized to this side² area before encoding")
    vram_mode: Literal["auto", "standard", "no_kv_cache"] = "auto"
    control_image: str | None = Field(None, description="base64 control image (OpenPose skeleton, depth, ...) "
                                                         "for the ControlNet; forces no_kv_cache mode")
    control_scale: float = Field(1.0, ge=0.0, le=2.0)
    init_image: str | None = Field(None, description="base64 start image for image-to-image (e.g. a 3D render)")
    strength: float = Field(1.0, gt=0.0, le=1.0, description="image-to-image: fraction of the denoising redone "
                                                             "(1.0 = ignore init_image)")
    extra_controls: list["ControlSpec"] = Field(default_factory=list, max_length=2,
                                                description="more control images (e.g. a depth map) with their own "
                                                            "strengths; needs control_image")


class ChatContent(BaseModel):
    type: Literal["text", "image"]
    text: str | None = None
    image_b64: str | None = None


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[ChatContent]


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_new_tokens: int = Field(2048, ge=1, le=16384)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    thinking: bool = False


class ControlSpec(BaseModel):
    image_b64: str
    scale: float = Field(0.5, ge=0.0, le=2.0)
    kind: str = Field("depth", description="informational: depth | pose | canny | ...")
    end: float = Field(1.0, gt=0.0, le=1.0, description="apply only for this fraction of the denoising steps")


GenerateRequest.model_rebuild()


class GenerateResponse(BaseModel):
    call_id: str
    image_png_b64: str
    meta: dict


# ---- endpoints -----------------------------------------------------------------------------------
@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        # whether this service needs a token, and whether the caller's fits (None: none sent)
        "auth": {"required": bool(config.API_TOKEN), "ok": _token_ok(request) if config.API_TOKEN else None},
        "uptime_s": round(time.time() - STARTED),
        "busy": mm.current_job,
        "queue_depth": mm.queue_depth,
        "loaded": [m["name"] for m in mm.status() if m["loaded"]],
        # what this host offers, so a console with many GPU services can route each call (ff/client.py)
        "models": sorted(mm.specs),
        "avoid": list(config.AVOID),
        **gpu.snapshot(),
    }


@app.get("/models")
def models():
    return {"vram_budget_gb": mm.budget, "models": mm.status()}


BODY_GENDERS = ("neutral", "male", "female")


def _body_file(gender: str, ext: str):
    if gender not in BODY_GENDERS:
        raise HTTPException(422, f"gender must be one of {BODY_GENDERS}")
    path = config.SMPLX_BUILD_DIR / f"body_{gender}.{ext}"
    if not path.exists():
        raise HTTPException(404, "SMPL-X assets not built: run tools/build_smplx_assets.py models/smplx")
    return path


@app.get("/body/model")
def body_model(gender: str = "neutral"):
    """SMPL-X body as a skinned glTF (55 joints, 10 shape morph targets). Static asset; no GPU."""
    return FileResponse(_body_file(gender, "glb"), media_type="model/gltf-binary")


@app.get("/body/meta")
def body_meta(gender: str = "neutral"):
    """Joint names/parents/rest positions, joint offsets per shape coefficient, relaxed-hand means."""
    return FileResponse(_body_file(gender, "json"), media_type="application/json")


class UnloadRequest(BaseModel):
    name: str | None = Field(None, description="model to unload; omit to unload everything")


@app.post("/admin/unload")
def admin_unload(req: UnloadRequest):
    """Free GPU/RAM now (waits for the current job)."""
    if req.name:
        if req.name not in mm.specs:
            raise HTTPException(404, f"unknown model {req.name}")
        mm.evict(req.name)
    else:
        mm.unload_all()
    return {"loaded": [m["name"] for m in mm.status() if m["loaded"]], **gpu.snapshot()}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    call_id = uuid.uuid4().hex[:12]
    if (req.width is None) != (req.height is None):
        raise HTTPException(422, "width and height must be given together")
    if req.width and (req.width % 32 or req.height % 32):
        raise HTTPException(422, "width and height must be multiples of 32")
    try:
        refs = [b64_to_image(r) for r in req.references]
        control_img = b64_to_image(req.control_image) if req.control_image else None
        init_img = b64_to_image(req.init_image) if req.init_image else None
        extras = [(b64_to_image(c.image_b64), c.scale, c.end) for c in req.extra_controls] if control_img is not None else []
    except Exception as e:
        raise HTTPException(422, f"could not decode image: {e}")

    t0 = time.time()
    log.info("[%s] generate model=%s refs=%d rgba=%s", call_id, req.model, len(refs), req.rgba)
    if req.model == "flux2":
        if flux2_stage.TE_NAME not in mm.specs:
            raise HTTPException(404, "FLUX.2 klein weights are not installed on this workstation")
        try:
            with flux2_stage.use(mm, f"generate:{call_id}") as engine:
                img, meta = engine.generate(prompt=req.prompt, references=refs, width=req.width, height=req.height,
                                            steps=req.steps, seed=req.seed, control_image=control_img, rgba=req.rgba,
                                            init_image=init_img, extra_controls=extras)
        except flux2_stage.Unsupported as e:
            raise HTTPException(422, str(e))
        except InsufficientMemory as e:
            raise HTTPException(507, str(e))
        except Exception as e:
            log.exception("[%s] flux2 failed", call_id)
            raise HTTPException(500, f"{type(e).__name__}: {e}")
        meta["wall_seconds"] = round(time.time() - t0, 2)
        log.info("[%s] flux2 done in %.1fs (gpu %.1fs, peak %.1fGB, pose LoRA %s)", call_id, meta["wall_seconds"],
                 meta["gpu_seconds"], meta["vram_peak_gb"], meta["pose_lora"])
        return GenerateResponse(call_id=call_id, image_png_b64=image_to_b64_png(img), meta=meta)
    try:
        names = [f"qwen21-{req.model}"] + ([cn_stage.NAME] if control_img is not None else [])
        with mm.use(names, job=f"generate:{call_id}", exclusive=True) as models:
            engine = models[0]
            img, meta = engine.generate(
                control=models[1] if control_img is not None else None, control_image=control_img,
                control_scale=req.control_scale, extra_controls=extras,
                # free the ControlNet's ~3.6GB before decode; it reloads (~6s) for the next control job
                on_denoise_end=(lambda: mm.evict(cn_stage.NAME)) if control_img is not None else None,
                prompt=req.prompt, negative_prompt=req.negative_prompt, references=refs,
                width=req.width, height=req.height, steps=req.steps, seed=req.seed,
                true_cfg_scale=req.true_cfg_scale, rgba=req.rgba,
                ref_resolution=req.ref_resolution, mode=req.vram_mode,
                init_image=init_img, strength=req.strength,
            )
    except InsufficientMemory as e:
        raise HTTPException(507, str(e))
    except gen_stage.JobTooLarge as e:
        log.info("[%s] refused: %s", call_id, e)
        raise HTTPException(413, {"error": str(e), "max_ref_resolution": e.max_ref_resolution,
                                  "estimates": e.estimates})
    except Exception as e:
        import torch
        if isinstance(e, torch.OutOfMemoryError):
            torch.cuda.empty_cache()
            log.exception("[%s] OOM", call_id)
            raise HTTPException(507, "GPU out of memory; try a smaller size or fewer references")
        log.exception("[%s] failed", call_id)
        raise HTTPException(500, f"{type(e).__name__}: {e}")
    meta["wall_seconds"] = round(time.time() - t0, 2)
    log.info("[%s] done in %.1fs (gpu %.1fs, mode %s, peak %.1fGB est %.1fGB)", call_id, meta["wall_seconds"],
             meta["gpu_seconds"], meta["vram_mode"], meta["vram_peak_gb"], meta["vram_estimate"]["peak_gb"])
    return GenerateResponse(call_id=call_id, image_png_b64=image_to_b64_png(img), meta=meta)


class PoseExtractRequest(BaseModel):
    image_b64: str
    max_people: int = Field(4, ge=1, le=10)


class PoseRenderRequest(BaseModel):
    pose: dict
    width: int | None = Field(None, ge=64, le=4096)
    height: int | None = Field(None, ge=64, le=4096)
    hands: bool = True
    face: bool = True
    background_b64: str | None = Field(None, description="draw over this image (review overlays)")


@app.post("/pose/extract")
def pose_extract(req: PoseExtractRequest):
    """DWPose: pose JSON (normalized coords) + rendered skeleton + overlay on the input."""
    try:
        img = b64_to_image(req.image_b64)
    except Exception as e:
        raise HTTPException(422, f"could not decode image: {e}")
    t0 = time.time()
    try:
        with mm.use(pose_stage.NAME, job="pose:extract") as dw:
            pose = dw.extract(img, max_people=req.max_people)
    except InsufficientMemory as e:
        raise HTTPException(507, str(e))
    return {"pose": pose, "summary": pose_stage.visible_summary(pose),
            "skeleton_png_b64": image_to_b64_png(pose_stage.render(pose)),
            "overlay_png_b64": image_to_b64_png(pose_stage.render(pose, background=img)),
            "seconds": round(time.time() - t0, 2)}


@app.post("/pose/render")
def pose_render(req: PoseRenderRequest):
    """Skeleton image from pose JSON (no model needed)."""
    bg = b64_to_image(req.background_b64) if req.background_b64 else None
    img = pose_stage.render(req.pose, req.width, req.height, hands=req.hands, face=req.face, background=bg)
    return {"png_b64": image_to_b64_png(img), "width": img.width, "height": img.height}


class MatteRequest(BaseModel):
    image_b64: str
    method: Literal["birefnet", "qwen"] = "birefnet"
    resolution: int = Field(2048, ge=512, le=2048, description="BiRefNet inference size")
    prompt: str | None = Field(None, description="qwen method: what to extract (default: the person)")
    seed: int = 0
    decontaminate: bool = Field(True, description="birefnet: remove background colour from edge pixels")


QWEN_EXTRACT = ("Extract {what} from the reference image onto a transparent background. Keep {what} exactly "
                "unchanged: same pose, face, hair, clothing, colours, lighting and framing.")


@app.post("/matte")
def matte(req: MatteRequest):
    """Background removal -> RGBA PNG. birefnet: alpha matte over the original pixels (exact).
    qwen: Qwen-Image-2.1 native RGBA re-render of the subject (an edit; pixels may change)."""
    try:
        img = b64_to_image(req.image_b64)
    except Exception as e:
        raise HTTPException(422, f"could not decode image: {e}")
    t0 = time.time()
    try:
        if req.method == "birefnet":
            with mm.use(matte_stage.NAME, job="matte") as m:
                out, meta = m.cutout(img, req.resolution, decontaminate=req.decontaminate)
        else:
            what = req.prompt or "the person"
            w, h = img.width // 32 * 32, img.height // 32 * 32
            with mm.use("qwen21-turbo", job="matte:qwen") as engine:
                out, meta = engine.generate(prompt=QWEN_EXTRACT.format(what=what), negative_prompt=None,
                                            references=[img], width=w, height=h, steps=None, seed=req.seed,
                                            true_cfg_scale=1.0, rgba=True)
            meta = {"method": "qwen_native_rgba", **{k: meta[k] for k in ("seconds", "gpu_seconds", "alpha", "model")
                                                    if k in meta}}
    except InsufficientMemory as e:
        raise HTTPException(507, str(e))
    meta["wall_seconds"] = round(time.time() - t0, 2)
    return {"png_b64": image_to_b64_png(out), "meta": meta}


class RefineRequest(BaseModel):
    image_b64: str
    identity_b64: str | None = Field(None, description="identity reference (faces are matched to it)")
    regions: list[Literal["face", "hands"]] = Field(default_factory=lambda: ["face", "hands"])
    style: str = ""
    seed: int = 0
    verify: bool = Field(True, description="ask the vision LLM whether each face/hand is really visible "
                                           "before refining it (hidden parts are skipped)")
    regions_hint: dict | None = Field(None, description="from a 3D scene: {pose: its skeleton (normalised), "
                                                        "visibility: {face|left_hand|right_hand: visible|partial|"
                                                        "hidden}}; replaces the LLM check where DWPose agrees")
    model: Literal["turbo", "base", "flux2"] = "turbo"


def _engine(model: str, job: str):
    """The image engine for refine / inpaint: Qwen-Image (turbo / base) or FLUX.2 klein."""
    if model == "flux2":
        if flux2_stage.TE_NAME not in mm.specs:
            raise HTTPException(404, "FLUX.2 klein weights are not installed on this workstation")
        return flux2_stage.use(mm, job)
    return mm.use(f"qwen21-{model}", job=job, exclusive=True)


@app.post("/refine")
def refine(req: RefineRequest):
    """Face / hand detail restoration on DWPose-located regions (Qwen-Image-2.1 edit + feathered paste)."""
    try:
        img = b64_to_image(req.image_b64)
        ident = b64_to_image(req.identity_b64) if req.identity_b64 else None
    except Exception as e:
        raise HTTPException(422, f"could not decode image: {e}")
    t0 = time.time()
    base = img.convert("RGB")
    verify = "off"
    try:
        with mm.use(pose_stage.NAME, job="refine:locate") as dw:
            pose = dw.extract(base, max_people=1)
        regs, skipped = refine_stage.regions(pose, req.regions)
        checked = []
        if req.regions_hint and req.regions_hint.get("pose", {}).get("people"):
            checked, skipped, regs = refine_stage.apply_hint(regs, skipped, req.regions_hint, req.regions,
                                                              base.width, base.height)
            verify = "3d scene" + (" + llm" if regs and req.verify else "")
        if regs and req.verify:
            try:
                with mm.use(llm_stage.NAME, job="refine:verify") as llm:
                    regs, hidden = refine_stage.verify_visible(llm, base, regs)
                verify = "llm" if verify == "off" else verify
            except Exception as e:  # never fail the refine over the check; fall back to strict confidence
                log.warning("refine visibility check failed (%s: %s); using the confidence fallback",
                            type(e).__name__, e)
                regs, hidden = refine_stage.confidence_fallback(regs)
                verify = "confidence_fallback"
            skipped += hidden
        regs = checked + regs
        if regs:
            with _engine(req.model, "refine") as engine:
                out = refine_stage.refine(engine, base, regs, identity=ident, style=req.style, seed=req.seed)
        else:
            out = base
        overlay = refine_stage.overlay(out, regs, skipped)
    except InsufficientMemory as e:
        raise HTTPException(507, str(e))
    except Exception as e:
        log.exception("refine failed")
        raise HTTPException(500, f"{type(e).__name__}: {e}")
    log.info("refine: refined %s, skipped %s", [r["part"] for r in regs],
             [(r["part"], r["reason"]) for r in skipped])
    return {"png_b64": image_to_b64_png(out), "overlay_png_b64": image_to_b64_png(overlay), "regions": regs,
            "skipped": skipped,
            "meta": {"gpu_seconds": round(sum(r.get("gpu_seconds") or 0 for r in regs), 2),
                     "wall_seconds": round(time.time() - t0, 2), "verify": verify}}


class InpaintRequest(BaseModel):
    image_b64: str
    mask_b64: str = Field(..., description="white = the area to change (any size; resized to the image)")
    instruction: str = Field(..., min_length=1)
    identity_b64: str | None = Field(None, description="identity reference, for edits that touch the face")
    method: Literal["edit", "inpaint"] = "edit"
    seed: int = 0
    model: Literal["turbo", "base", "flux2"] = "turbo"


@app.post("/inpaint")
def inpaint(req: InpaintRequest):
    """Area edit: change only the masked part of the image (crop, edit or masked generation, paste)."""
    from services.stages import inpaint as inpaint_stage
    try:
        img = b64_to_image(req.image_b64)
        mask = b64_to_image(req.mask_b64)
        ident = b64_to_image(req.identity_b64) if req.identity_b64 else None
    except Exception as e:
        raise HTTPException(422, f"could not decode image: {e}")
    t0 = time.time()
    if req.model == "flux2" and req.method == "inpaint":
        raise HTTPException(422, "'regenerate the area from scratch' needs Qwen-Image's ControlNet; FLUX.2 can only "
                                 "do the crop-and-edit method")
    try:
        if req.model == "flux2":
            with _engine("flux2", "inpaint") as engine:
                out, meta = inpaint_stage.edit_area(engine, img, mask, req.instruction, method="edit",
                                                    identity=ident, seed=req.seed)
        else:
            names = [f"qwen21-{req.model}"] + ([cn_stage.NAME] if req.method == "inpaint" else [])
            with mm.use(names, job="inpaint", exclusive=True) as models:
                out, meta = inpaint_stage.edit_area(models[0], img, mask, req.instruction, method=req.method,
                                                    control=models[1] if req.method == "inpaint" else None,
                                                    identity=ident, seed=req.seed)
        over = inpaint_stage.overlay(out, mask)
    except inpaint_stage.MaskError as e:
        raise HTTPException(422, str(e))
    except InsufficientMemory as e:
        raise HTTPException(507, str(e))
    except gen_stage.JobTooLarge as e:
        raise HTTPException(413, {"error": str(e), "max_ref_resolution": e.max_ref_resolution})
    except Exception as e:
        log.exception("inpaint failed")
        raise HTTPException(500, f"{type(e).__name__}: {e}")
    meta["wall_seconds"] = round(time.time() - t0, 2)
    log.info("inpaint %s: box %s, %.1fs", req.method, meta.get("box"), meta["wall_seconds"])
    return {"png_b64": image_to_b64_png(out), "overlay_png_b64": image_to_b64_png(over), "meta": meta}


class IdentityRequest(BaseModel):
    image_b64: str
    select: str = Field("largest", description="which person: largest | left | right | center | index")


@app.post("/identity/analyze")
def identity_analyze(req: IdentityRequest):
    """Mode B identity: people found, chosen person's face crop and figure cutout (on light grey), warnings."""
    try:
        img = b64_to_image(req.image_b64)
    except Exception as e:
        raise HTTPException(422, f"could not decode image: {e}")
    t0 = time.time()
    try:
        with mm.use([pose_stage.NAME, matte_stage.NAME], job="identity:analyze") as (dw, matter):
            r = identity_stage.analyze(dw, matter, img, req.select)
    except InsufficientMemory as e:
        raise HTTPException(507, str(e))
    return {"face_png_b64": image_to_b64_png(r["face"]) if r["face"] else None,
            "figure_png_b64": image_to_b64_png(r["figure"]) if r["figure"] else None,
            "info": r["info"], "warnings": r["warnings"], "seconds": round(time.time() - t0, 2)}


class Flux2Item(BaseModel):
    prompt: str = Field(..., min_length=1)
    images: list[str] = Field(..., min_length=1, max_length=4, description="base64: image 1 = pose skeleton, 2 = identity")
    width: int = Field(896, ge=256, le=config.MAX_SIDE)
    height: int = Field(1152, ge=256, le=config.MAX_SIDE)
    seed: int = Field(0, ge=0, lt=2**31)
    steps: int = Field(4, ge=1, le=60)
    guidance: float = Field(1.0, ge=1.0, le=10.0)


class Flux2Batch(BaseModel):
    items: list[Flux2Item] = Field(..., min_length=1, max_length=64)


@app.post("/flux2/batch")
def flux2_batch(req: Flux2Batch):
    """EXPERIMENTAL: FLUX.2 klein 9B + pose LoRA, for the pose bake-off. Not used by the pipeline."""
    if flux2_stage.TE_NAME not in mm.specs:
        raise HTTPException(404, "FLUX.2 klein weights are not installed")
    call_id = uuid.uuid4().hex[:12]
    if any(it.width % 16 or it.height % 16 for it in req.items):
        raise HTTPException(422, "width and height must be multiples of 16")
    try:
        items = [{**it.model_dump(), "images": [b64_to_image(b).convert("RGB") for b in it.images]} for it in req.items]
    except Exception as e:
        raise HTTPException(422, f"could not decode image: {e}")
    log.info("[%s] flux2 batch of %d", call_id, len(items))
    t0 = time.time()
    try:
        res = flux2_stage.run_batch(mm, items, call_id)
    except InsufficientMemory as e:
        raise HTTPException(507, str(e))
    except Exception as e:
        log.exception("[%s] failed", call_id)
        raise HTTPException(500, f"{type(e).__name__}: {e}")
    return {"call_id": call_id, "wall_seconds": round(time.time() - t0, 2),
            "results": [{"image_png_b64": image_to_b64_png(r["image"]), "seconds": r["seconds"],
                         "vram_peak_gb": r["vram_peak_gb"]} for r in res]}


@app.post("/llm/chat")
def llm_chat(req: ChatRequest):
    call_id = uuid.uuid4().hex[:12]
    msgs = [m.model_dump() for m in req.messages]
    n_img = sum(1 for m in msgs if isinstance(m["content"], list) for c in m["content"] if c["type"] == "image")
    log.info("[%s] llm chat msgs=%d images=%d thinking=%s", call_id, len(msgs), n_img, req.thinking)
    t0 = time.time()
    try:
        hf_msgs = llm_stage.to_hf_messages(msgs, b64_to_image)
        with mm.use(llm_stage.NAME, job=f"llm:{call_id}") as llm:
            out = llm.chat(hf_msgs, max_new_tokens=req.max_new_tokens, temperature=req.temperature,
                           thinking=req.thinking)
    except InsufficientMemory as e:
        raise HTTPException(507, str(e))
    except Exception as e:
        log.exception("[%s] failed", call_id)
        raise HTTPException(500, f"{type(e).__name__}: {e}")
    out["wall_seconds"] = round(time.time() - t0, 2)
    log.info("[%s] done in %.1fs (%d tok, %.1f tok/s)", call_id, out["wall_seconds"],
             out["usage"]["output_tokens"], out["tokens_per_s"] or 0)
    return {"call_id": call_id, **out}


if __name__ == "__main__":
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="info", workers=1)
