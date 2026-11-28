"""Vision Factory GPU service (workstation side).

Stateless: every request carries its own inputs (prompt, params, base64 images) and gets its
outputs back in the response. Nothing request-specific is written to disk; the only state kept
between calls is cached model weights in RAM/VRAM.

Run:  .venv/bin/python -m services.api        (binds to the Tailscale IP, see common/config.py)
"""
from __future__ import annotations

import logging
import time
import uuid
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from common import config, gpu
from common.imageio import b64_to_image, image_to_b64_png
from common.model_manager import InsufficientMemory, ModelManager
from services.stages import generate as gen_stage
from services.stages import llm as llm_stage

config.LOGS_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(config.LOGS_DIR / "api.log")],
)
log = logging.getLogger("vf.api")

STARTED = time.time()
mm = ModelManager(config.VRAM_BUDGET_GB, config.RAM_FLOOR_GB)
for spec in gen_stage.specs() + llm_stage.specs():
    mm.register(spec)

app = FastAPI(title="Vision Factory GPU services", version="0.1.0")


# ---- schemas -------------------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    negative_prompt: str | None = None
    model: Literal["turbo", "base"] = "turbo"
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


class GenerateResponse(BaseModel):
    call_id: str
    image_png_b64: str
    meta: dict


# ---- endpoints -----------------------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "uptime_s": round(time.time() - STARTED),
        "busy": mm.current_job,
        "queue_depth": mm.queue_depth,
        "loaded": [m["name"] for m in mm.status() if m["loaded"]],
        **gpu.snapshot(),
    }


@app.get("/models")
def models():
    return {"vram_budget_gb": mm.budget, "models": mm.status()}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    call_id = uuid.uuid4().hex[:12]
    if (req.width is None) != (req.height is None):
        raise HTTPException(422, "width and height must be given together")
    if req.width and (req.width % 32 or req.height % 32):
        raise HTTPException(422, "width and height must be multiples of 32")
    try:
        refs = [b64_to_image(r) for r in req.references]
    except Exception as e:
        raise HTTPException(422, f"could not decode reference image: {e}")

    t0 = time.time()
    log.info("[%s] generate model=%s refs=%d rgba=%s", call_id, req.model, len(refs), req.rgba)
    try:
        with mm.use(f"qwen21-{req.model}", job=f"generate:{call_id}") as engine:
            img, meta = engine.generate(
                prompt=req.prompt, negative_prompt=req.negative_prompt, references=refs,
                width=req.width, height=req.height, steps=req.steps, seed=req.seed,
                true_cfg_scale=req.true_cfg_scale, rgba=req.rgba,
                ref_resolution=req.ref_resolution, mode=req.vram_mode,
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
