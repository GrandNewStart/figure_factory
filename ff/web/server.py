"""Review UI backend (Mac). Wraps the orchestrator; the browser polls for progress.

    .venv/bin/python -m ff.web [--port 8765] [--host 127.0.0.1]

Steps can take minutes (GPU work on the workstation), so every action that runs a step is executed
in a background thread. One action per request at a time; the workstation serializes GPU work anyway.
Errors from background actions are kept per request and returned by the next poll.
"""
from __future__ import annotations

import io
import json
import os
import logging
import shutil
import tempfile
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from .. import client, config, playground, scene_jobs
from ..assets import KINDS, AssetError, Assets
from ..orchestrator import Orchestrator, ReviewError
from ..steps import STEPS
from ..workspace import Request

log = logging.getLogger("ff.web")
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="figure_factory review console")
orc = Orchestrator()
try:   # playground runs left queued/running by a stop can't be running now
    playground.mark_interrupted()
except OSError:
    pass
# background actions: enough threads to keep every GPU service busy (FF_WORKERS overrides)
pool = ThreadPoolExecutor(max_workers=int(os.environ.get("FF_WORKERS") or max(4, 2 * len(config.API_HOSTS))))
_jobs: dict[str, dict] = {}          # request_id -> {"action", "state": running|error|done, "error"}
_jobs_lock = threading.Lock()


# ---- background actions --------------------------------------------------------------------------
def _submit(rid: str, action: str, fn) -> None:
    with _jobs_lock:
        if _jobs.get(rid, {}).get("state") == "running":
            raise HTTPException(409, f"request {rid} is busy ({_jobs[rid]['action']})")
        _jobs[rid] = {"action": action, "state": "running", "error": None}

    def run():
        try:
            with client.session():   # the whole action runs on one workstation
                fn()
            state, err = "done", None
        except ReviewError as e:
            state, err = "error", str(e)
        except Exception as e:  # step failures are logged by the orchestrator; this is anything else
            log.exception("action %s on %s failed", action, rid)
            state, err = "error", f"{type(e).__name__}: {e}"
        with _jobs_lock:
            _jobs[rid] = {"action": action, "state": state, "error": err}

    pool.submit(run)


def _req(rid: str) -> Request:
    try:
        return Request(rid)
    except FileNotFoundError:
        raise HTTPException(404, f"no request {rid}")


# ---- views -----------------------------------------------------------------------------------------
def _entry_view(req: Request, e: dict) -> dict:
    arts = []
    for a in (e.get("outputs") or {}).get("artifacts", []):
        try:
            path = req.path_of(a)
            owner = a.get("request_id") or req.id
            arts.append({**a, "url": f"/files/{owner}/{path.name}", "thumb": f"/thumb/{owner}/{path.name}"})
        except FileNotFoundError:
            arts.append({**a, "missing": True})
    return {**e, "artifacts": arts, "adjustable": None}


def _request_view(req: Request) -> dict:
    s = req.summary
    logs = [_entry_view(req, e) for e in req.logs()]
    if s["status"] == "awaiting_review" and s.get("current_seq"):
        cur = next(l for l in logs if l["seq"] == s["current_seq"])
        try:
            from ..steps import Context
            ctx = Context(req, orc.agent, chain=orc.chain(req, cur["parent_seq"]))
            cur["adjustable"] = STEPS[cur["step"]].adjustable(ctx) if cur["step"] in STEPS else False
        except Exception:
            cur["adjustable"] = True
        # the card's model row: shown for steps that generate; a reason when this attempt can't switch models
        if cur["step"] in Orchestrator.MODEL_STEPS:
            cur["model_block"] = Orchestrator.model_applies(cur) or ""
    final = None
    with _jobs_lock:
        live = _jobs.get(req.id, {}).get("state") == "running"
    # 'running' with no action of this console behind it: a stop cut the step off (Recover puts it back under review)
    stalled = s["status"] == "running" and not live
    if s.get("final_file") and (req.dir / s["final_file"]).exists():
        final = f"/files/{req.id}/{s['final_file']}"
    with _jobs_lock:
        job = dict(_jobs.get(req.id, {}))
    package = f"/files/{req.id}/{s['final_package']}" if s.get("final_package") and (req.dir / s["final_package"]).exists() else None
    return {"summary": s, "logs": logs, "pipeline": s.get("pipeline") or config.PIPELINE, "final_url": final,
            "package_url": package, "job": job, "generate_models": config.GENERATE_MODELS, "stalled": stalled}


# ---- API -------------------------------------------------------------------------------------------
@app.get("/api/health")
def health():
    hosts = client.health()
    ok = {k: v for k, v in hosts.items() if "error" not in v}
    first = next(iter(ok.values()), None)
    if first is None:
        return {"workstation": "unreachable", "error": "; ".join(v["error"] for v in hosts.values()), "hosts": hosts}
    return {"workstation": "ok", **first, "hosts": hosts}


@app.get("/api/models")
def image_models():
    """The image models the reviewer can choose (New request, step cards, area editor)."""
    return {"models": config.GENERATE_MODELS, "default": config.DRAFT_MODEL}


@app.get("/api/requests")
def list_requests():
    out = []
    for rid in reversed(Request.list_ids()):
        s = Request(rid).summary
        if not s.get("category"):   # old multi-step requests are hidden (owner decision 2026-12-01); files stay
            continue
        with _jobs_lock:
            busy = _jobs.get(rid, {}).get("state") == "running"
        thumb = f"/thumb/{rid}/{s['final_file']}" if s.get("final_file") else None
        out.append({"id": rid, "prompt": s["prompt"], "category": s.get("category"),
                    "status": "running" if busy else "stalled" if s["status"] == "running" else s["status"],
                    "current_step": s.get("current_step"), "created_at": s["created_at"], "thumb": thumb})
    return out


@app.get("/api/requests/{rid}")
def get_request(rid: str):
    return _request_view(_req(rid))


@app.post("/api/requests")
async def create_request(category: str = Form(...), prompt: str = Form(""), identity_asset: str = Form(""),
                         pose_asset: str = Form(""), image_kind: str = Form(""), image_id: str = Form(""),
                         image_role: str = Form("image"), image_model: str = Form(""),
                         images: list[UploadFile] = File(default=[])):
    """A new request of one category (identity / pose / generate / refine / matte); see Orchestrator.create_request."""
    tmp = Path(tempfile.mkdtemp(prefix="ff_upload_"))
    try:
        def save(u: UploadFile) -> Path:
            p = tmp / Path(u.filename or "upload.png").name
            p.write_bytes(u.file.read())
            return p
        files = [save(u) for u in images if u.filename]
        source = {"kind": image_kind.strip(), "id": image_id.strip(), "role": image_role.strip() or "image"} \
            if image_id.strip() else None
        try:
            req = orc.create_request(category.strip().lower(), prompt, files, identity_asset.strip() or None,
                                      pose_asset.strip() or None, source, image_model.strip() or None)
        except (ReviewError, FileNotFoundError, OSError) as e:
            raise HTTPException(422, str(e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _submit(req.id, "start", lambda: orc.begin(req))
    return {"id": req.id}


class Decision(BaseModel):
    decision: str
    feedback: str | None = None


@app.post("/api/requests/{rid}/decision")
def decide(rid: str, d: Decision):
    req = _req(rid)
    if d.decision not in ("accept", "reject", "adjust"):
        raise HTTPException(422, "decision must be accept, reject or adjust")
    if d.decision == "adjust" and not (d.feedback or "").strip():
        raise HTTPException(422, "adjust needs feedback")
    if req.summary["status"] != "awaiting_review":
        raise HTTPException(409, f"request is {req.summary['status']}, nothing to review")
    _submit(rid, d.decision, lambda: orc.decide(req, d.decision, (d.feedback or "").strip() or None))
    return {"ok": True}


@app.post("/api/requests/{rid}/redo")
def redo(rid: str):
    req = _req(rid)
    _submit(rid, "redo", lambda: orc.redo(req))
    return {"ok": True}


class ModelSwitch(BaseModel):
    model: str


@app.post("/api/requests/{rid}/model")
def rerun_model(rid: str, m: ModelSwitch):
    """Re-run the Generate attempt under review on another image model (same prompt, seed and pose)."""
    req = _req(rid)
    if m.model not in config.GENERATE_MODELS:
        raise HTTPException(422, f"model must be one of {list(config.GENERATE_MODELS)}")
    if req.summary["status"] != "awaiting_review":
        raise HTTPException(409, f"request is {req.summary['status']}, nothing to review")
    _submit(rid, "model", lambda: orc.rerun_model(req, m.model))
    return {"ok": True}


@app.post("/api/requests/{rid}/recover")
def recover(rid: str):
    """Put a stalled request (left 'running' by a stop) back under review; its cut-off attempt is logged as failed."""
    req = _req(rid)
    with _jobs_lock:
        if _jobs.get(rid, {}).get("state") == "running":
            raise HTTPException(409, "a step of this request is still running here; wait for it")
    try:
        e = orc.recover(req)
    except ReviewError as err:
        raise HTTPException(409, str(err))
    log.info("recovered stalled request %s: #%s %s marked interrupted", rid, e["seq"], e["step"])
    return {"ok": True, "seq": e["seq"]}


class Undo(BaseModel):
    to: int


@app.post("/api/requests/{rid}/undo")
def undo(rid: str, u: Undo):
    req = _req(rid)
    _submit(rid, "undo", lambda: orc.undo(req, u.to))
    return {"ok": True}


class Revisit(BaseModel):
    seq: int


@app.post("/api/requests/{rid}/revisit")
def revisit(rid: str, r: Revisit):
    """Go back to an earlier attempt (any retry, adjustment or area edit): it is under review again. No GPU run."""
    req = _req(rid)
    with _jobs_lock:
        if _jobs.get(rid, {}).get("state") == "running":
            raise HTTPException(409, f"request {rid} is busy ({_jobs[rid]['action']})")
        try:
            entry = orc.revisit(req, r.seq)
        except (ReviewError, KeyError) as e:
            raise HTTPException(409, str(e).strip("'\""))
        _jobs.pop(rid, None)   # an old "last action failed" note no longer applies
    return {"ok": True, "seq": entry["seq"]}


class PoseEdit(BaseModel):
    pose: dict
    pose3d: dict
    from_seq: int
    depth_png_b64: str | None = None


@app.post("/api/requests/{rid}/pose_edit")
def pose_edit(rid: str, e: PoseEdit):
    """A pose edited in the 3D editor becomes a new attempt of the pose step (awaiting review)."""
    req = _req(rid)
    s = req.summary
    if s["status"] != "awaiting_review" or s.get("current_step") != "pose" or s.get("current_seq") != e.from_seq:
        raise HTTPException(409, "the pose step is not the attempt awaiting review anymore")
    if not e.pose.get("people"):
        raise HTTPException(422, "pose has no person")
    depth = None
    if e.depth_png_b64:
        import base64
        try:
            depth = base64.b64decode(e.depth_png_b64)
        except Exception:
            raise HTTPException(422, "depth map is not valid base64")
    _submit(rid, "pose_edit", lambda: orc.edit_pose(req, e.pose, e.pose3d, depth))
    return {"ok": True}


class SceneEdit(BaseModel):
    scene: dict
    from_seq: int


@app.post("/api/requests/{rid}/scene_edit")
def scene_edit(rid: str, e: SceneEdit):
    """A scene edited in the 3D scene editor becomes a new attempt of the scene step (rendered again, then reviewed)."""
    req = _req(rid)
    s = req.summary
    if s["status"] != "awaiting_review" or s.get("current_step") != "scene" or s.get("current_seq") != e.from_seq:
        raise HTTPException(409, "the scene step is not the attempt awaiting review anymore")
    if not isinstance(e.scene.get("joints"), dict) or not e.scene.get("camera"):
        raise HTTPException(422, "not a scene from the 3D scene editor")
    _submit(rid, "scene_edit", lambda: orc.edit_scene(req, e.scene))
    return {"ok": True}


class FromSeq(BaseModel):
    from_seq: int


@app.post("/api/requests/{rid}/views")
def new_views(rid: str, e: FromSeq):
    """Another seed for the view awaiting review (identity requests), or new turnaround views for an older
    request's identity attempt."""
    req = _req(rid)
    s = req.summary
    if s["status"] != "awaiting_review" or s.get("current_seq") != e.from_seq or \
            s.get("current_step") not in ("identity", *config.IDENTITY_VIEW_STEPS):
        raise HTTPException(409, "that identity attempt is not awaiting review anymore")
    _submit(rid, "views", lambda: orc.new_views(req))
    return {"ok": True}


class AreaEdit(BaseModel):
    from_seq: int
    mask_png_b64: str
    instruction: str
    method: str = "edit"   # "inpaint": regenerate the area from scratch (bigger shape changes)
    model: str | None = None   # image model; default: the model of the attempt being edited


@app.post("/api/requests/{rid}/inpaint")
def area_edit(rid: str, e: AreaEdit):
    """Area edit (inpainting) of the identity or generate attempt awaiting review: a new attempt, reviewed as usual."""
    import base64
    req = _req(rid)
    s = req.summary
    if s["status"] != "awaiting_review" or s.get("current_seq") != e.from_seq:
        raise HTTPException(409, "that attempt is not awaiting review anymore")
    if s.get("current_step") not in ("identity", "generate", *config.IDENTITY_VIEW_STEPS):
        raise HTTPException(422, "area edits work on the identity (and its views) and generate steps")
    if not e.instruction.strip():
        raise HTTPException(422, "describe the change for the selected area")
    try:
        mask = base64.b64decode(e.mask_png_b64)
        Image.open(io.BytesIO(mask)).verify()
    except Exception:
        raise HTTPException(422, "the mask is not a valid PNG")
    if e.method not in ("edit", "inpaint"):
        raise HTTPException(422, "method must be edit or inpaint")
    if e.model and e.model not in config.GENERATE_MODELS:
        raise HTTPException(422, f"model must be one of {list(config.GENERATE_MODELS)}")
    _submit(rid, "inpaint", lambda: orc.inpaint(req, mask, e.instruction, e.method, model=e.model))
    return {"ok": True}


# ---- 3D scene: render jobs for the browser, and text -> operations for the editor ------------------
@app.get("/api/scene/jobs/next")
def scene_job_next():
    job = scene_jobs.queue.next_job()
    if job is None:
        return Response(status_code=204)
    return {"id": job[0], "spec": job[1]}


class SceneJobResult(BaseModel):
    result: dict | None = None
    error: str | None = None


@app.post("/api/scene/jobs/{jid}")
def scene_job_done(jid: str, r: SceneJobResult):
    if r.result is not None:
        missing = {"pose", "scene", "visibility", "images"} - set(r.result)
        if missing:
            r = SceneJobResult(error=f"render result is missing {sorted(missing)}")
    if not scene_jobs.queue.complete(jid, r.result, r.error or (None if r.result else "empty result")):
        raise HTTPException(404, "no such render job (it timed out or was already answered)")
    return {"ok": True}


class SceneAsk(BaseModel):
    text: str
    image_b64: str | None = None
    history: list[dict] = []


@app.post("/api/scene/ops")
def scene_ops(a: SceneAsk):
    """The editor's text box: a change in words -> pose-edit operations (local LLM; keyword rules as fallback)."""
    import base64
    if not a.text.strip():
        raise HTTPException(422, "describe a change")
    img = base64.b64decode(a.image_b64) if a.image_b64 else None
    ops, info = orc.agent.pose_ops(a.text.strip(), image=img, history=a.history)
    return {**ops, "engine": info.get("engine")}


# ---- global assets: identities/ and poses/ ----------------------------------------------------------
def _asset_view(rec: dict) -> dict:
    kind = rec["kind"]
    files = {role: f"/assets/{kind}/{name}" for role, name in rec["files"].items()}
    keep = ("id", "kind", "created_at", "label", "description", "pose_kind", "identity_mode", "source", "step", "rgba",
            "prompt", "sources")
    return {**{k: rec.get(k) for k in keep}, "files": files, "thumb": f"/assets/{kind}/{rec['files']['image']}?w=240"}


@app.get("/api/assets")
def list_assets(kind: str):
    try:
        return [_asset_view(r) for r in Assets().list(kind)]
    except AssetError as e:
        raise HTTPException(422, str(e))


@app.delete("/api/assets/{kind}/{asset_id}")
def delete_asset(kind: str, asset_id: str):
    """Deletes the asset's files from identities/ or poses/. Requests that used it keep their own copies."""
    try:
        return {"deleted_files": Assets().delete(kind, asset_id)}
    except AssetError as e:
        raise HTTPException(404, str(e))


@app.get("/assets/{kind}/{name}")
def asset_file(kind: str, name: str, w: int | None = None):
    if kind not in KINDS or "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(404, "not found")
    p = Assets().dir(kind) / name
    if not p.is_file():
        raise HTTPException(404, "not found")
    if w:
        data = _thumb_bytes(str(p), p.stat().st_mtime, max(64, min(w, 1024)))
        return Response(data, media_type="image/png" if data[:4] == b"\x89PNG" else "image/jpeg")
    return FileResponse(p)


class UseAsset(BaseModel):
    kind: str
    id: str
    from_seq: int


@app.post("/api/requests/{rid}/use_asset")
def use_asset(rid: str, u: UseAsset):
    """Replace the step awaiting review with a saved identity or pose (a new attempt, reviewed like any other)."""
    req = _req(rid)
    s = req.summary
    if s["status"] != "awaiting_review" or s.get("current_seq") != u.from_seq:
        raise HTTPException(409, "that attempt is not awaiting review anymore")
    _submit(rid, "use_asset", lambda: orc.use_asset(req, u.kind, u.id))
    return {"ok": True}


@app.get("/api/requests/{rid}/reusable")
def reusable(rid: str):
    """Accepted identity artifacts of a request (for 'reuse identity')."""
    req = _req(rid)
    out = []
    for e in req.logs():
        if e["step"] == "identity" and (e.get("review") or {}).get("decision") == "accept":
            out += [a["uuid"] for a in e["outputs"]["artifacts"] if a.get("role") == "identity_ref"]
    return out


# ---- files -----------------------------------------------------------------------------------------
def _safe_file(rid: str, name: str) -> Path:
    req = _req(rid)
    if "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(400, "bad file name")
    for p in (req.intermediates / name, req.dir / name):
        if p.is_file() and p.resolve().is_relative_to(req.dir.resolve()):
            return p
    raise HTTPException(404, "no such file")


# ---- playground: free generation, saved under playground/ (owner request 2026-12-03) ------------------------------
def _pg_view(run: dict) -> dict:
    rid = run["id"]
    files = lambda xs: [{**x, "url": f"/pg/{rid}/{x['file']}", "thumb": f"/pg-thumb/{rid}/{x['file']}"} for x in xs]
    return {**run, "inputs": files(run.get("inputs") or []), "outputs": files(run.get("outputs") or [])}


@app.get("/api/playground")
def playground_list(limit: int = 60):
    return {"runs": [_pg_view(r) for r in playground.list_runs(max(1, min(limit, 500)))],
            "models": config.GENERATE_MODELS, "default": config.DRAFT_MODEL, "root": _pg_root()}


def _pg_root() -> str:
    try:
        return "./" + str(playground.ROOT.resolve().relative_to(config.REPO.resolve()))
    except ValueError:
        return str(playground.ROOT)


@app.get("/api/playground/{run_id}")
def playground_get(run_id: str):
    try:
        return _pg_view(playground.load(run_id))
    except (playground.PlaygroundError, FileNotFoundError):
        raise HTTPException(404, f"no playground run {run_id}")


@app.post("/api/playground")
async def playground_create(model: str = Form(...), prompt: str = Form(...), size: str = Form("portrait"),
                            width: int | None = Form(None), height: int | None = Form(None),
                            seed: str = Form(""), steps: str = Form(""), count: int = Form(1),
                            roles: str = Form("[]"), images: list[UploadFile] = File(default=[])):
    """A new run: recorded at once, generated in the background (the page polls /api/playground)."""
    try:
        role_list = json.loads(roles or "[]")
        files = [u for u in images if u.filename]
        if len(role_list) != len(files):
            raise playground.PlaygroundError("one role per image")
        imgs = []
        for u, r in zip(files, role_list):
            data = await u.read()
            try:
                Image.open(io.BytesIO(data)).verify()
            except Exception:
                raise playground.PlaygroundError(f"{u.filename} is not an image")
            imgs.append((u.filename, data, r))
        run = playground.create(model=model, prompt=prompt, images=imgs, size=size, width=width, height=height,
                                seed=int(seed) if seed.strip() else None, steps=int(steps) if steps.strip() else None,
                                count=count)
    except (playground.PlaygroundError, ValueError) as e:
        raise HTTPException(422, str(e))

    def run_it():
        try:
            with client.session():
                playground.execute(run["id"])
        except Exception:
            log.exception("playground run %s failed", run["id"])

    pool.submit(run_it)
    return _pg_view(run)


def _pg_file(run_id: str, name: str):
    try:
        return playground.file_path(run_id, name)
    except (playground.PlaygroundError, FileNotFoundError):
        raise HTTPException(404, "no such file")


@app.get("/pg/{run_id}/{name}")
def playground_file(run_id: str, name: str):
    return FileResponse(_pg_file(run_id, name))


@app.get("/pg-thumb/{run_id}/{name}")
def playground_thumb(run_id: str, name: str, w: int = 360):
    p = _pg_file(run_id, name)
    data = _thumb_bytes(str(p), p.stat().st_mtime, max(64, min(w, 1024)))
    return Response(data, media_type="image/png" if data[:4] == b"\x89PNG" else "image/jpeg",
                    headers={"Cache-Control": "max-age=3600"})


@app.get("/files/{rid}/{name}")
def files(rid: str, name: str):
    return FileResponse(_safe_file(rid, name))


@lru_cache(maxsize=512)
def _thumb_bytes(path: str, mtime: float, w: int) -> bytes:
    if path.endswith(".json"):
        return b""
    im = Image.open(path)
    im.thumbnail((w, w * 2))
    buf = io.BytesIO()
    im.save(buf, format="PNG" if im.mode in ("RGBA", "LA", "P") else "JPEG", quality=88)
    return buf.getvalue()


@app.get("/thumb/{rid}/{name}")
def thumb(rid: str, name: str, w: int = 360):
    p = _safe_file(rid, name)
    if p.suffix == ".json":
        return Response(p.read_bytes(), media_type="application/json")
    data = _thumb_bytes(str(p), p.stat().st_mtime, max(64, min(w, 1024)))
    return Response(data, media_type="image/png" if data[:4] == b"\x89PNG" else "image/jpeg",
                    headers={"Cache-Control": "max-age=3600"})


@app.get("/files/{rid}/{name}/json")
def file_json(rid: str, name: str):
    return json.loads(_safe_file(rid, name).read_text())


_BODY_CACHE: dict[tuple[str, str], bytes] = {}


@app.get("/api/body/{kind}")
def body_asset(kind: str, gender: str = "neutral"):
    """SMPL-X body for the 3D scene editor, fetched from the workstation once per gender and kept in memory
    (the licensed model files stay on the workstation; nothing is written to disk here)."""
    if kind not in ("model", "meta") or gender not in ("neutral", "male", "female"):
        raise HTTPException(404, "unknown body asset")
    key = (kind, gender)
    if key not in _BODY_CACHE:
        try:
            _BODY_CACHE[key] = client.body_asset(kind, gender)
        except client.ServiceError as e:
            raise HTTPException(502 if e.status in (0, 500) else e.status, str(e.detail))
    media = "model/gltf-binary" if kind == "model" else "application/json"
    return Response(_BODY_CACHE[key], media_type=media, headers={"Cache-Control": "no-cache"})


class SceneCheck(BaseModel):
    pose: dict
    render_png_b64: str


def _hand_error(target: dict, got: dict, key: str, w: int, h: int) -> dict:
    """Mean distance between matching hand points, relative to the target hand's size (None if not comparable)."""
    a, b = target.get(key) or [], got.get(key) or []
    pairs = [(p, q) for p, q in zip(a, b) if p[2] >= 0.3 and q[2] >= 0.3]
    pts = [p for p in a if p[2] >= 0.3]
    if len(pairs) < 5 or not pts:
        return {"error": None, "points": len(pairs)}
    xs, ys = [p[0] * w for p in pts], [p[1] * h for p in pts]
    size = max(1.0, ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5)
    d = sum((((p[0] - q[0]) * w) ** 2 + ((p[1] - q[1]) * h) ** 2) ** 0.5 for p, q in pairs) / len(pairs)
    return {"error": round(d / size, 4), "points": len(pairs)}


@app.post("/api/scene/check")
def scene_check(c: SceneCheck):
    """Self-check of a 3D-editor export: DWPose on the shaded render vs. the exported skeleton (nothing is stored)."""
    import base64
    from .. import advisory
    try:
        png = base64.b64decode(c.render_png_b64)
    except Exception:
        raise HTTPException(422, "render is not valid base64")
    try:
        got = client.pose_extract(png)
        skel = client.pose_render(c.pose, c.pose["width"], c.pose["height"])
    except client.ServiceError as e:
        raise HTTPException(502 if e.status in (0, 500) else e.status, str(e.detail))
    det, w, h = got["pose"], c.pose["width"], c.pose["height"]
    out = advisory.pose_similarity(c.pose, det)
    t, g = c.pose["people"][0], (det.get("people") or [{}])[0]
    out["hands"] = {k: _hand_error(t, g, k, w, h) for k in ("left_hand", "right_hand")}
    out["detected"] = det
    out["skeleton_png_b64"] = base64.b64encode(skel).decode()
    out["detected_overlay_png_b64"] = base64.b64encode(got["overlay_png"]).decode()
    return out


class _NoCacheStatic(StaticFiles):
    """UI files revalidate on every load, so an updated app.js is never served stale from cache."""
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/", _NoCacheStatic(directory=STATIC, html=True), name="static")
