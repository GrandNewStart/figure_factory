"""Playground (owner request 2026-12-03): free image generation outside the request pipeline.

Pick an image model, write any prompt, add any images (references, or one pose skeleton) and generate. Nothing is
reviewed and no request is created; every run is kept under `playground/<run id>/` (next to `workspace/`):
  run.json       model, prompt, settings, inputs, outputs (with the seed each one used), status, timings, errors
  in_<n>.<ext>   the input images as given
  out_<n>.png    the results
"""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from . import client, config

ROOT = Path(os.environ.get("VF_PLAYGROUND", config.REPO / "playground"))
ROLES = ("reference", "pose")
MAX_INPUTS = 8
MAX_COUNT = 4
_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")
_lock = threading.Lock()


class PlaygroundError(ValueError):
    pass


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run_dir(run_id: str) -> Path:
    if not _ID.match(run_id or ""):
        raise PlaygroundError(f"bad run id {run_id!r}")
    d = ROOT / run_id
    if not d.is_dir():
        raise FileNotFoundError(run_id)
    return d


def file_path(run_id: str, name: str) -> Path:
    if not re.match(r"^(in|out)_\d+\.[a-z0-9]+$", name or ""):
        raise PlaygroundError(f"bad file name {name!r}")
    p = run_dir(run_id) / name
    if not p.is_file():
        raise FileNotFoundError(name)
    return p


def _write(d: Path, run: dict) -> None:
    tmp = d / "run.json.tmp"
    tmp.write_text(json.dumps(run, indent=2, ensure_ascii=False))
    tmp.replace(d / "run.json")


def load(run_id: str) -> dict:
    return json.loads((run_dir(run_id) / "run.json").read_text())


def list_runs(limit: int = 60) -> list[dict]:
    if not ROOT.is_dir():
        return []
    ids = sorted((p.name for p in ROOT.iterdir() if p.is_dir() and _ID.match(p.name)), reverse=True)[:limit]
    out = []
    for i in ids:
        try:
            out.append(load(i))
        except (OSError, ValueError):
            continue
    return out


def _size(size: str, width: int | None, height: int | None, first_image: bytes | None) -> tuple[int, int]:
    """Output size: a preset, explicit width x height, or the first input image's aspect ratio at ~1 MP."""
    presets = {"portrait": (896, 1152), "square": (1024, 1024), "landscape": (1152, 896)}
    if size in presets:
        return presets[size]
    if size == "custom":
        if not (width and height):
            raise PlaygroundError("give width and height for a custom size")
        w, h = width, height
    elif size == "match":
        if not first_image:
            raise PlaygroundError("'match' needs an input image")
        import io

        from PIL import Image
        im = Image.open(io.BytesIO(first_image))
        ratio = im.width / im.height
        w, h = (1048576 * ratio) ** 0.5, (1048576 / ratio) ** 0.5
    else:
        raise PlaygroundError(f"unknown size {size!r}")
    w, h = (max(256, min(2048, int(round(v / 32)) * 32)) for v in (w, h))
    return w, h


def create(*, model: str, prompt: str, images: list[tuple[str, bytes, str]], size: str = "portrait",
           width: int | None = None, height: int | None = None, seed: int | None = None, steps: int | None = None,
           count: int = 1) -> dict:
    """Validate and record a run (fast); `execute` then generates. images: [(original name, bytes, role)]."""
    prompt = (prompt or "").strip()
    if model not in config.GENERATE_MODELS:
        raise PlaygroundError(f"unknown model {model!r}")
    if not prompt:
        raise PlaygroundError("write a prompt")
    if len(images) > MAX_INPUTS:
        raise PlaygroundError(f"at most {MAX_INPUTS} input images")
    if any(r not in ROLES for _, _, r in images):
        raise PlaygroundError(f"image roles must be {ROLES}")
    poses = [i for i in images if i[2] == "pose"]
    if len(poses) > 1:
        raise PlaygroundError("only one image can be the pose skeleton")
    refs = [i for i in images if i[2] == "reference"]
    if poses and model == "flux2" and not refs:
        raise PlaygroundError("FLUX.2's pose LoRA needs a reference image next to the skeleton")
    if not 1 <= count <= MAX_COUNT:
        raise PlaygroundError(f"count must be 1-{MAX_COUNT}")
    if steps is not None and not 1 <= steps <= 60:
        raise PlaygroundError("steps must be 1-60")
    # "match": the pose skeleton's frame when there is one (it is what the result must line up with), else image 1
    w, h = _size(size, width, height, (poses or refs or [(None, None, None)])[0][1])
    seed = int(seed) if seed is not None else random.randrange(2**31 - MAX_COUNT)
    with _lock:   # unique id even for two runs in the same second
        ROOT.mkdir(parents=True, exist_ok=True)
        while True:
            run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{random.randrange(16**4):04x}"
            d = ROOT / run_id
            if not d.exists():
                d.mkdir()
                break
    inputs = []
    for n, (name, data, role) in enumerate(images, 1):
        ext = (Path(name or "").suffix.lower().lstrip(".") or "png")
        ext = ext if re.match(r"^[a-z0-9]{2,5}$", ext) else "png"
        f = f"in_{n}.{ext}"
        (d / f).write_bytes(data)
        inputs.append({"file": f, "role": role, "name": Path(name or f).name})
    run = {"id": run_id, "created_at": _now(), "status": "queued", "model": model,
           "model_label": config.GENERATE_MODELS[model], "prompt": prompt,
           "params": {"size": size, "width": w, "height": h, "seed": seed, "steps": steps, "count": count},
           "inputs": inputs, "outputs": [], "error": None}
    _write(d, run)
    return run


def execute(run_id: str) -> dict:
    """Generate the run's images (one call per image, seeds seed, seed+1, ...). Errors are kept in run.json."""
    d = run_dir(run_id)
    run = load(run_id)
    run.update(status="running", started_at=_now())
    _write(d, run)
    p = run["params"]
    refs = [(d / i["file"]).read_bytes() for i in run["inputs"] if i["role"] == "reference"]
    pose = next(((d / i["file"]).read_bytes() for i in run["inputs"] if i["role"] == "pose"), None)
    host = None
    try:
        for k in range(p["count"]):
            kw = dict(prompt=run["prompt"], model=run["model"], references=refs, control_image=pose,
                      width=p["width"], height=p["height"], seed=p["seed"] + k, steps=p.get("steps"),
                      ref_resolution=config.REF_RESOLUTION, control_scale=1.0 if pose else None)
            t0 = time.time()
            try:
                png, meta = client.generate(**kw)
            except client.ServiceError as e:   # Qwen: too big for the VRAM budget -> the size the server says fits
                fit = e.detail.get("max_ref_resolution") if isinstance(e.detail, dict) else None
                if e.status != 413 or not fit:
                    raise
                kw["ref_resolution"] = fit
                png, meta = client.generate(**kw)
            name = f"out_{k + 1}.png"
            (d / name).write_bytes(png)
            host = client.hosts_used()
            run["outputs"].append({"file": name, "seed": kw["seed"], "model": meta.get("model"),
                                   "gpu_seconds": meta.get("gpu_seconds"), "wall_seconds": round(time.time() - t0, 1),
                                   "vram_peak_gb": meta.get("vram_peak_gb"), "ref_resolution": kw["ref_resolution"],
                                   "pose_lora": meta.get("pose_lora")})
            _write(d, run)
        run.update(status="done")
    except Exception as e:   # shown on the run's card; the images made so far stay
        detail = e.detail if isinstance(e, client.ServiceError) else str(e)
        run.update(status="failed", error=f"{type(e).__name__}: {detail}")
    run.update(finished_at=_now(), host=host)
    _write(d, run)
    return run


def mark_interrupted() -> int:
    """At console start: runs left queued/running by a stop are marked failed (nothing is running any more)."""
    n = 0
    for run in list_runs(limit=10_000):
        if run.get("status") in ("queued", "running"):
            run.update(status="failed", error="Interrupted: the console stopped before this run finished.",
                       finished_at=_now())
            _write(ROOT / run["id"], run)
            n += 1
    return n
