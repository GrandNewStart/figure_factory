"""Workspace: one directory per request, holding every artifact and step log.

    workspace/requests/{request_id}/
      intermediates/{uuid}.{png|jpg|json}   never overwritten
      logs/NNNN_{step}.json                 one file per attempt
      final.png
      summary.json

Logs are append-only. The single exception is the `review` field: a log is written with
`"review": null` when the step finishes, and the reviewer's decision is filled in exactly once.
"""
from __future__ import annotations

import io
import json
import os
import secrets
import shutil
import uuid as uuidlib
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from . import config


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class Request:
    def __init__(self, request_id: str, root: Path = config.REQUESTS):
        self.id = request_id
        self.dir = root / request_id
        self.intermediates = self.dir / "intermediates"
        self.logs_dir = self.dir / "logs"
        if not (self.dir / "summary.json").exists():
            raise FileNotFoundError(f"no request {request_id} in {root}")

    # ---- creation / lookup ---------------------------------------------------------------------
    @classmethod
    def create(cls, prompt: str, root: Path = config.REQUESTS, pipeline: list[str] | None = None,
               category: str | None = None) -> "Request":
        rid = datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        d = root / rid
        (d / "intermediates").mkdir(parents=True)
        (d / "logs").mkdir()
        summary = {
            "request_id": rid,
            "created_at": now(),
            "prompt": prompt,
            "category": category,   # identity / pose / generate / refine / matte; None = old multi-step request
            "pipeline": list(pipeline or config.PIPELINE),
            "status": "in_progress",
            "current_step": None,
            "current_seq": None,
            "accepted_chain": [],
            "final_artifact": None,
            "gpu_seconds_total": 0.0,
        }
        _atomic_write(d / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
        return cls(rid, root)

    @staticmethod
    def list_ids(root: Path = config.REQUESTS) -> list[str]:
        if not root.exists():
            return []
        return sorted(p.name for p in root.iterdir() if (p / "summary.json").exists())

    @classmethod
    def latest(cls, root: Path = config.REQUESTS) -> "Request":
        ids = cls.list_ids(root)
        if not ids:
            raise FileNotFoundError("workspace has no requests yet")
        return cls(ids[-1], root)

    # ---- summary -------------------------------------------------------------------------------
    @property
    def summary(self) -> dict:
        return json.loads((self.dir / "summary.json").read_text())

    def update_summary(self, **changes) -> dict:
        s = self.summary
        s.update(changes)
        s["updated_at"] = now()
        _atomic_write(self.dir / "summary.json", json.dumps(s, indent=2, ensure_ascii=False))
        return s

    # ---- artifacts -----------------------------------------------------------------------------
    def add_artifact(self, data: bytes | Image.Image | dict, *, kind: str, source: str,
                     ext: str | None = None, role: str | None = None) -> dict:
        """Store a new artifact under a fresh UUID; returns its descriptor for the step log."""
        uid = str(uuidlib.uuid4())
        meta: dict = {"uuid": uid, "kind": kind, "source": source}
        if isinstance(data, dict):
            ext = "json"
            (self.intermediates / f"{uid}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
        else:
            if isinstance(data, Image.Image):
                buf = io.BytesIO()
                data.save(buf, format="PNG")
                data, ext = buf.getvalue(), "png"
            img = Image.open(io.BytesIO(data))
            ext = ext or {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}.get(img.format, "png")
            meta.update(width=img.width, height=img.height, mode=img.mode)
            (self.intermediates / f"{uid}.{ext}").write_bytes(data)
        meta["file"] = f"intermediates/{uid}.{ext}"
        if role:
            meta["role"] = role
        return meta

    def ingest_file(self, path: Path, *, kind: str, role: str | None = None) -> dict:
        data = Path(path).read_bytes()
        Image.open(io.BytesIO(data)).verify()  # reject non-images early
        a = self.add_artifact(data, kind=kind, source="user_upload", ext=Path(path).suffix.lstrip(".").lower(),
                              role=role)
        a["original_name"] = Path(path).name
        return a

    def artifact_path(self, uid: str) -> Path:
        hits = list(self.intermediates.glob(f"{uid}.*"))
        if not hits:
            raise FileNotFoundError(f"artifact {uid} not found in {self.id}")
        return hits[0]

    def path_of(self, artifact: dict) -> Path:
        """Resolve an artifact descriptor, including links into other requests (identity reuse)."""
        rid = artifact.get("request_id")
        if rid and rid != self.id:
            return Request(rid, self.dir.parent).artifact_path(artifact["uuid"])
        return self.artifact_path(artifact["uuid"])

    # ---- logs ----------------------------------------------------------------------------------
    def logs(self) -> list[dict]:
        return [json.loads(p.read_text()) for p in sorted(self.logs_dir.glob("[0-9][0-9][0-9][0-9]_*.json"))]

    def log(self, seq: int) -> dict:
        hits = list(self.logs_dir.glob(f"{seq:04d}_*.json"))
        if not hits:
            raise KeyError(f"no log #{seq} in {self.id}")
        return json.loads(hits[0].read_text())

    def next_seq(self) -> int:
        existing = [int(p.name[:4]) for p in self.logs_dir.glob("[0-9][0-9][0-9][0-9]_*.json")]
        return max(existing, default=0) + 1

    def write_log(self, entry: dict) -> dict:
        path = self.logs_dir / f"{entry['seq']:04d}_{entry['step']}.json"
        if path.exists():
            raise FileExistsError(f"log {path.name} already exists (logs are append-only)")
        _atomic_write(path, json.dumps(entry, indent=2, ensure_ascii=False))
        return entry

    def set_review(self, seq: int, review: dict) -> dict:
        """Fill in a log's review exactly once."""
        path = next(self.logs_dir.glob(f"{seq:04d}_*.json"))
        entry = json.loads(path.read_text())
        if entry.get("review") is not None:
            raise ValueError(f"log #{seq} was already reviewed ({entry['review']['decision']})")
        entry["review"] = review
        _atomic_write(path, json.dumps(entry, indent=2, ensure_ascii=False))
        return entry

    def write_final(self, artifact: dict) -> Path:
        src = self.dir / artifact["file"]
        dst = self.dir / f"final{src.suffix}"
        shutil.copyfile(src, dst)
        return dst
