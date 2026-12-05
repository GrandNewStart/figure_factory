"""Global assets shared across requests: identities and poses (docs §5.4).

    workspace/identities/{identity_id}.png          the identity image (figure crop or generated reference)
                         {identity_id}.face.png     extra images: {id}.{role}.{ext}
                         {identity_id}.view_back.png  turnaround views: view_front / view_left / view_back / view_right
                         {identity_id}.json         data: label, description, prompts, source request/log
    workspace/poses/{pose_id}.png                    preview (skeleton on its source, or the 3D render)
                    {pose_id}.control.png            the skeleton sent to the ControlNet, plus 3D maps for scenes
                    {pose_id}.json                   data: the pose JSON (and the scene JSON for 3D poses)

    workspace/images/{image_id}.png                  an accepted GENERATE / REFINE / MATTE result (RGBA after matte)
                     {image_id}.json                 data: label, prompt, step, sources (identity / pose / image ids)

Ids are random UUIDs. Accepting an identity, pose or scene step saves its result here. A request that uses an
asset gets its own copies in intermediates/ (artifacts carry "asset_id"), so deleting an asset never breaks a
request's history.
"""
from __future__ import annotations

import json
import re
import uuid as uuidlib
from pathlib import Path

from . import config
from .workspace import Request, _atomic_write, now

KINDS = {"identity": "identities", "pose": "poses", "image": "images"}
_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_ROLE = re.compile(r"^[a-z_]{1,32}$")


class AssetError(Exception):
    pass


class Assets:
    def __init__(self, root: Path | None = None):
        self.root = Path(root or config.WORKSPACE)

    def dir(self, kind: str) -> Path:
        if kind not in KINDS:
            raise AssetError(f"unknown asset kind {kind!r}")
        d = self.root / KINDS[kind]
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def _check_id(asset_id: str) -> str:
        if not _ID.match(asset_id or ""):
            raise AssetError(f"not an asset id: {asset_id!r}")
        return asset_id

    # ---- write / read / delete -----------------------------------------------------------------
    def save(self, kind: str, files: list[tuple[str, bytes, str]], meta: dict) -> dict:
        """files: [(role, data, ext)]; role "image" is the main file {id}.{ext}, others are {id}.{role}.{ext}."""
        d, aid = self.dir(kind), str(uuidlib.uuid4())
        names = {}
        for role, data, ext in files:
            if not _ROLE.match(role):
                raise AssetError(f"bad role {role!r}")
            name = f"{aid}.{ext}" if role == "image" else f"{aid}.{role}.{ext}"
            (d / name).write_bytes(data)
            names[role] = name
        if "image" not in names:
            raise AssetError("an asset needs a main image")
        record = {"id": aid, "kind": kind, "created_at": now(), "files": names, **meta}
        _atomic_write(d / f"{aid}.json", json.dumps(record, indent=2, ensure_ascii=False))
        return record

    def get(self, kind: str, asset_id: str) -> dict:
        p = self.dir(kind) / f"{self._check_id(asset_id)}.json"
        if not p.exists():
            raise AssetError(f"no {kind} {asset_id}")
        return json.loads(p.read_text())

    def list(self, kind: str) -> list[dict]:
        out = []
        for p in self.dir(kind).glob("*.json"):
            if _ID.match(p.stem):
                try:
                    out.append(json.loads(p.read_text()))
                except (OSError, json.JSONDecodeError):
                    continue
        return sorted(out, key=lambda r: r.get("created_at", ""), reverse=True)

    def file(self, kind: str, asset_id: str, role: str = "image") -> Path:
        rec = self.get(kind, asset_id)
        if role not in rec["files"]:
            raise AssetError(f"{kind} {asset_id} has no {role!r} file")
        return self.dir(kind) / rec["files"][role]

    def delete(self, kind: str, asset_id: str) -> int:
        d = self.dir(kind)
        self._check_id(asset_id)
        hits = list(d.glob(f"{asset_id}.*"))
        if not hits:
            raise AssetError(f"no {kind} {asset_id}")
        for p in hits:
            p.unlink()
        return len(hits)

    # ---- use in a request: copy the files into its intermediates ---------------------------------
    def import_into(self, req: Request, kind: str, asset_id: str) -> dict:
        """Copies every file of the asset into the request. Returns {"id", "record", "artifacts": {role: descriptor}}."""
        rec = self.get(kind, asset_id)
        arts = {}
        for role, name in rec["files"].items():
            data = (self.dir(kind) / name).read_bytes()
            ext = name.rsplit(".", 1)[-1]
            arts[role] = req.add_artifact(data, kind="image", source=f"asset:{kind}", ext=ext) | {"asset_id": asset_id}
        return {"id": asset_id, "record": rec, "artifacts": arts}

    # ---- create from an accepted step -------------------------------------------------------------
    def from_log(self, req: Request, entry: dict, plan: dict | None) -> dict | None:
        """Save the result of an accepted identity / pose / scene attempt. None if there is nothing new to save
        (the attempt only used an existing asset or linked an identity from another request)."""
        step, inputs = entry["step"], entry.get("inputs") or {}
        if inputs.get("mode") in ("asset", "reuse"):
            return None
        arts = entry["outputs"]["artifacts"]
        by_role = lambda r: [a for a in arts if a.get("role") == r]
        read = lambda a: req.path_of(a).read_bytes()
        ext = lambda a: a["file"].rsplit(".", 1)[-1]
        source = {"request_id": req.id, "seq": entry["seq"], "step": step}
        label = (plan or {}).get("title") or req.summary.get("prompt", "")[:60]
        if step == "identity":
            refs = by_role("identity_ref")
            if not refs:
                return None
            main = next((a for a in refs if a.get("crop") in (None, "figure", "original")), refs[0])
            files = [("image", read(main), ext(main))]
            face = next((a for a in refs if a.get("crop") == "face" and a is not main), None)
            if face:
                files.append(("face", read(face), ext(face)))
            for v in by_role("identity_view"):   # turnaround views: view_front, view_left, view_back, view_right
                if v.get("view") in ("front", "left", "back", "right"):
                    files.append((f"view_{v['view']}", read(v), ext(v)))
            for a in by_role("identity_sheet")[:1]:   # the four views in one image
                files.append(("sheet", read(a), ext(a)))
            return self.save("identity", files, {
                "label": label,   # the character as adjusted in the identity step, else the request's
                "description": (inputs.get("character") or {}).get("description")
                or (plan or {}).get("character_description"),
                "generation_prompt": inputs.get("generation_prompt") or (plan or {}).get("generation_prompt"),
                "identity_mode": inputs.get("mode"), "source": source})
        if step in ("pose", "scene"):
            pose_art = by_role("pose")
            control = by_role("control")
            if not pose_art or not control:
                return None
            pose = json.loads(req.path_of(pose_art[0]).read_text())["pose"]
            preview = (by_role("scene_render") or by_role("pose_overlay") or control)[0]
            files = [("image", read(preview), ext(preview)), ("control", read(control[0]), ext(control[0]))]
            extra_roles = ("pose_overlay", "depth_map", "normal_map", "body_mask") if step == "scene" else ("pose_overlay",)
            for r in extra_roles:
                a = by_role(r)
                if a and a[0] is not preview:
                    files.append((r, read(a[0]), ext(a[0])))
            meta = {"label": label, "pose_kind": "scene" if step == "scene" else "2d", "pose": pose,
                    "description": (plan or {}).get("pose_description"), "source": source}
            if step == "scene":
                sc = json.loads(req.path_of(by_role("scene")[0]).read_text())
                meta.update(scene=sc["scene"], visibility=sc.get("visibility"))
            return self.save("pose", files, meta)
        if step in ("generate", "refine", "matte"):
            role = {"generate": "candidate", "refine": "refined", "matte": "final_candidate"}[step]
            main = next((a for a in arts if a.get("role") == role), None)
            if main is None:
                return None
            sources = (req.log(1).get("inputs") or {}).get("sources") or {}
            return self.save("image", [("image", read(main), ext(main))], {
                "label": (plan or {}).get("title") or req.summary.get("prompt", "")[:60] or f"{step} result",
                "prompt": req.summary.get("prompt"), "step": step, "rgba": step == "matte",
                "sources": sources, "source": source})
        return None

    def backfill(self) -> dict:
        """One-off import of accepted identities/poses from requests made before the asset store existed."""
        seen = {(r.get("source") or {}).get("request_id", "") + f":{(r.get('source') or {}).get('seq')}"
                for k in KINDS for r in self.list(k)}
        made = {"identity": 0, "pose": 0}
        for rid in Request.list_ids(self.root / "requests"):
            req = Request(rid, self.root / "requests")
            plan = None
            for e in req.logs():
                if (e.get("review") or {}).get("decision") != "accept":
                    continue
                if e["step"] == "plan":
                    plan = e["outputs"]["data"]
                if e["step"] in ("identity", "pose", "scene") and f"{rid}:{e['seq']}" not in seen:
                    try:
                        rec = self.from_log(req, e, plan)
                    except (OSError, KeyError, ValueError, AssetError):
                        rec = None
                    if rec:
                        made[rec["kind"]] += 1
        return made
