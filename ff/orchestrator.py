"""Request state machine. Every step attempt is logged and waits for a human decision.

    start ──► plan ──review──► identity ──review──► generate ──review──► completed (final.png)
                 │ accept: next step · adjust: new attempt of the same step · reject: stop
                 └ redo: re-run the same inputs · undo --to N: new branch after accepted log N

Branches are encoded with `parent_seq`: a fresh attempt points at the accepted log it builds on;
an adjust/redo attempt points at the attempt it derives from. The accepted chain is found by
walking parent links and keeping logs whose review decision is "accept".
"""
from __future__ import annotations

import traceback
from pathlib import Path

import logging

from . import config, turnaround
from .agent import Agent
from .assets import AssetError, Assets
from .steps import STEPS, Context, StepOutput, identity_main
from .workspace import Request, now


class ReviewError(Exception):
    pass


class Orchestrator:
    def __init__(self, agent: Agent | None = None):
        self.agent = agent or Agent()

    # ---- chain helpers -------------------------------------------------------------------------
    @staticmethod
    def _ancestors(req: Request, seq: int | None) -> list[dict]:
        out = []
        while seq is not None:
            entry = req.log(seq)
            out.append(entry)
            seq = entry.get("parent_seq")
        return out

    def chain(self, req: Request, head_seq: int | None) -> dict[str, dict]:
        """Accepted log per step name on the branch ending at head_seq (closest one wins)."""
        chain: dict[str, dict] = {}
        for e in self._ancestors(req, head_seq):
            if (e.get("review") or {}).get("decision") == "accept" and e["step"] not in chain:
                chain[e["step"]] = e
        return chain

    def accepted_seqs(self, req: Request, head_seq: int) -> list[int]:
        return sorted(e["seq"] for e in self.chain(req, head_seq).values())

    # ---- lifecycle -----------------------------------------------------------------------------
    @staticmethod
    def pipeline(req: Request) -> list[str]:
        return req.summary.get("pipeline") or list(config.PIPELINE)

    def start(self, prompt: str, identity_files: list = (), reuse: str | None = None,
              pose_files: list = (), pose_source: str = "2d", identity_asset: str | None = None,
              pose_asset: str | None = None) -> Request:
        req = self.create(prompt, identity_files, reuse, pose_files, pose_source, identity_asset, pose_asset)
        self.run_step(req, "plan", parent_seq=1)
        return req

    def create(self, prompt: str, identity_files: list = (), reuse: str | None = None,
               pose_files: list = (), pose_source: str = "2d", identity_asset: str | None = None,
               pose_asset: str | None = None) -> Request:
        """Create the request and its input log (fast). The plan step is run separately.
        pose_source "3d": the pose comes from the 3D scene step instead of a 2D skeleton.
        identity_asset / pose_asset: ids of saved global assets (identities/, poses/) to start from."""
        if pose_source not in ("2d", "3d"):
            raise ReviewError(f"pose_source must be 2d or 3d, not {pose_source!r}")
        if pose_source == "3d" and pose_files:
            raise ReviewError("a pose photo is copied as a 2D skeleton; use the 2D pose source with a photo")
        if pose_files and pose_asset:
            raise ReviewError("choose either a pose photo or a saved pose, not both")
        if identity_asset and (identity_files or reuse):
            raise ReviewError("choose either identity images or a saved identity, not both")
        assets = Assets()
        try:  # validate before anything is written
            id_rec = assets.get("identity", identity_asset) if identity_asset else None
            pose_rec = assets.get("pose", pose_asset) if pose_asset else None
        except AssetError as e:
            raise ReviewError(str(e))
        if pose_rec and pose_source == "3d" and pose_rec.get("pose_kind") != "scene":
            raise ReviewError("that saved pose is a 2D skeleton; a 3D-scene request needs a saved 3D scene")
        req = Request.create(prompt, pipeline=config.pipeline_for(pose_source))
        uploads = [req.ingest_file(p, kind="image", role="identity_upload") for p in identity_files]
        pose_uploads = [req.ingest_file(p, kind="image", role="pose_upload") for p in pose_files]
        reuse_link = self._resolve_reuse(reuse) if reuse else None
        id_use = pose_use = None
        if id_rec:
            got = assets.import_into(req, "identity", identity_asset)
            id_use = self._identity_asset_inputs(got)
            reuse_link = id_use["artifacts"][0]   # the plan sees it like a reused identity
        if pose_rec:
            pose_use = self._pose_asset_inputs(assets.import_into(req, "pose", pose_asset))
        ts = now()
        req.write_log({
            "seq": 1, "step": "input", "attempt": 1, "parent_seq": None, "derivation": "fresh",
            "started_at": ts, "finished_at": ts, "status": "recorded",
            "inputs": {"prompt": prompt, "identity_uploads": uploads, "reuse_identity": reuse_link,
                       "pose_uploads": pose_uploads, "pose_source": pose_source,
                       "identity_asset": id_use, "pose_asset": pose_use},
            "service": None, "agent": None,
            "outputs": {"artifacts": uploads + pose_uploads
                        + (id_use["artifacts"] if id_use else []) + (list(pose_use["artifacts"].values()) if pose_use else []),
                        "data": None}, "advisory": {}, "gpu_seconds": 0.0, "error": None,
            "review": {"decision": "accept", "feedback": None, "reviewer": "system", "at": ts,
                       "note": "request inputs are recorded, not reviewed"},
        })
        req.update_summary(accepted_chain=[1])
        return req

    # ---- request categories (2026-12-01, docs §3.0): one reviewed step per request ---------------------------------
    def create_category(self, category: str, prompt: str = "", files: list = (), identity_asset: str | None = None,
                        pose_asset: str | None = None, image_source: dict | None = None,
                        image_model: str | None = None) -> Request:
        """Validate the sources and record them (fast); `begin` then runs the step. Sources:
          identity  prompt and/or reference images (from disk, or a saved identity's image)
          pose      prompt and/or a saved 3D scene to edit (neither: a neutral body to pose by hand)
          generate  a saved identity + a saved pose (required), prompt optional (setting, style)
          refine / matte  one image: from disk, or from the library ({"kind", "id", "role"})"""
        if category not in config.CATEGORIES:
            raise ReviewError(f"unknown category {category!r}")
        if image_model and image_model not in config.GENERATE_MODELS:
            raise ReviewError(f"unknown image model {image_model!r}")
        prompt = (prompt or "").strip()
        assets = Assets()
        try:
            id_rec = assets.get("identity", identity_asset) if identity_asset else None
            pose_rec = assets.get("pose", pose_asset) if pose_asset else None
            img_rec = assets.get(image_source["kind"], image_source["id"]) if image_source else None
        except (AssetError, KeyError) as e:
            raise ReviewError(str(e))
        files = list(files)
        if category == "identity" and not (prompt or files or id_rec):
            raise ReviewError("describe the character, or give a reference image")
        if category == "pose" and pose_rec and pose_rec.get("pose_kind") != "scene":
            raise ReviewError("that saved pose is a 2D skeleton; poses are edited as 3D scenes")
        if category == "generate" and not (id_rec and pose_rec):
            raise ReviewError("choose a saved identity and a saved pose")
        if category in ("refine", "matte") and bool(files) == bool(img_rec):
            raise ReviewError("choose one image: from the library or from your disk")
        if category in ("refine", "matte") and len(files) > 1:
            raise ReviewError("one image per request")
        if image_source and image_source.get("role", "image") not in (img_rec or {}).get("files", {}):
            raise ReviewError(f"that {image_source['kind']} has no {image_source.get('role')!r} image")
        if category == "generate":   # titled by what is mixed; the prompt only adds setting / style
            label = f"{id_rec.get('label') or 'identity'} · {pose_rec.get('label') or 'pose'}"
        elif category in ("refine", "matte"):
            label = (img_rec or {}).get("label") or (Path(files[0]).name if files else "")
        else:
            label = prompt or (id_rec or pose_rec or {}).get("label") or ""
        req = Request.create(label or category, pipeline=config.category_pipeline(category), category=category)
        uploads = [req.ingest_file(p, kind="image", role="upload") for p in files]
        inputs: dict = {"category": category, "prompt": prompt, "uploads": uploads, "sources": {}}
        arts = list(uploads)
        if id_rec:
            got = assets.import_into(req, "identity", identity_asset)
            inputs["identity_asset"] = self._identity_asset_inputs(got)
            inputs["sources"]["identity"] = identity_asset
            arts += inputs["identity_asset"]["artifacts"]
        if pose_rec:
            inputs["pose_asset"] = self._pose_asset_inputs(assets.import_into(req, "pose", pose_asset))
            inputs["sources"]["pose"] = pose_asset
        if category == "identity":   # reference images: from disk, or a saved identity's image to build on
            inputs["identity_uploads"] = uploads or (inputs["identity_asset"]["artifacts"][:1] if id_rec else [])
        if img_rec:
            role = image_source.get("role") or "image"
            data = (assets.dir(image_source["kind"]) / img_rec["files"][role]).read_bytes()
            a = req.add_artifact(data, kind="image", source=f"asset:{image_source['kind']}",
                                 ext=img_rec["files"][role].rsplit(".", 1)[-1], role="upload") | {
                "asset_id": img_rec["id"], "asset_kind": image_source["kind"], "asset_role": role}
            inputs["uploads"] = [a]
            inputs["sources"]["image"] = {"kind": image_source["kind"], "id": img_rec["id"], "role": role}
            # the identity behind the image helps refine restore its face
            ident = img_rec["id"] if image_source["kind"] == "identity" else (img_rec.get("sources") or {}).get("identity")
            if ident:
                inputs["sources"]["identity"] = ident
            arts.append(a)
        ts = now()
        req.write_log({"seq": 1, "step": "input", "attempt": 1, "parent_seq": None, "derivation": "fresh",
                       "started_at": ts, "finished_at": ts, "status": "recorded", "inputs": inputs,
                       "service": None, "agent": None, "outputs": {"artifacts": arts, "data": None}, "advisory": {},
                       "gpu_seconds": 0.0, "error": None,
                       "review": {"decision": "accept", "feedback": None, "reviewer": "system", "at": ts,
                                  "note": "request inputs are recorded, not reviewed"}})
        req.update_summary(accepted_chain=[1], image_model=image_model or config.DRAFT_MODEL)
        return req

    def _source_log(self, req: Request, step: str, parent_seq: int, inputs: dict, artifacts: list, data=None,
                    agent: dict | None = None) -> int:
        """A source the reviewed step builds on (plan, saved identity / pose, input image), recorded as a log accepted
        by the system: the step finds it like an accepted earlier step."""
        seq, ts = req.next_seq(), now()
        req.write_log({"seq": seq, "step": step, "attempt": 1, "parent_seq": parent_seq, "derivation": "source",
                       "started_at": ts, "finished_at": now(), "status": "recorded",
                       "mode": inputs.get("mode"), "inputs": inputs, "service": None, "agent": agent,
                       "outputs": {"artifacts": artifacts, "data": data}, "advisory": {}, "gpu_seconds": 0.0,
                       "error": None, "traceback": None,
                       "review": {"decision": "accept", "feedback": None, "reviewer": "system", "at": ts,
                                  "note": "a source of this request, not reviewed"}})
        return seq

    def begin(self, req: Request) -> dict:
        """Record the sources a category request needs, then run its one reviewed step."""
        inp = req.log(1)["inputs"]
        cat, prompt, parent = inp["category"], inp.get("prompt") or "", 1
        try:
            if cat == "identity":
                refs = inp["identity_uploads"]
                images = [req.path_of(a).read_bytes() for a in refs]
                plan, info = self.agent.make_plan(
                    (prompt or "Keep this character exactly as in the image.") +
                    "\n(This request only builds the character: a neutral full-body identity; no target pose.)",
                    images, "reference" if images else "generated")
                plan["pose_description"] = "standing upright, arms relaxed at the sides"
                pa = req.add_artifact(plan, kind="plan", source="agent", role="plan")
                parent = self._source_log(req, "plan", parent, {"user_prompt": prompt}, [pa], plan, info)
            elif cat == "pose":
                pa = inp.get("pose_asset") or {}
                plan = {"title": prompt[:60] or pa.get("label") or "pose", "style": "", "pose_description": prompt or None,
                        "character_description": "", "generation_prompt": "", "identity_mode": "generated",
                        "identity_prompt": "", "notes": ""}
                parent = self._source_log(req, "plan", parent, {"user_prompt": prompt}, [], plan)
            elif cat == "generate":
                ida, pa = inp["identity_asset"], inp["pose_asset"]
                ident = req.path_of(ida["artifacts"][0]).read_bytes()
                text = ((prompt or "The character on a plain light-grey studio background, photorealistic studio photo.")
                        + f"\n(The character comes from a saved identity: {ida.get('description') or ida.get('label')}. "
                          f"The pose comes from a saved pose: {pa.get('label') or 'see the skeleton'}; it is applied "
                          f"by a skeleton, so describe the pose only briefly.)")
                plan, info = self.agent.make_plan(text, [ident], "reuse")
                art = req.add_artifact(plan, kind="plan", source="agent", role="plan")
                parent = self._source_log(req, "plan", parent, {"user_prompt": prompt}, [art], plan, info)
                views = list((ida.get("views") or {}).values())
                parent = self._source_log(req, "identity", parent, {"mode": "asset", "asset_id": ida["asset_id"]},
                                          ida["artifacts"] + views, {"mode": "asset", "asset_id": ida["asset_id"]})
                parent = self._source_log(req, "scene" if pa.get("pose_kind") == "scene" else "pose", parent,
                                          {"mode": "asset", "asset_id": pa["asset_id"], "label": pa.get("label")},
                                          self._pose_source_artifacts(req, pa))
            else:   # refine / matte: the image is the "generated" image the step works on
                img = {**inp["uploads"][0], "role": "candidate"}
                if inp["sources"].get("identity") and cat == "refine":
                    try:
                        got = Assets().import_into(req, "identity", inp["sources"]["identity"])
                        use = self._identity_asset_inputs(got)
                        parent = self._source_log(req, "identity", parent, {"mode": "asset", "asset_id": got["id"]},
                                                  use["artifacts"])
                    except AssetError:   # the identity was deleted since: refine without it
                        pass
                parent = self._source_log(req, "generate", parent, {"mode": "source", "source": inp["sources"].get("image")
                                                                    or "upload"}, [img])
        except Exception as e:   # a failed source shows as a failed attempt of the step, reviewable like any other
            logging.getLogger("ff.orchestrator").exception("sources of %s failed", req.id)
            return self._failed_start(req, config.CATEGORIES[cat], parent, e)
        return self.run_step(req, config.CATEGORIES[cat], parent_seq=parent)

    def _failed_start(self, req: Request, step: str, parent: int, e: Exception) -> dict:
        seq, ts = req.next_seq(), now()
        entry = {"seq": seq, "step": step, "attempt": 1, "parent_seq": parent, "derivation": "fresh", "started_at": ts,
                 "finished_at": ts, "status": "failed", "inputs": {}, "service": None, "agent": None,
                 "outputs": {"artifacts": [], "data": None}, "advisory": {}, "gpu_seconds": 0.0,
                 "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=6), "review": None}
        req.write_log(entry)
        req.update_summary(status="awaiting_review", current_step=step, current_seq=seq)
        return entry

    @staticmethod
    def _pose_source_artifacts(req: Request, pa: dict) -> list:
        """A saved pose as the artifacts of a pose / scene log (the generate step reads them by role)."""
        arts = []
        for role, a in pa["artifacts"].items():
            r = role if role != "image" else ("scene_render" if pa.get("pose_kind") == "scene" else "pose_preview")
            arts.append({**a, "role": r})
        arts.append(req.add_artifact({"pose": pa["pose"]}, kind="pose", source="asset:pose", role="pose"))
        if pa.get("scene"):
            arts.append(req.add_artifact({"scene": pa["scene"], "visibility": pa.get("visibility")}, kind="scene",
                                         source="asset:pose", role="scene"))
        return arts

    @staticmethod
    def _identity_asset_inputs(got: dict) -> dict:
        arts = got["artifacts"]
        refs = [{**arts["image"], "role": "identity_ref", "crop": "figure"}]
        if "face" in arts:
            refs.append({**arts["face"], "role": "identity_ref", "crop": "face"})
        rec = got["record"]
        views = {k[5:]: {**a, "role": "identity_view", "view": k[5:]} for k, a in arts.items() if k.startswith("view_")}
        return {"asset_id": got["id"], "artifacts": refs, "views": views or None, "label": rec.get("label"),
                "description": rec.get("description"), "generation_prompt": rec.get("generation_prompt")}

    @staticmethod
    def _pose_asset_inputs(got: dict) -> dict:
        rec, arts = got["record"], got["artifacts"]
        return {"asset_id": got["id"], "pose_kind": rec.get("pose_kind"), "pose": rec["pose"], "scene": rec.get("scene"),
                "label": rec.get("label"), "artifacts": arts}

    def _resolve_reuse(self, spec: str) -> dict:
        """'REQUEST_ID' (its accepted identity) or 'REQUEST_ID:UUID'."""
        rid, _, uid = spec.partition(":")
        other = Request(rid)
        for e in other.logs():
            if e["step"] == "identity" and (e.get("review") or {}).get("decision") == "accept":
                for a in e["outputs"]["artifacts"]:
                    if a.get("role") == "identity_ref" and (not uid or a["uuid"] == uid):
                        return {**a, "request_id": a.get("request_id", rid)}
        raise ReviewError(f"no accepted identity artifact {uid or ''} in request {rid}")

    def run_step(self, req: Request, name: str, *, parent_seq: int, previous: dict | None = None,
                 feedback: str | None = None, inputs: dict | None = None, derivation: str | None = None) -> dict:
        step = STEPS[name]
        ctx = Context(req, self.agent, chain=self.chain(req, parent_seq), previous=previous, feedback=feedback)
        seq = req.next_seq()
        attempt = 1 + sum(1 for e in req.logs() if e["step"] == name)
        derivation = derivation or ("redo" if inputs is not None else "adjust" if feedback else "fresh")
        req.update_summary(status="running", current_step=name, current_seq=seq)
        started, out, error, tb = now(), StepOutput(), None, None
        try:
            if inputs is None:
                inputs = step.build_inputs(ctx)
            out = step.execute(ctx, inputs)
        except Exception as e:  # the failure is logged and goes to review like any other result
            error, tb = f"{type(e).__name__}: {e}", traceback.format_exc(limit=6)
        entry = {
            "seq": seq, "step": name, "attempt": attempt, "parent_seq": parent_seq, "derivation": derivation,
            "started_at": started, "finished_at": now(),
            "status": "failed" if error else "awaiting_review",
            "mode": (out.data or {}).get("mode") if name == "identity" else None,
            "inputs": inputs or {},
            "service": out.service, "agent": out.agent,
            "outputs": {"artifacts": out.artifacts, "data": out.data},
            "advisory": out.advisory, "gpu_seconds": out.gpu_seconds,
            "error": error, "traceback": tb,
            "review": None,
        }
        req.write_log(entry)
        s = req.summary
        req.update_summary(status="awaiting_review", current_step=name, current_seq=seq,
                           gpu_seconds_total=round(s["gpu_seconds_total"] + out.gpu_seconds, 2))
        return entry

    # ---- review decisions ----------------------------------------------------------------------
    def _current(self, req: Request) -> dict:
        s = req.summary
        if s["status"] != "awaiting_review":
            raise ReviewError(f"request {req.id} is '{s['status']}', nothing to review")
        return req.log(s["current_seq"])

    def decide(self, req: Request, decision: str, feedback: str | None = None, reviewer: str = "user") -> dict | None:
        """Apply accept / reject / adjust to the attempt awaiting review. Returns the next log (if any)."""
        entry = self._current(req)
        step = STEPS[entry["step"]]
        if decision == "accept" and entry["status"] == "failed":
            raise ReviewError("a failed attempt can't be accepted: adjust, redo or reject it")
        if decision == "adjust":
            if not feedback:
                raise ReviewError("adjust needs feedback text")
            ctx = Context(req, self.agent, chain=self.chain(req, entry["parent_seq"]))
            if not step.adjustable(ctx):
                raise ReviewError(f"step '{entry['step']}' can't be adjusted in this mode "
                                  "(reference analysis arrives in phase 4): accept, reject or redo")
        if decision not in ("accept", "reject", "adjust"):
            raise ReviewError(f"unknown decision {decision!r}")
        review = {"decision": decision, "feedback": feedback, "reviewer": reviewer, "at": now()}
        pipeline = self.pipeline(req)
        last = pipeline.index(entry["step"]) == len(pipeline) - 1
        saveable = self._saveable(req, entry) if decision == "accept" and last else entry
        if decision == "accept" and ((entry["step"] in ("identity", "pose", "scene") and not req.summary.get("category"))
                                     or (req.summary.get("category") and last)):
            try:  # an accepted identity / pose / image becomes a global asset (identities/, poses/, images/)
                rec = Assets().from_log(req, saveable,
                                        self.chain(req, entry["seq"]).get("plan", {}).get("outputs", {}).get("data"))
                if rec:
                    review["saved_as"] = {"kind": rec["kind"], "id": rec["id"]}
            except Exception as e:  # never block an accept on the library
                logging.getLogger("ff.orchestrator").warning("could not save %s #%s as an asset: %s",
                                                             entry["step"], entry["seq"], e)
        req.set_review(entry["seq"], review)

        if decision == "reject":
            req.update_summary(status="rejected", current_step=None, current_seq=None,
                               rejected_at_seq=entry["seq"])
            return None
        if decision == "adjust":
            return self.run_step(req, entry["step"], parent_seq=entry["seq"], previous=entry, feedback=feedback)

        # accept
        chain = self.accepted_seqs(req, entry["seq"])
        idx = pipeline.index(entry["step"])
        if idx + 1 < len(pipeline):
            req.update_summary(accepted_chain=chain)
            return self.run_step(req, pipeline[idx + 1], parent_seq=entry["seq"])
        if entry["step"] in config.IDENTITY_VIEW_STEPS:   # an identity request's result is the character (front)
            final = identity_main(self.chain(req, entry["seq"])["identity"])
        else:
            final = next((a for a in entry["outputs"]["artifacts"] if a.get("role") == "final_candidate"),
                         next(a for a in entry["outputs"]["artifacts"] if a.get("kind") == "image"))
        path = req.write_final(final)
        package, sheet = self._write_package(req, saveable) if entry["step"] in config.IDENTITY_VIEW_STEPS else (None, None)
        req.update_summary(status="completed", accepted_chain=chain, current_step=None, current_seq=None,
                           final_artifact=final["uuid"], final_file=path.name, completed_at=now(),
                           final_package=package, final_sheet=sheet)
        return None

    @staticmethod
    def _write_package(req: Request, merged: dict) -> tuple[str, str]:
        """An identity request's download: the four views and the sheet, in one ZIP next to final.png."""
        import re
        import zipfile
        arts = merged["outputs"]["artifacts"]
        slug = re.sub(r"[^a-z0-9]+", "-", (req.summary.get("prompt") or "identity").lower()).strip("-")
        if len(slug) > 40:   # cut at a word boundary
            slug = slug[:41].rsplit("-", 1)[0]
        slug = slug or "identity"
        name = f"identity_{slug}.zip"
        with zipfile.ZipFile(req.dir / name, "w", zipfile.ZIP_STORED) as z:
            for v in ("front", "left", "back", "right"):
                a = next(x for x in arts if x.get("role") == "identity_view" and x.get("view") == v)
                z.writestr(f"{slug}_{v}.png", req.path_of(a).read_bytes())
            sheet = req.path_of(next(x for x in arts if x.get("role") == "identity_sheet"))
            z.writestr(f"{slug}_turnaround.png", sheet.read_bytes())
        return name, sheet.name

    def _saveable(self, req: Request, entry: dict) -> dict:
        """What goes to the library on the final accept. An identity request's last view: the accepted identity
        (front) with every accepted view of the branch, saved as one identity."""
        if entry["step"] not in config.IDENTITY_VIEW_STEPS:
            return entry
        chain = self.chain(req, entry["seq"])
        ident = chain["identity"]
        main = identity_main(ident)
        arts = [a for a in ident["outputs"]["artifacts"] if a.get("role") != "identity_view"]
        arts.append({**main, "role": "identity_view", "view": "front"})
        chain[entry["step"]] = entry   # the attempt being accepted is not marked accepted yet
        for s in config.IDENTITY_VIEW_STEPS:
            if s in chain:
                arts += [a for a in chain[s]["outputs"]["artifacts"] if a.get("role") == "identity_view"]
        views = {a["view"]: a for a in arts if a.get("role") == "identity_view"}
        if all(v in views for v in ("front", "left", "back", "right")):   # the four views in one image
            png = turnaround.sheet([req.path_of(views[v]).read_bytes() for v in ("front", "left", "back", "right")])
            arts.append(req.add_artifact(png, kind="image", source="turnaround", role="identity_sheet"))
        return {**ident, "seq": entry["seq"], "outputs": {**ident["outputs"], "artifacts": arts}}

    def edit_pose(self, req: Request, pose: dict, pose3d: dict, depth_png: bytes | None = None,
                  reviewer: str = "user") -> dict:
        """The reviewer edited the awaiting pose in the 3D editor: log it as a new pose attempt."""
        entry = self._current(req)
        if entry["step"] != "pose":
            raise ReviewError("the 3D editor edits the pose step only")
        req.set_review(entry["seq"], {"decision": "edit", "feedback": "edited in the 3D pose editor",
                                      "reviewer": reviewer, "at": now()})
        src = next((a for a in entry["outputs"]["artifacts"] if a.get("role") == "pose_source"), None)
        inputs = {"mode": "edited", "edited_from": entry["seq"], "pose": pose, "pose3d": pose3d,
                  "source": {**src, "request_id": src.get("request_id", req.id)} if src else None}
        if depth_png:  # rendered by the editor from its mannequin: a user input, stored like an upload
            inputs["depth"] = req.add_artifact(depth_png, kind="image", source="pose_editor", role="depth_upload")
        return self.run_step(req, "pose", parent_seq=entry["seq"], previous=entry, inputs=inputs, derivation="edit")

    def edit_scene(self, req: Request, scene: dict, reviewer: str = "user") -> dict:
        """The reviewer edited the awaiting scene in the 3D editor: log it as a new scene attempt."""
        entry = self._current(req)
        if entry["step"] != "scene":
            raise ReviewError("the 3D scene editor edits the scene step only")
        req.set_review(entry["seq"], {"decision": "edit", "feedback": "edited in the 3D scene editor",
                                      "reviewer": reviewer, "at": now()})
        prev = entry.get("inputs") or {}
        inputs = {"mode": "edited", "edited_from": entry["seq"], "base": scene, "ops": [], "request_text": None,
                  "width": prev.get("width", config.SCENE_SIZE[0]), "height": prev.get("height", config.SCENE_SIZE[1])}
        return self.run_step(req, "scene", parent_seq=entry["seq"], previous=entry, inputs=inputs, derivation="edit")

    def use_asset(self, req: Request, kind: str, asset_id: str, reviewer: str = "user") -> dict:
        """Replace the attempt awaiting review with a saved identity or pose (a new attempt, derivation 'asset')."""
        entry = self._current(req)
        want = {"identity": ("identity",), "pose": ("pose", "scene")}.get(kind, ())
        if entry["step"] not in want:
            raise ReviewError(f"a saved {kind} can replace the {'/'.join(want)} step, not '{entry['step']}'")
        assets = Assets()
        try:
            rec = assets.get(kind, asset_id)
        except AssetError as e:
            raise ReviewError(str(e))
        if entry["step"] == "scene" and rec.get("pose_kind") != "scene":
            raise ReviewError("that saved pose is a 2D skeleton; the scene step needs a saved 3D scene")
        req.set_review(entry["seq"], {"decision": "replace", "feedback": f"replaced with saved {kind} {asset_id}",
                                      "reviewer": reviewer, "at": now()})
        got = assets.import_into(req, kind, asset_id)
        prev = entry.get("inputs") or {}
        if kind == "identity":
            use = self._identity_asset_inputs(got)
            inputs = {"mode": "asset", "asset_id": asset_id, "artifacts": use["artifacts"],
                      **({"views": use["views"]} if use.get("views") else {}),
                      "generation_prompt": self._prompt_for_identity(req, entry, use)}
        elif entry["step"] == "scene":
            inputs = {"mode": "asset", "asset_id": asset_id, "base": rec["scene"], "ops": [], "request_text": None,
                      "width": prev.get("width", config.SCENE_SIZE[0]), "height": prev.get("height", config.SCENE_SIZE[1])}
        else:
            inputs = {"mode": "asset", **self._pose_asset_inputs(got)}
        return self.run_step(req, entry["step"], parent_seq=entry["parent_seq"], previous=entry, inputs=inputs,
                             derivation="asset")

    def _prompt_for_identity(self, req: Request, entry: dict, use: dict) -> str | None:
        """A different character now comes from the reference image: rewrite the generation prompt's character."""
        plan = self.chain(req, entry["parent_seq"]).get("plan", {}).get("outputs", {}).get("data") or {}
        prompt = (entry.get("inputs") or {}).get("generation_prompt") or plan.get("generation_prompt")
        if not prompt:
            return use.get("generation_prompt")
        rev, info = self.agent.revise_prompt(
            "generate", prompt,
            "The character is now a different person, shown in the reference image"
            + (f" ({use['description']})" if use.get("description") else "")
            + ". Replace the description of the person's appearance (face, hair, body, outfit) with that; keep the "
              "pose, framing, background and style exactly.", plan)
        return rev["prompt"] if info.get("engine") == "local" else prompt

    def inpaint(self, req: Request, mask_png: bytes, instruction: str, method: str | None = None,
                reviewer: str = "user", model: str | None = None) -> dict:
        """Area edit of the identity or generate attempt awaiting review: only the masked area changes. Logged as a
        new attempt (derivation 'inpaint') that keeps the previous attempt's inputs, so Adjust/Redo and the next
        steps behave as before."""
        import random
        entry = self._current(req)
        if entry["step"] not in ("identity", "generate", *config.IDENTITY_VIEW_STEPS):
            raise ReviewError("area edits work on the identity (and its views) and generate steps")
        if entry["status"] == "failed":
            raise ReviewError("this attempt failed; there is no image to edit")
        arts = entry["outputs"]["artifacts"]
        if entry["step"] == "identity":
            refs = [a for a in arts if a.get("role") == "identity_ref"]
            base = next((a for a in refs if a.get("crop") in (None, "figure", "original")), refs[0] if refs else None)
        else:
            base = next((a for a in arts if a.get("role") in ("candidate", "identity_view")), None)
        if base is None:
            raise ReviewError("no image to edit in this attempt")
        instruction = instruction.strip()
        if not instruction:
            raise ReviewError("describe the change for the selected area")
        # the area editor's choice, else the model of the attempt being edited; checked before anything is recorded
        old = entry.get("inputs") or {}
        model = model or (old.get("params") or {}).get("model") or old.get("model") or req.summary.get("image_model") \
            or config.DRAFT_MODEL
        if model not in config.GENERATE_MODELS:
            raise ReviewError(f"unknown model '{model}'")
        if model == "flux2" and (method or config.INPAINT_METHOD) == "inpaint":
            raise ReviewError("'Regenerate the area from scratch' needs Qwen-Image's ControlNet; with FLUX.2 use the "
                              "default crop-and-edit (untick the box)")
        req.set_review(entry["seq"], {"decision": "inpaint", "feedback": instruction, "reviewer": reviewer, "at": now()})
        mask = req.add_artifact(mask_png, kind="image", source="reviewer", role="inpaint_mask")
        prev = dict(entry.get("inputs") or {})
        prev.pop("inpaint", None)
        inputs = {**prev, "mode": "inpaint", "previous_mode": prev.get("mode") if prev.get("mode") not in ("inpaint", "views")
                  else prev.get("previous_mode"),
                  "inpaint": {"base": {**base, "request_id": base.get("request_id", req.id)}, "mask": mask,
                              "instruction": instruction, "method": method or config.INPAINT_METHOD,
                              "seed": random.randrange(2**31),
                              # the area editor's choice, else the model of the attempt being edited
                              "model": model}}

        if inputs["inpaint"]["method"] == "inpaint":   # masked generation wants a description, not an instruction
            inputs["inpaint"]["text"] = self.agent.area_description(instruction)
        if entry["step"] == "identity":   # what the identity shows is what generate uses: same change in the prompt
            plan = self.chain(req, entry["parent_seq"]).get("plan", {}).get("outputs", {}).get("data") or {}
            gen = prev.get("generation_prompt") or plan.get("generation_prompt")
            if gen:
                rev, info = self.agent.revise_prompt(
                    "generate", gen, f"Apply this change to the character's appearance: {instruction}. Keep the pose, "
                                     f"framing, background and style exactly.", plan)
                if info.get("engine") == "local":
                    inputs["generation_prompt"] = rev["prompt"]
        return self.run_step(req, entry["step"], parent_seq=entry["seq"], previous=entry, inputs=inputs,
                             derivation="inpaint")

    def new_views(self, req: Request, reviewer: str = "user") -> dict:
        """Generate the identity's turnaround views again with other seeds; the identity image stays as it is.
        Logged as a new attempt (derivation 'views') that keeps the previous attempt's inputs."""
        import random
        entry = self._current(req)
        if entry["step"] in config.IDENTITY_VIEW_STEPS:   # one view: the same view with another seed
            req.set_review(entry["seq"], {"decision": "views", "feedback": "another seed", "reviewer": reviewer,
                                          "at": now()})
            prev = {k: v for k, v in (entry.get("inputs") or {}).items() if k not in ("inpaint", "previous_mode")}
            if not prev.get("identity"):   # a failed attempt may have no inputs: build them fresh
                return self.run_step(req, entry["step"], parent_seq=entry["seq"], derivation="seed")
            inputs = {**prev, "mode": "generated", "seed": random.randrange(2**31)}
            return self.run_step(req, entry["step"], parent_seq=entry["seq"], previous=entry, inputs=inputs,
                                 derivation="seed")
        if entry["step"] != "identity" or "view_left" in self.pipeline(req):
            raise ReviewError("turnaround views belong to the identity step")
        if entry["status"] == "failed":
            raise ReviewError("this attempt failed; there is no identity image yet")
        refs = [a for a in entry["outputs"]["artifacts"] if a.get("role") == "identity_ref"]
        if not any(a.get("crop") != "face" for a in refs):
            raise ReviewError("only a face crop is used: there is no full figure to turn around")
        req.set_review(entry["seq"], {"decision": "views", "feedback": "new turnaround views", "reviewer": reviewer,
                                      "at": now()})
        prev = dict(entry.get("inputs") or {})
        prev.pop("inpaint", None)
        inputs = {**prev, "mode": "views", "previous_mode": prev.get("mode") if prev.get("mode") not in ("inpaint", "views")
                  else prev.get("previous_mode"),
                  "keep": [{**a, "request_id": a.get("request_id", req.id)} for a in refs],
                  "new_views": random.randrange(1, 2**31)}
        return self.run_step(req, "identity", parent_seq=entry["seq"], previous=entry, inputs=inputs,
                             derivation="views")

    def redo(self, req: Request, reviewer: str = "user") -> dict:
        """Re-run the attempt awaiting review with exactly the same inputs (same seed)."""
        entry = self._current(req)
        req.set_review(entry["seq"], {"decision": "redo", "feedback": None, "reviewer": reviewer, "at": now()})
        same = entry["inputs"] or None  # a failed attempt may have no inputs: rebuild them
        if entry.get("interrupted") and same is None:   # a first attempt that was cut off: start that step afresh
            return self.run_step(req, entry["step"], parent_seq=entry["seq"], previous=None, derivation="redo")
        return self.run_step(req, entry["step"], parent_seq=entry["seq"], previous=entry, inputs=same,
                             derivation="redo")

    def recover(self, req: Request, reviewer: str = "user") -> dict:
        """A request left 'running' by a stop (the console or its workstation was stopped mid-step, 2026-12-03):
        nothing was written for the attempt that was running. Record it as a failed attempt (an 'interrupted' note
        with the action that started it) and put the request back under review, so Redo / Adjust / Undo / going back
        to an earlier attempt work again. The caller makes sure no step of this request is really running."""
        s = req.summary
        if s["status"] != "running":
            raise ReviewError(f"request {req.id} is '{s['status']}', not stalled")
        seq, step = s.get("current_seq"), s.get("current_step")
        logs = req.logs()
        if seq and any(e["seq"] == seq for e in logs):   # the attempt was written; only the summary missed it
            req.update_summary(status="awaiting_review")
            return req.log(seq)
        # the attempt whose decision started the cut-off one: the last reviewed log before it
        parent = max((e for e in logs if e.get("review") is not None and (not seq or e["seq"] < seq)),
                     key=lambda e: e["seq"], default=None)
        rv = (parent or {}).get("review") or {}
        decision = rv.get("decision")
        same_step = parent is not None and parent["step"] == step
        seq = seq or req.next_seq()
        entry = {
            "seq": seq, "step": step, "attempt": 1 + sum(1 for e in logs if e["step"] == step),
            "parent_seq": parent["seq"] if parent else None,
            "derivation": decision if same_step and decision in ("adjust", "redo", "model", "inpaint", "views") else "fresh",
            "started_at": s.get("updated_at"), "finished_at": now(), "status": "failed",
            # the previous attempt's inputs, so Redo / Adjust have something to build on; empty for a first attempt
            "inputs": dict(parent.get("inputs") or {}) if same_step else {},
            "service": None, "agent": None, "outputs": {"artifacts": [], "data": None}, "advisory": {},
            "gpu_seconds": 0.0, "traceback": None, "review": None,
            "error": "Interrupted: the step stopped before it finished (the console or the workstation's services were "
                     "stopped while it ran), so nothing was produced.",
            "interrupted": {"decision": decision, "feedback": rv.get("feedback"), "note": rv.get("note"),
                            "recovered_at": now(), "reviewer": reviewer},
        }
        req.write_log(entry)
        req.update_summary(status="awaiting_review", current_step=step, current_seq=seq)
        return entry

    # Steps whose attempts generate or edit an image, and so can be re-run on another image model.
    MODEL_STEPS = ("identity", "pose", "generate", "refine", *config.IDENTITY_VIEW_STEPS)

    @staticmethod
    def model_applies(entry: dict) -> str | None:
        """None if the attempt under review can be re-run on another image model, else why not."""
        inp = entry.get("inputs") or {}
        if entry["step"] not in Orchestrator.MODEL_STEPS:
            return "this step doesn't generate an image"
        if not inp:
            return "this attempt has no inputs to re-run (it failed early)"
        mode = inp.get("mode")
        if entry["step"] == "identity" and mode in ("reuse", "asset"):
            return "a saved identity is used as it is (no generation)"
        if entry["step"] == "pose" and mode in ("reference", "asset", "edited"):
            return "this skeleton comes from a photo, a saved pose or the 3D editor (no generation)"
        if entry["step"] == "refine" and not inp.get("regions"):
            return "refine was skipped (nothing generated)"
        return None

    def rerun_model(self, req: Request, model: str, reviewer: str = "user") -> dict:
        """Re-run the attempt under review on another image model: same inputs (prompt, seed, pose, identity, area
        edit), so the results can be compared side by side. Each is its own attempt; Revisit goes back to any."""
        if model not in config.GENERATE_MODELS:
            raise ReviewError(f"unknown model '{model}'")
        entry = self._current(req)
        why = self.model_applies(entry)
        if why:
            raise ReviewError(why)
        inp = dict(entry["inputs"])
        if "params" in inp:
            inp["params"] = {**inp["params"], "model": model}
        else:
            inp["model"] = model
        if inp.get("mode") == "inpaint":
            if model == "flux2" and inp["inpaint"].get("method") == "inpaint":
                raise ReviewError("'Regenerate the area from scratch' needs Qwen-Image's ControlNet; FLUX.2 can only "
                                  "do the default crop-and-edit")
            inp["inpaint"] = {**inp["inpaint"], "model": model}
        req.set_review(entry["seq"], {"decision": "redo", "feedback": None, "reviewer": reviewer, "at": now(),
                                      "note": f"re-run on {model}"})
        return self.run_step(req, entry["step"], parent_seq=entry["seq"], previous=entry, inputs=inp,
                             derivation="model")

    def revisit(self, req: Request, seq: int, reviewer: str = "user") -> dict:
        """Go back to an earlier attempt: it is under review again, as a new log that copies its result (no GPU
        run; logs stay append-only). It hangs under the original's parent, so it sees exactly the original's
        context (the steps accepted before it on its branch); accept / adjust / redo / area edit then continue from that attempt."""
        s = req.summary
        if s["status"] == "rejected":
            raise ReviewError("a rejected request is closed; start a new request instead")
        if s["status"] == "running":
            raise ReviewError("a step is still running")
        target = req.log(seq)
        if target["step"] not in self.pipeline(req) or target.get("derivation") == "source":
            raise ReviewError(f"#{seq} is not a reviewed attempt of this request's steps")
        if target["status"] == "failed":
            raise ReviewError(f"#{seq} failed; there is no result to go back to")
        if s["status"] == "awaiting_review" and s.get("current_seq") == seq:
            raise ReviewError(f"#{seq} is already the attempt under review")
        if s["status"] == "awaiting_review":
            req.set_review(s["current_seq"], {"decision": "abandoned", "feedback": None, "reviewer": reviewer,
                                              "at": now(), "note": f"went back to #{seq}"})
        if s["status"] == "completed":
            (req.dir / s["final_file"]).unlink(missing_ok=True)  # the artifact itself stays in intermediates/
            if s.get("final_package"):
                (req.dir / s["final_package"]).unlink(missing_ok=True)
        copy = {k: target.get(k) for k in ("step", "attempt", "mode", "inputs", "service", "agent", "outputs",
                                           "advisory")}
        entry = {**copy, "seq": req.next_seq(), "parent_seq": target["parent_seq"], "derivation": "revisit", "revisit_of": seq,
                 "started_at": now(), "finished_at": now(), "status": "awaiting_review", "gpu_seconds": 0.0,
                 "error": None, "traceback": None, "review": None}
        req.write_log(entry)
        req.update_summary(status="awaiting_review", current_step=entry["step"], current_seq=entry["seq"],
                           accepted_chain=self.accepted_seqs(req, target["parent_seq"]), final_artifact=None, final_file=None,
                           final_package=None, final_sheet=None, completed_at=None)
        return entry

    def undo(self, req: Request, to_seq: int, reviewer: str = "user") -> dict:
        """Start a new branch after accepted log `to_seq`: the step after it runs again."""
        s = req.summary
        if s["status"] == "rejected":
            raise ReviewError("a rejected request is closed; start a new request instead")
        if s["status"] == "running":
            raise ReviewError("a step is still running")
        target = req.log(to_seq)
        if to_seq not in s["accepted_chain"]:
            raise ReviewError(f"#{to_seq} is not on the accepted chain {s['accepted_chain']}")
        nxt = "plan" if target["step"] == "input" else None
        if nxt is None:
            pipeline = self.pipeline(req)
            idx = pipeline.index(target["step"])
            if idx + 1 >= len(pipeline):
                raise ReviewError(f"#{to_seq} is the last step; nothing after it to redo")
            nxt = pipeline[idx + 1]
        if s["status"] == "awaiting_review":
            req.set_review(s["current_seq"], {"decision": "abandoned", "feedback": None, "reviewer": reviewer,
                                              "at": now(), "note": f"undo to #{to_seq}"})
        if s["status"] == "completed":
            final = req.dir / s["final_file"]
            final.unlink(missing_ok=True)  # the artifact itself stays in intermediates/
            if s.get("final_package"):
                (req.dir / s["final_package"]).unlink(missing_ok=True)
        req.update_summary(accepted_chain=self.accepted_seqs(req, to_seq), final_artifact=None, final_file=None, final_package=None, final_sheet=None,
                           completed_at=None, status="in_progress")
        return self.run_step(req, nxt, parent_seq=to_seq)
