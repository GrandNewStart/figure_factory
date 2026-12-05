"""Pipeline steps. Each step turns a context into inputs, then executes those inputs.

    build_inputs(ctx)          -> inputs for a fresh attempt (or an adjusted one, using ctx.feedback)
    execute(ctx, inputs)       -> StepOutput (artifacts + structured data + service info)

Splitting the two makes "redo" exact: a redo re-executes the logged inputs unchanged.
"""
from __future__ import annotations

import base64
import io
import json
import random
import re
from dataclasses import dataclass, field

from PIL import Image

from . import advisory, client, config, scene_jobs, turnaround
from .agent import Agent
from .workspace import Request


@dataclass
class Context:
    req: Request
    agent: Agent
    chain: dict[str, dict]            # accepted log per step name on the current branch (+ "input")
    previous: dict | None = None      # the attempt being adjusted / redone
    feedback: str | None = None       # reviewer feedback for an adjust

    def accepted(self, step: str) -> dict:
        return self.chain[step]

    @property
    def plan(self) -> dict | None:
        p = self.chain.get("plan")
        return p["outputs"]["data"] if p else None


@dataclass
class StepOutput:
    artifacts: list[dict] = field(default_factory=list)
    data: dict | None = None
    service: dict | None = None
    agent: dict | None = None
    advisory: dict = field(default_factory=dict)
    gpu_seconds: float = 0.0
    mode: str | None = None


class Step:
    name = ""

    def build_inputs(self, ctx: Context) -> dict:
        raise NotImplementedError

    def execute(self, ctx: Context, inputs: dict) -> StepOutput:
        raise NotImplementedError

    def adjustable(self, ctx: Context) -> bool:
        return True


def _seed(prev_inputs: dict | None, new: bool) -> int:
    if prev_inputs and not new and prev_inputs.get("params", {}).get("seed") is not None:
        return prev_inputs["params"]["seed"]
    return random.randrange(2**31)


def _attempt_model(inputs: dict | None) -> str | None:
    """The image model an attempt used: `params.model` (most steps) or `model` (turnaround views)."""
    if not inputs:
        return None
    return inputs.get("model") or (inputs.get("params") or {}).get("model")


def _model(ctx: Context, prev_inputs: dict | None) -> str:
    """Image model for a new attempt (owner request 2026-12-03: choose the model for every generation): the
    previous attempt's (a switch on the card stays for Adjust / Redo), else the request's default (New request),
    else Turbo."""
    return _attempt_model(prev_inputs) or ctx.req.summary.get("image_model") or config.DRAFT_MODEL


def character(ctx: Context, inputs: dict | None = None) -> dict:
    """The character as the identity step left it: {"description", "style"}. Starts as the plan's character
    description and style; the reviewer's identity adjustments override them (kept in the identity inputs), so later
    steps follow the adjusted character instead of the original request. `inputs`: an identity attempt's inputs
    (default: the accepted identity on this branch)."""
    if inputs is None:
        inputs = (ctx.chain.get("identity") or {}).get("inputs") or {}
    c, plan = inputs.get("character") or {}, ctx.plan or {}
    return {"description": c.get("description") or plan.get("character_description") or "",
            "style": c.get("style") or plan.get("style") or ""}


# ---- character sheet (the identity image's prompt, as JSON) --------------------------------------------------------
# The identity image's prompt is a JSON character sheet that the local LLM rebuilds from the whole history (request,
# plan, every identity adjustment; later entries win), so adjustments can't leave contradictions behind (seen: "A
# photorealistic portrait ... Style: anime." drew a photo). Shot and background are fixed by code.
IDENTITY_SHOT = {"shot": "full-body front view, standing upright, arms relaxed at the sides, neutral expression, "
                         "looking at the camera, the whole body in frame",
                 "background": "plain light-grey studio background, even soft lighting"}


def sheet_prompt(sheet: dict, before: dict | None = None, after: dict | None = None) -> str:
    return json.dumps({**(before or {}), **sheet, **(after or {})}, ensure_ascii=False)


def sheet_character(sheet: dict) -> dict:
    """{"description", "style"} in prose, for the steps that still take prose (refine, saved identities, views)."""
    who = " ".join(x for x in (sheet.get("age"), sheet.get("ethnicity"), sheet.get("sex")) if x)
    parts = [who, sheet.get("features"), f"wearing {sheet['outfit']}" if sheet.get("outfit") else ""]
    parts += [f"{k}: {v}" for k, v in sheet.items() if k not in ("style", "sex", "age", "ethnicity", "features", "outfit")]
    return {"description": "; ".join(x for x in parts if x), "style": sheet.get("style") or ""}


def _history(ctx: Context, prev: dict | None) -> list[dict]:
    """The character's history as of the attempt being adjusted (a fresh one for a first attempt). Older logs
    without one: request + plan + what the earlier attempts left (their prompt, or their image edits)."""
    if prev and prev.get("character_history"):
        return list(prev["character_history"])
    plan, inp = ctx.plan or {}, (ctx.chain.get("input") or {}).get("inputs") or {}
    h = [{"source": "request", "text": inp["prompt"]}] if inp.get("prompt") else []
    h.append({"source": "plan", "text": " ".join(x for x in (plan.get("character_description"),
                                                             f"Style: {plan['style']}." if plan.get("style") else "") if x)})
    if prev:
        if prev.get("mode") == "generated" and prev.get("prompt"):
            h.append({"source": "adjusted prompt", "text": prev["prompt"]})
        h += [{"source": "adjust", "text": e} for e in prev.get("edits") or [] if e != prev.get("initial_edit")]
    return h


def _execute_inpaint(ctx: Context, inputs: dict, role: str, identity: bytes | None = None,
                     extra: dict | None = None) -> tuple[dict, StepOutput]:
    """Area edit (docs §3.7): the workstation changes only the masked area of `inpaint.base`."""
    ip = inputs["inpaint"]
    r = client.inpaint(ctx.req.path_of(ip["base"]).read_bytes(), ctx.req.path_of(ip["mask"]).read_bytes(),
                       ip.get("text") or ip["instruction"], identity=identity, method=ip.get("method", "edit"),
                       seed=ip.get("seed", 0), model=ip.get("model") or _attempt_model(inputs) or config.DRAFT_MODEL)
    art = ctx.req.add_artifact(r["png"], kind="image", source=f"inpaint:{ip.get('method', 'edit')}", role=role) | (extra or {})
    ov = ctx.req.add_artifact(r["overlay_png"], kind="image", source="inpaint", role="inpaint_overlay")
    meta = r["meta"]
    out = StepOutput(artifacts=[art, ov], data={"mode": "inpaint", "instruction": ip["instruction"]},
                     advisory={"inpaint": {k: meta.get(k) for k in ("method", "box", "mask_area_pct")}},
                     gpu_seconds=meta.get("gpu_seconds", 0) or 0,
                     service={"endpoint": "/inpaint", "host": client.hosts_used(), "meta": meta},
                     mode=meta.get("vram_mode"))
    return art, out


# ---- 1. plan -------------------------------------------------------------------------------------
class PlanStep(Step):
    name = "plan"

    def build_inputs(self, ctx: Context) -> dict:
        inp = ctx.accepted("input")["inputs"]
        out = {"user_prompt": inp["prompt"], "identity_uploads": inp.get("identity_uploads", []),
               "reuse_identity": inp.get("reuse_identity"), "has_pose_photo": bool(inp.get("pose_uploads"))}
        if ctx.previous is not None:
            out["previous_plan"] = ctx.previous["outputs"]["data"]
            out["feedback"] = ctx.feedback
        return out

    def execute(self, ctx: Context, inputs: dict) -> StepOutput:
        sources = list(inputs["identity_uploads"]) + ([inputs["reuse_identity"]] if inputs.get("reuse_identity") else [])
        images = [ctx.req.path_of(a).read_bytes() for a in sources]
        mode = "reference" if inputs["identity_uploads"] else "reuse" if inputs.get("reuse_identity") else "generated"
        prompt = inputs["user_prompt"] + ("\n(The user also supplied a pose photo; the pose will be copied "
                                          "from it, so pose_description should just summarise the pose.)"
                                          if inputs.get("has_pose_photo") else "")
        plan, info = ctx.agent.make_plan(prompt, images, mode, inputs.get("previous_plan"), inputs.get("feedback"))
        art = ctx.req.add_artifact(plan, kind="plan", source="agent", role="plan")
        return StepOutput(artifacts=[art], data=plan, agent=info,
                          service={"endpoint": None, "host": "mac", "engine": info.get("engine")})


# ---- 2. identity ---------------------------------------------------------------------------------
class IdentityStep(Step):
    name = "identity"

    def adjustable(self, ctx: Context) -> bool:
        return ctx.plan["identity_mode"] in ("generated", "reference")

    def build_inputs(self, ctx: Context) -> dict:
        plan, inp = ctx.plan, ctx.accepted("input")["inputs"]
        mode = plan["identity_mode"]
        if mode == "reference":
            return self._reference_inputs(ctx, inp)
        if mode == "reuse":
            if inp.get("identity_asset"):   # a saved identity (identities/), copied into this request
                a = inp["identity_asset"]
                return {"mode": "asset", "asset_id": a["asset_id"], "artifacts": a["artifacts"],
                        **({"views": a["views"]} if a.get("views") else {})}
            return {"mode": mode, "artifacts": [inp["reuse_identity"]]}
        prev = ctx.previous["inputs"] if ctx.previous else None
        gen_prompt = (prev or {}).get("generation_prompt") or plan["generation_prompt"]
        history, sheet, info, new_seed = _history(ctx, prev), (prev or {}).get("character_sheet"), None, False
        adjusting = prev is not None and bool(ctx.feedback)
        if adjusting:
            history.append({"source": "adjust", "text": ctx.feedback.strip()})
        if sheet is None or adjusting:   # rebuilt from the whole history, not patched: later entries win
            b, info = ctx.agent.build_character(history, gen_prompt, current=sheet, fallback=character(ctx, prev or {}))
            sheet = b["character"]
            if adjusting:   # a first attempt keeps the reviewed plan's generation prompt
                gen_prompt, new_seed = b["generation_prompt"], b["new_seed"]
            info = {**info, "rationale": b["rationale"]}
        w, h = config.IDENTITY_SIZE
        out = {"mode": mode, "prompt": sheet_prompt(sheet, after=IDENTITY_SHOT),
               "character_sheet": sheet, "character_history": history,
               # carried to the generate step, so a character change made here reaches it
               "generation_prompt": gen_prompt, "character": sheet_character(sheet),
               "params": {"model": _model(ctx, prev), "seed": _seed(prev, new_seed), "width": w, "height": h}}
        if info:
            out["agent_revision"] = info
        return out

    def _reference_inputs(self, ctx: Context, inp: dict) -> dict:
        """Uploaded identity. Adjust feedback either picks the person/crop (rules below) or changes the character's
        appearance: the agent turns it into an edit instruction for the current identity image (edits stack
        attempt by attempt) and applies the same change to the generation prompt."""
        prev = ctx.previous["inputs"] if ctx.previous else {}
        fb = (ctx.feedback or "").lower()
        select = prev.get("select", "largest")
        for word in ("left", "right", "center", "largest"):
            if word in fb:
                select = word
        use = prev.get("use", "figure+face")
        if "face only" in fb or "only the face" in fb:
            use = "face"
        elif any(w in fb for w in ("original", "whole image", "full image", "uncropped")):
            use = "original"
        elif "figure" in fb or "body" in fb:
            use = "figure+face"
        gen_prompt = prev.get("generation_prompt") or ctx.plan["generation_prompt"]
        edits, base, edit, info, new_seed = list(prev.get("edits", [])), prev.get("base"), prev.get("edit"), None, False
        char = character(ctx, prev)
        history, sheet = _history(ctx, prev or None), prev.get("character_sheet")
        rebuild = sheet is None   # first attempt, or an older log without a sheet
        sheet_image, crop_changed, adjusted = None, False, False   # sheet_image: fills what the history leaves open
        initial_edit = prev.get("initial_edit")   # the requested character's difference from the upload
        if ctx.previous is None and char["description"]:
            # First attempt: the request may describe the character differently from the upload (outfit, hair,
            # body...). Apply that difference to the identity image now, so this step shows the character the
            # generate step will draw, instead of the plain upload.
            rev, info = ctx.agent.revise_reference_identity(
                gen_prompt, "Make the person in the image match the requested character. Change only what differs; "
                            "if the image already matches, change nothing.",
                ctx.req.path_of(inp["identity_uploads"][0]).read_bytes(), char["description"], char["style"],
                first=True)
            sheet_image = ctx.req.path_of(inp["identity_uploads"][0]).read_bytes()
            info = {**info, "rationale": rev["rationale"]}
            edit = initial_edit = rev["edit_instruction"].strip() or None
            if edit:
                edits, gen_prompt = [edit], rev["generation_prompt"]
        elif ctx.previous is not None and ctx.feedback:
            crop_changed = (select, use) != (prev.get("select", "largest"), prev.get("use", "figure+face"))
            current = self._identity_image(ctx.previous, "figure+face" if prev.get("standardize") else use) \
                if not crop_changed else None
            history.append({"source": "adjust", "text": ctx.feedback.strip()})
            rev, info = ctx.agent.revise_reference_identity(
                gen_prompt, ctx.feedback, ctx.req.path_of(current).read_bytes() if current else None,
                char["description"], char["style"])
            info = {**info, "rationale": rev["rationale"]}
            new_seed = rev["new_seed"]
            edit = rev["edit_instruction"].strip() or None
            # The generation prompt only changes together with the image: what the identity step shows is
            # what the generate step uses (a prompt-only change surfaced first in the generated image).
            if edit or crop_changed:
                gen_prompt = rev["generation_prompt"]
                rebuild = adjusted = True
                sheet_image = ctx.req.path_of(current).read_bytes() if current else None
            if crop_changed:  # a different person/crop starts again from the upload: every edit so far (the
                # requested character's difference and the reviewer's adjustments) is applied again, then the new one
                base = None
                edits = [e for e in edits + [edit] if e]
                edit = " ".join(e.rstrip(".") + "." for e in edits) or None
            else:  # edit what the reviewer is looking at
                base = current
                if edit:
                    edits.append(edit)
        if rebuild:   # the sheet (the standard front image's prompt) follows the appearance changes
            b, binfo = ctx.agent.build_character(history, gen_prompt, image=sheet_image,
                                                 current=None if crop_changed else sheet, fallback=char)
            sheet = b["character"]
            if adjusted:
                gen_prompt = b["generation_prompt"]
            info = {**(info or {}), "character_sheet": {**binfo, "rationale": b["rationale"]}}
        if sheet:
            char = sheet_character(sheet)
        standardize = prev.get("standardize", True) if prev else True
        if any(w in fb for w in ("keep the photo", "photo as is", "as it is", "don't regenerate", "do not regenerate")):
            standardize = False
        elif any(w in fb for w in ("standard front", "regenerate the front", "front image")):
            standardize = True
        out = {"mode": "reference", "artifacts": inp["identity_uploads"], "select": select, "use": use,
               "standardize": standardize,
               "generation_prompt": gen_prompt, "character": char,
               "character_sheet": sheet, "character_history": history,
               "base": base, "edit": edit, "edits": edits, "initial_edit": initial_edit,
               "params": {"model": _model(ctx, prev), "seed": _seed(prev or None, new_seed)}}
        if info:
            out["agent_revision"] = info
        return out

    @staticmethod
    def _identity_image(log: dict, use: str) -> dict | None:
        """The image an appearance edit applies to: the full figure (or the face / original when that is used)."""
        refs = [a for a in log["outputs"]["artifacts"] if a.get("role") == "identity_ref"]
        if not refs:
            return None
        want = "face" if use == "face" else ("original" if use == "original" else "figure")
        return next((r for r in refs if r.get("crop") == want), refs[0])

    def _edit_image(self, ctx: Context, src: bytes, instruction: str, seed: int, model: str) -> tuple[bytes, dict]:
        img = Image.open(io.BytesIO(src))
        area = config.IDENTITY_SIZE[0] * config.IDENTITY_SIZE[1]
        scale = (area / (img.width * img.height)) ** 0.5
        w, h = (max(256, int(round(v * scale / 32)) * 32) for v in (img.width, img.height))  # API: multiples of 32
        prompt = IDENTITY_EDIT_TEMPLATE.format(instruction=instruction.rstrip("."))
        return client.generate(prompt=prompt, references=[src], width=w, height=h, seed=seed, model=model)

    def _execute_reference(self, ctx: Context, inputs: dict) -> StepOutput:
        """Uploaded identity. From the upload (a first attempt, or another person/crop): crop it, apply the requested
        character's difference, then — `standardize` — generate the standard front image (full body, standing, plain
        studio background) with that crop as the reference; the crops stay logged as role identity_source. Later
        appearance edits change the image under review."""
        out = self._execute_reference_crops(ctx, {**inputs, "use": "figure+face"} if inputs.get("standardize") and
                                            inputs.get("base") is not None else inputs)
        if not inputs.get("standardize"):
            return out
        if inputs.get("base") is not None:   # an edit of the standard front image: it stays the standard front
            out.data = {**(out.data or {}), "standardized": True}
            return out
        return self._standardize(ctx, inputs, out)

    def _standardize(self, ctx: Context, inputs: dict, out: StepOutput) -> StepOutput:
        refs = [a for a in out.artifacts if a.get("role") == "identity_ref"]
        src = next((a for a in refs if a.get("crop") in ("figure", "original")), refs[0] if refs else None)
        if src is None:
            raise RuntimeError("no person found in the reference image to build the front image from")
        char = character(ctx, inputs)   # the adjusted character, not only the original request
        desc = char["description"]
        sheet = inputs.get("character_sheet")
        prompt = sheet_prompt(sheet, before={"subject": "the person in the reference image"},
                              after={"view": turnaround.VIEW_TEXT["front"], "pose": turnaround.STAND,
                                     "framing": "full body in frame", "background": "plain light-grey studio background"}) \
            if sheet else None   # older logs: the prose prompt
        g = turnaround.generate_views(ctx.req.path_of(src).read_bytes(), desc, int(inputs["params"]["seed"]),
                                      views=["front"], model=_attempt_model(inputs), style=char["style"],
                                      prompt=prompt)["front"]
        if "error" in g:
            raise RuntimeError(f"standard front image: {g['error']}")
        front = ctx.req.add_artifact(g["png"], kind="image", source="identity_front", role="identity_ref") | {"crop": "figure"}
        arts = [front]
        try:   # the face crop of the image the generate step will see
            again = client.identity_analyze(g["png"], "largest")
            if again.get("face"):
                arts.append(ctx.req.add_artifact(again["face"], kind="image", source="identity_analyze",
                                                 role="identity_ref") | {"crop": "face"})
        except client.ServiceError as e:
            out.advisory["note"] = f"no face crop of the front image: {e}"
        sources = [{**a, "role": "identity_source"} for a in out.artifacts if a.get("role") == "identity_ref"]
        out.artifacts = arts + sources + [a for a in out.artifacts if a.get("role") not in ("identity_ref",)]
        out.gpu_seconds = round(out.gpu_seconds + g.get("gpu_seconds", 0), 2)
        out.data = {**(out.data or {}), "standardized": True}
        out.advisory["front"] = {"seed": g["seed"], "from": src.get("crop"), "description": desc,
                                 **({"prompt": prompt} if prompt else {})}
        out.service = {"endpoint": (out.service or {}).get("endpoint", "") + " + /generate (standard front)",
                       "host": client.hosts_used(), "front_meta": g.get("meta"),
                       **{k: v for k, v in (out.service or {}).items() if k not in ("endpoint", "host")}}
        out.mode = (g.get("meta") or {}).get("vram_mode") or out.mode
        return out

    def _execute_reference_crops(self, ctx: Context, inputs: dict) -> StepOutput:
        upload, use, edit = inputs["artifacts"][0], inputs["use"], inputs.get("edit")
        data = {"mode": "reference", "use": use, "edits": inputs.get("edits", [])}
        if use == "original" and not edit:
            return StepOutput(artifacts=[{**a, "role": "identity_ref", "crop": "original"} for a in inputs["artifacts"]],
                              data=data, service={"endpoint": None, "host": "mac"})
        base = inputs.get("base")
        if base is not None and not edit:  # nothing to change (e.g. a redo of an attempt with no edit)
            return StepOutput(artifacts=[{**a, "role": "identity_ref"} for a in
                                         ([base] if use != "figure+face" else self._siblings(ctx, base))],
                              data=data, service={"endpoint": None, "host": "mac"},
                              advisory={"warning": "no appearance change to apply; the identity is unchanged"})
        adv: dict = {}
        gpu, meta = 0.0, None
        if base is None:  # start from the upload: crop it (unless the whole image is used)
            if use == "original":
                src_art, analyzed = {**upload, "crop": "original"}, None
            else:
                analyzed = client.identity_analyze(ctx.req.path_of(upload).read_bytes(), inputs["select"])
                adv = {"warnings": analyzed["warnings"], **analyzed["info"]}
                if analyzed["warnings"]:
                    adv["warning"] = "; ".join(analyzed["warnings"])
                src_art = None
            if not edit:
                return StepOutput(artifacts=self._store_crops(ctx, analyzed, use, upload), data=data, advisory=adv,
                                  service={"endpoint": "/identity/analyze", "host": client.hosts_used()})
            if src_art is None:  # edit the crop the reviewer will see; the unedited crops stay logged
                crops = self._store_crops(ctx, analyzed, use, upload)
                src_art = next((c for c in crops if c.get("crop") == ("face" if use == "face" else "figure")), crops[0])
                pre_edit = [{**c, "role": "identity_pre_edit"} for c in crops]
            else:
                pre_edit = []
            base = src_art
        else:
            pre_edit = []
        # apply this attempt's appearance edit to the base image
        edited, meta = self._edit_image(ctx, ctx.req.path_of(base).read_bytes(), edit, inputs["params"]["seed"],
                                        _attempt_model(inputs) or config.DRAFT_MODEL)
        gpu = meta.get("gpu_seconds", 0)
        crop_kind = base.get("crop", "figure")
        if use == "figure+face":  # re-derive the face crop from the edited figure so both stay consistent
            again = client.identity_analyze(edited, "largest")
            arts = self._store_crops(ctx, again, use, None)
            if not any(a.get("crop") == "figure" for a in arts):
                arts = [ctx.req.add_artifact(edited, kind="image", source="identity_edit", role="identity_ref")
                        | {"crop": "figure"}] + [a for a in arts if a.get("crop") == "face"]
        else:
            arts = [ctx.req.add_artifact(edited, kind="image", source="identity_edit", role="identity_ref")
                    | {"crop": crop_kind}]
        adv["edit"] = edit
        return StepOutput(artifacts=arts + pre_edit, data=data, advisory=adv, gpu_seconds=gpu,
                          service={"endpoint": "/generate (edit) + /identity/analyze", "host": client.hosts_used(),
                                   "models": [meta.get("model")], "meta": meta}, mode=meta.get("vram_mode"))

    def _store_crops(self, ctx: Context, r: dict | None, use: str, upload: dict | None) -> list[dict]:
        arts = []
        if r and r["figure"] and use == "figure+face":
            arts.append(ctx.req.add_artifact(r["figure"], kind="image", source="identity_analyze",
                                             role="identity_ref") | {"crop": "figure"})
        if r and r["face"]:
            arts.append(ctx.req.add_artifact(r["face"], kind="image", source="identity_analyze",
                                             role="identity_ref") | {"crop": "face"})
        if not arts and upload is not None:  # nothing usable found: fall back to the upload itself
            arts = [{**upload, "role": "identity_ref", "crop": "original"}]
        return arts

    @staticmethod
    def _siblings(ctx: Context, base: dict) -> list[dict]:
        """For a redo without an edit: the previous attempt's identity refs, unchanged."""
        refs = [a for a in (ctx.previous or {}).get("outputs", {}).get("artifacts", []) if a.get("role") == "identity_ref"]
        return refs or [base]

    def execute(self, ctx: Context, inputs: dict) -> StepOutput:
        out = self._execute_main(ctx, inputs)
        staged = "view_left" in (ctx.req.summary.get("pipeline") or [])   # identity requests: one view per step
        if config.IDENTITY_VIEWS and inputs.get("views") is not False and not staged:
            self._add_views(ctx, inputs, out)
        return out

    def _add_views(self, ctx: Context, inputs: dict, out: StepOutput) -> None:
        """Turnaround views of the identity image this attempt shows (role identity_view, "view": front / left /
        back / right). Kept apart from identity_ref: generate keeps using only the identity image(s)."""
        main = next((a for a in out.artifacts if a.get("role") == "identity_ref" and a.get("crop") != "face"), None)
        if main is None:
            out.advisory["views_note"] = "no turnaround views: only a face crop is used as the identity"
            return
        given = inputs.get("views") if isinstance(inputs.get("views"), dict) else None
        if given is None and ctx.previous is not None:   # same identity image as the attempt before (e.g. a redo
            # that changed nothing): keep its views instead of generating them again
            prev_arts = (ctx.previous.get("outputs") or {}).get("artifacts") or []
            prev_main = next((a for a in prev_arts if a.get("role") == "identity_ref" and a.get("crop") != "face"), None)
            same_seed = inputs.get("new_views") == (ctx.previous.get("inputs") or {}).get("new_views")   # e.g. a redo
            same_model = _attempt_model(inputs) == _attempt_model(ctx.previous.get("inputs"))   # a model switch redraws
            if prev_main and prev_main.get("file") == main.get("file") and same_seed and same_model:
                given = {a["view"]: a for a in prev_arts if a.get("role") == "identity_view"} or None
        if given:   # a saved identity's views, or unchanged ones
            out.artifacts += [{**a, "role": "identity_view", "view": v} for v, a in given.items()]
            return
        image = ctx.req.path_of(main).read_bytes()
        desc, info = ctx.agent.describe_appearance(image)
        char = character(ctx, inputs)
        desc = desc or char["description"]
        style, sinfo = ctx.agent.image_style(image)   # the views copy the image, so they take its actual style
        style = style or char["style"]
        seed = (inputs.get("params") or {}).get("seed") or inputs.get("seed") or random.randrange(2 ** 31)
        if inputs.get("new_views"):
            seed = inputs["new_views"]
        got = turnaround.generate_views(image, desc, int(seed), model=_attempt_model(inputs), style=style)
        report, bad = {"description": desc, "style": style, "describe": info, "style_check": sinfo}, []
        for v in turnaround.VIEWS:
            g = got.get(v) or {"error": "not generated"}
            out.gpu_seconds += g.get("gpu_seconds", 0)
            if "error" in g:
                bad.append(f"{v} view failed ({g['error']})")
                report[v] = {k: g[k] for k in ("error", "tries") if k in g}
                continue
            out.artifacts.append(ctx.req.add_artifact(g["png"], kind="image", source="turnaround",
                                                      role="identity_view") | {"view": v})
            report[v] = {k: g[k] for k in ("seed", "tries", "facing", "facing_ok")}
            if g.get("facing_ok") is False:
                bad.append(f"the {v} view faces {g.get('facing') or 'an unclear direction'}")
        out.advisory["views"] = report
        if bad:
            w = "turnaround: " + "; ".join(bad) + " (use “New views” to try other seeds)"
            out.advisory["warning"] = "; ".join(x for x in (out.advisory.get("warning"), w) if x)

    def _execute_main(self, ctx: Context, inputs: dict) -> StepOutput:
        if inputs["mode"] == "views":   # only new turnaround views: the identity image(s) stay as they were
            return StepOutput(artifacts=[{**a, "role": "identity_ref"} for a in inputs["keep"]],
                              data={"mode": "views", "previous_mode": inputs.get("previous_mode")},
                              service={"endpoint": None, "host": "mac"})
        if inputs["mode"] == "inpaint":   # area edit of the identity image; the face crop follows the edited figure
            art, out = _execute_inpaint(ctx, inputs, "identity_ref", extra={"crop": "figure"})
            if inputs.get("use", "figure+face") == "figure+face" and inputs.get("previous_mode") == "reference":
                try:
                    again = client.identity_analyze(ctx.req.path_of(art).read_bytes(), "largest")
                    if again.get("face"):
                        out.artifacts.insert(1, ctx.req.add_artifact(again["face"], kind="image", source="identity_analyze",
                                                                     role="identity_ref") | {"crop": "face"})
                except client.ServiceError as e:
                    out.advisory["note"] = f"face crop not re-derived: {e}"
            return out
        if inputs["mode"] == "reference":
            return self._execute_reference(ctx, inputs)
        if inputs["mode"] in ("reuse", "asset"):
            # No generation: a saved identity (copied into this request) or, for older requests, an accepted
            # identity image linked from another request.
            arts = [{**a, "role": "identity_ref"} for a in inputs["artifacts"]]
            data = {"mode": inputs["mode"], **({"asset_id": inputs["asset_id"]} if inputs.get("asset_id") else {})}
            return StepOutput(artifacts=arts, data=data, service={"endpoint": None, "host": "mac"})
        png, meta = client.generate(prompt=inputs["prompt"], **inputs["params"])
        art = ctx.req.add_artifact(png, kind="image", source="generated", role="identity_ref")
        return StepOutput(artifacts=[art], data={"mode": "generated"}, gpu_seconds=meta.get("gpu_seconds", 0),
                          service={"endpoint": "/generate", "host": client.hosts_used(),
                                   "models": [meta.get("model")], "meta": meta}, mode=meta.get("vram_mode"))


# ---- 2b. turnaround views, one reviewed step each (identity requests) -------------------------------
def identity_main(log: dict) -> dict | None:
    """The full-figure identity image of an identity log (the character's front)."""
    refs = [a for a in log["outputs"]["artifacts"] if a.get("role") == "identity_ref"]
    return next((a for a in refs if a.get("crop") != "face"), None)


class ViewStep(Step):
    """One turnaround view (left / back / right) of the accepted identity image: identity image as reference + a
    standing skeleton turned to the view (ff/turnaround.py). Adjust adds the reviewer's note to the prompt and keeps
    the seed; "Try another seed" keeps everything else."""

    def __init__(self, view: str):
        self.view = view
        self.name = f"view_{view}"

    def build_inputs(self, ctx: Context) -> dict:
        ident = ctx.chain.get("identity")
        main = identity_main(ident) if ident else None
        if main is None:
            raise ValueError("no full-figure identity image to turn around (only a face crop was accepted)")
        prev = (ctx.previous or {}).get("inputs") or {}
        desc, info, style, sinfo, revision = prev.get("description"), None, prev.get("style"), None, None
        if desc is None:   # described once, by the first view; later views reuse it
            desc = next((ctx.chain[s]["inputs"].get("description") for s in config.IDENTITY_VIEW_STEPS
                         if s in ctx.chain and ctx.chain[s]["inputs"].get("description")), None)
        if desc is None:
            desc, info = ctx.agent.describe_appearance(ctx.req.path_of(main).read_bytes())
            desc = desc or character(ctx)["description"]
        if style is None:   # the identity image's actual style (its prompt may say otherwise); found once, reused
            style = next((ctx.chain[s]["inputs"].get("style") for s in config.IDENTITY_VIEW_STEPS
                          if s in ctx.chain and ctx.chain[s]["inputs"].get("style")), None)
        if style is None:
            style, sinfo = ctx.agent.image_style(ctx.req.path_of(main).read_bytes())
            style = style or character(ctx)["style"]
        notes = list(prev.get("notes") or [])
        if ctx.feedback:   # the feedback revises the appearance and the style (a note alone lost to the style)
            rev, rinfo = ctx.agent.revise_view(desc, style, ctx.feedback.strip())
            if rev is not None:
                desc, style = rev["description"].strip() or desc, rev["style"].strip() or style
                revision = {**rinfo, "rationale": rev["rationale"]}
            else:
                notes.append(ctx.feedback.strip())
        seed = prev.get("seed") if ctx.feedback and prev.get("seed") is not None else random.randrange(2 ** 31)
        return {"mode": "generated", "view": self.view, "identity": {**main, "request_id": main.get("request_id", ctx.req.id)},
                "description": desc, "notes": notes, "seed": seed, "model": _model(ctx, prev), "style": style,
                **({"describe": info} if info else {}), **({"style_check": sinfo} if sinfo else {}),
                **({"agent_revision": revision} if revision else {})}

    def execute(self, ctx: Context, inputs: dict) -> StepOutput:
        if inputs.get("mode") == "inpaint":
            _, out = _execute_inpaint(ctx, inputs, "identity_view", extra={"view": self.view})
            return out
        image = ctx.req.path_of(inputs["identity"]).read_bytes()
        desc = "; ".join(x for x in [inputs.get("description") or ""] + list(inputs.get("notes") or []) if x)
        g = turnaround.generate_views(image, desc, int(inputs["seed"]), views=[self.view],
                                      model=_attempt_model(inputs), style=inputs.get("style"))[self.view]
        if "error" in g:
            raise RuntimeError(f"{self.view} view: {g['error']}")
        art = ctx.req.add_artifact(g["png"], kind="image", source="turnaround", role="identity_view") | {"view": self.view}
        report = {k: g[k] for k in ("seed", "tries", "facing", "facing_ok")}
        out = StepOutput(artifacts=[art], data={"mode": "generated", "view": self.view}, advisory={"view": report},
                         gpu_seconds=g.get("gpu_seconds", 0),
                         service={"endpoint": "/generate", "host": client.hosts_used(), "meta": g.get("meta")},
                         mode=(g.get("meta") or {}).get("vram_mode"))
        if g.get("facing_ok") is False:
            out.advisory["warning"] = (f"the {self.view} view faces {g.get('facing') or 'an unclear direction'} "
                                       "(use “Try another seed”)")
        return out


IDENTITY_EDIT_TEMPLATE = ("Edit image 1: {instruction}. Keep everything else exactly the same: the person's face, "
                          "identity, age, body shape, pose, framing, lighting and background. Only make the "
                          "requested change.")


# ---- 3. pose -------------------------------------------------------------------------------------
POSE_TEMPLATE = ("Full-body photo of an adult person in plain, close-fitting grey clothes, {pose}. The whole body is "
                 "in frame, including both hands and feet. Plain light-grey studio background, even lighting.")


class PoseStep(Step):
    """Target pose as a DWPose skeleton. Source: the user's pose photo, or a quick generic figure rendered
    from the plan's pose description. The reviewer judges the skeleton overlaid on its source."""
    name = "pose"

    def adjustable(self, ctx: Context) -> bool:
        return not ctx.accepted("input")["inputs"].get("pose_uploads")  # a photo's pose is what it is

    def build_inputs(self, ctx: Context) -> dict:
        inp = ctx.accepted("input")["inputs"]
        if ctx.previous is None and inp.get("pose_asset"):   # a saved pose (poses/), copied into this request
            return {"mode": "asset", **inp["pose_asset"]}
        uploads = inp.get("pose_uploads") or []
        if uploads:
            return {"mode": "reference", "artifacts": uploads[:1]}
        prev = ctx.previous["inputs"] if ctx.previous else None
        if prev is not None and not prev.get("prompt"):  # e.g. adjusting a pose edited in 3D: start from the text again
            prev = {**prev, "prompt": None}
        prompt = (prev or {}).get("prompt") or POSE_TEMPLATE.format(pose=ctx.plan["pose_description"].rstrip("."))
        info, new_seed = None, False
        if ctx.previous is not None and ctx.feedback:
            rev, info = ctx.agent.revise_prompt("pose (generic figure used only to extract a skeleton)", prompt,
                                                ctx.feedback, ctx.plan)
            prompt, new_seed = rev["prompt"], rev["new_seed"]
            info = {**info, "rationale": rev["rationale"]}
        w, h = config.POSE_SIZE
        out = {"mode": "generated", "prompt": prompt,
               "params": {"model": _model(ctx, prev), "seed": _seed(prev, new_seed), "width": w, "height": h}}
        if info:
            out["agent_revision"] = info
        return out

    def execute(self, ctx: Context, inputs: dict) -> StepOutput:
        arts, gpu, service = [], 0.0, {"host": client.hosts_used()}
        if inputs["mode"] == "asset":   # saved pose: its skeleton and preview, nothing to detect
            a, pose = inputs["artifacts"], inputs["pose"]
            arts = [{**a.get("pose_overlay", a["image"]), "role": "pose_overlay"}, {**a["control"], "role": "control"},
                    ctx.req.add_artifact({"pose": pose}, kind="pose", source=f"asset:pose", role="pose")]
            person = (pose.get("people") or [{}])[0]
            seen = lambda key: sum(1 for p in person.get(key) or [] if p[2] >= 0.3)
            return StepOutput(artifacts=arts, data={"mode": "asset", "asset_id": inputs["asset_id"], "people": 1},
                              advisory={"people_detected": 1, "skeleton": [{
                                  "body_points": seen("body"), "hand_points": seen("left_hand") + seen("right_hand"),
                                  "face_points": seen("face")}]},
                              service={"endpoint": None, "host": "mac"})
        if inputs["mode"] == "edited":  # skeleton from the 3D editor: render it, nothing to detect
            pose = inputs["pose"]
            bg = ctx.req.path_of(inputs["source"]).read_bytes() if inputs.get("source") else None
            skel = client.pose_render(pose, pose["width"], pose["height"])
            overlay = client.pose_render(pose, pose["width"], pose["height"], background=bg) if bg else skel
            arts = [ctx.req.add_artifact(overlay, kind="image", source="pose_editor", role="pose_overlay"),
                    ctx.req.add_artifact(skel, kind="image", source="pose_editor", role="control"),
                    ctx.req.add_artifact({"pose": pose}, kind="pose", source="pose_editor", role="pose"),
                    ctx.req.add_artifact({"pose3d": inputs["pose3d"]}, kind="pose3d", source="pose_editor", role="pose3d")]
            if inputs.get("depth"):
                arts.append({**inputs["depth"], "role": "depth_control"})
            person = pose["people"][0]
            seen = lambda key: sum(1 for p in person.get(key) or [] if p[2] >= 0.3)
            return StepOutput(artifacts=arts, data={"mode": "edited", "people": 1},
                              advisory={"people_detected": 1, "skeleton": [{
                                  "body_points": 18, "hand_points": seen("left_hand") + seen("right_hand"),
                                  "face_points": seen("face")}]},
                              service={"endpoint": "/pose/render", "host": client.hosts_used()})
        if inputs["mode"] == "reference":
            src_desc = {**inputs["artifacts"][0], "role": "pose_source"}
            src = ctx.req.path_of(src_desc).read_bytes()
        else:
            src, meta = client.generate(prompt=inputs["prompt"], **inputs["params"])
            src_desc = ctx.req.add_artifact(src, kind="image", source="generated", role="pose_source")
            gpu, service["meta"] = meta.get("gpu_seconds", 0), meta
        r = client.pose_extract(src)
        people = r["summary"]["people"]
        advisory = {"people_detected": people, "skeleton": r["summary"]["detail"]}
        if people != 1:
            advisory["warning"] = f"{people} people detected; the first (most confident) is used" if people \
                else "no person detected: adjust the pose or use another photo"
        arts = [src_desc,
                ctx.req.add_artifact(r["overlay_png"], kind="image", source="dwpose", role="pose_overlay"),
                ctx.req.add_artifact(r["skeleton_png"], kind="image", source="dwpose", role="control"),
                ctx.req.add_artifact({"pose": r["pose"]}, kind="pose", source="dwpose", role="pose")]
        service.update(endpoint="/pose/extract" if inputs["mode"] == "reference" else "/generate + /pose/extract")
        return StepOutput(artifacts=arts, data={"mode": inputs["mode"], "people": people}, advisory=advisory,
                          gpu_seconds=gpu, service=service)



# ---- 3b. scene (3D-scene requests: replaces the pose step) ----------------------------------------
def _scene_output(req: Request, entry: dict) -> tuple[dict | None, bytes | None]:
    """The final scene JSON and the shaded render of a scene attempt."""
    arts = entry["outputs"]["artifacts"]
    sc = next((a for a in arts if a.get("role") == "scene"), None)
    rd = next((a for a in arts if a.get("role") == "scene_render"), None)
    scene = json.loads(req.path_of(sc).read_text())["scene"] if sc else None
    return scene, (req.path_of(rd).read_bytes() if rd else None)


class SceneStep(Step):
    """Target pose from a posed SMPL-X body and a camera (requests with pose_source "3d").

    A fresh attempt starts from the neutral pose; the local LLM turns the plan's pose description into pose-edit
    operations. Adjust turns the reviewer's feedback into operations on the previous attempt's scene (the LLM sees
    its render). "Edit in 3D" saves a hand-edited scene as a new attempt. The browser renders every attempt
    (ff/scene_jobs.py): the exact skeleton, depth/normal/silhouette maps, a shaded render and per-part visibility.
    The vision LLM then compares the render with the request (advisory only)."""
    name = "scene"

    def build_inputs(self, ctx: Context) -> dict:
        w, h = config.SCENE_SIZE
        saved = ctx.accepted("input")["inputs"].get("pose_asset")
        text = (ctx.plan or {}).get("pose_description")
        if ctx.previous is None and saved and saved.get("scene"):   # a saved 3D scene (poses/): render it again
            if text and (ctx.req.summary.get("category") == "pose"):   # POSE request: edit it with the prompt
                # the LLM sees the saved pose (its render) and builds on it; without the image it started over (reset)
                prev_img = (saved.get("artifacts") or {}).get("image")
                hist = saved["scene"].get("history") or []
                ops, info = ctx.agent.pose_ops(
                    text, image=ctx.req.path_of(prev_img).read_bytes() if prev_img else None, history=hist,
                    current_ops=[op for h in hist for op in (h.get("operations") or [])])
                return {"mode": "asset_edit", "asset_id": saved["asset_id"], "base": saved["scene"],
                        "ops": ops["operations"], "request_text": text, "width": w, "height": h,
                        "agent_revision": {**info, "rationale": ops["rationale"]}}
            return {"mode": "asset", "asset_id": saved["asset_id"], "base": saved["scene"], "ops": [],
                    "request_text": None, "width": w, "height": h}
        if ctx.previous is None and not text:   # POSE request without a prompt: a neutral body to pose by hand
            return {"mode": "manual", "base": None, "ops": [], "request_text": None, "width": w, "height": h}
        prev_scene = _scene_output(ctx.req, ctx.previous)[0] if ctx.previous is not None else None
        if ctx.previous is None or (prev_scene is None and not (ctx.previous.get("inputs") or {}).get("ops")):
            # fresh, or a redo of an attempt that failed before it had any inputs: start from the plan again
            desc = ctx.plan["pose_description"]
            ops, info = ctx.agent.pose_ops(desc, fresh=True)
            return {"mode": "text", "base": None, "ops": ops["operations"], "request_text": desc, "width": w,
                    "height": h, "agent_revision": {**info, "rationale": ops["rationale"]}}
        base, render = _scene_output(ctx.req, ctx.previous)
        prev = ctx.previous["inputs"]
        w, h = prev.get("width", w), prev.get("height", h)
        if not ctx.feedback:
            return {**prev}
        ops, info = ctx.agent.pose_ops(ctx.feedback, image=render, history=(base or {}).get("history"))
        return {"mode": "adjust", "base": base, "ops": ops["operations"], "request_text": ctx.feedback,
                "width": w, "height": h, "agent_revision": {**info, "rationale": ops["rationale"]}}

    def execute(self, ctx: Context, inputs: dict) -> StepOutput:
        """Render; when the vision LLM says the render misses the request, its complaint goes back to the LLM as a
        correction and the scene is rendered again (up to config.SCENE_CHECK_ROUNDS times). Every earlier render is
        kept (role `scene_render_round`); the review shows the last one and the rounds in the advisory."""
        W, H = inputs["width"], inputs["height"]
        add = lambda data, role, kind="image": ctx.req.add_artifact(data, kind=kind, source="scene_editor", role=role)
        text = inputs.get("request_text")
        desc = ((ctx.plan or {}).get("pose_description") or text) if text else None
        fb = text if inputs["mode"] in ("adjust", "asset_edit") else None
        base, ops = inputs.get("base"), inputs.get("ops") or []
        history_add = [{"text": text, "operations": ops}] if text else []
        rounds, arts_rounds, agent_info, verdict = [], [], None, None
        for k in range(1 + (config.SCENE_CHECK_ROUNDS if text else 0)):
            r = scene_jobs.queue.render({"scene": base, "ops": ops, "width": W, "height": H})
            imgs = {key: base64.b64decode(v) for key, v in r["images"].items()}
            if not text:
                break
            verdict, agent_info = ctx.agent.check_scene(imgs["render"], desc, fb)
            if verdict is None or verdict["matches"] or k == config.SCENE_CHECK_ROUNDS:
                break
            # the render misses the request: keep it, and ask for a correction on top of it
            arts_rounds.append(add(imgs["render"], "scene_render_round") | {"round": k})
            fix = f"{fb or desc}\n\nThe current render does not match yet: {verdict['problems']} Fix that."
            so_far = [op for h in history_add for op in h["operations"]]
            corr, cinfo = ctx.agent.pose_ops(fix, image=imgs["render"], history=(r["scene"].get("history") or []) + history_add,
                                             current_ops=so_far)
            rounds.append({"round": k, "problems": verdict["problems"], "correction": corr["operations"],
                           "rationale": corr.get("rationale"), "engine": cinfo.get("engine")})
            if not corr["operations"]:
                break
            history_add.append({"text": f"correction: {verdict['problems']}", "operations": corr["operations"]})
            base, ops = r["scene"], corr["operations"]
        pose, scene, vis = r["pose"], r["scene"], r["visibility"]
        if history_add:
            # the rendered scene carries the base scene's history; add this attempt's request and its corrections
            scene["history"] = (scene.get("history") or []) + history_add
        skel = client.pose_render(pose, W, H)
        overlay = client.pose_render(pose, W, H, background=imgs["render"])
        arts = [add(overlay, "pose_overlay"), add(imgs["render"], "scene_render"), add(skel, "control"),
                add(imgs["depth"], "depth_map"), add(imgs["normal"], "normal_map"), add(imgs["mask"], "body_mask"),
                add({"pose": pose}, "pose", "pose"), add({"scene": scene, "visibility": vis}, "scene", "scene")] + arts_rounds
        cam = scene["camera"]
        adv: dict = {"visibility": {key: v["state"] for key, v in vis.items()},
                     "camera": {"type": cam["type"], "focal_mm": cam.get("focal_mm"), "frame": cam.get("frame")}}
        if r.get("op_notes"):
            adv["op_notes"] = r["op_notes"]
        if verdict is not None:
            adv["render_check"] = verdict
        if rounds:
            adv["corrections"] = rounds
        data = {"mode": inputs["mode"], "operations": len(inputs.get("ops") or []), "gender": scene["model"]["gender"],
                "correction_rounds": len(rounds)}
        return StepOutput(artifacts=arts, data=data, advisory=adv, agent=agent_info,
                          service={"endpoint": "browser render (body3d.js) + /pose/render", "host": client.hosts_used()})

# ---- 4. generate (identity references + ControlNet pose) ------------------------------------------
def _grey(png: bytes) -> bytes:
    from PIL import ImageOps
    buf = io.BytesIO()
    ImageOps.grayscale(Image.open(io.BytesIO(png))).convert("RGB").save(buf, "PNG")
    return buf.getvalue()


def _mannequin_left(result: bytes, grey_render: bytes, mask: bytes) -> float:
    """Share of the body (scene mask) where the result still has the grey render's pixels (strategy B leftovers)."""
    size = (112, 144)
    r = Image.open(io.BytesIO(grey_render)).convert("L").resize(size)
    g = Image.open(io.BytesIO(result)).convert("RGB").resize(size)
    m = Image.open(io.BytesIO(mask)).convert("L").resize(size)
    rp, gp, mp = r.load(), g.load(), m.load()
    n = k = 0
    for y in range(size[1]):
        for x in range(size[0]):
            if mp[x, y] > 128:
                n += 1
                c = gp[x, y]
                if max(c) - min(c) < 12 and abs(sum(c) / 3 - rp[x, y]) < 14:   # grey and close to the render
                    k += 1
    return round(k / max(n, 1), 3)


# 3D scenes, strategy B: Qwen-Image-2.1 edits the shaded render (image 1) into the character (image 2).
SCENE_EDIT_TEMPLATE = ("Replace the grey mannequin in image 1 with the person from image 2: same face, hair, body and "
                       "outfit as in image 2. The result: {character}. Keep the exact pose, hand positions, camera angle "
                       "and framing of image 1.")
# reviewer words that switch the strategy: B follows the 3D body more closely, A leaves more freedom
SCENE_STRATEGY_WORDS = {"B": ("closer to the 3d", "follow the 3d", "follow the render", "exactly like the 3d",
                              "more like the render", "strategy b"),
                        "A": ("more freedom", "loosely", "strategy a", "skeleton only"),
                        "AN": ("normal map", "strategy an", "default strategy")}
FRAMING_WORDS = re.compile(r",?\s*(full[- ]body( shot)?( in frame)?|whole body( in frame)?|upper[- ]body( shot)?( in frame)?|"
                           r"(from the )?waist[- ]up|head and shoulders|close[- ]up|portrait shot)", re.I)
FRAMING_TEXT = {"full": "full body in frame", "upper": "upper body in frame, from the waist up",
                "portrait": "head and shoulders portrait"}


def _scene_framing(req: Request, scene_log: dict, prompt: str) -> str:
    """Replace framing words in the prompt with the scene camera's framing (the skeleton may be cropped)."""
    scene, _ = _scene_output(req, scene_log)
    frame = ((scene or {}).get("camera") or {}).get("frame") or "full"
    return f"{FRAMING_WORDS.sub('', prompt).strip().rstrip(',.')}, {FRAMING_TEXT.get(frame, FRAMING_TEXT['full'])}"


# Which way the person faces the camera. The pose wording is stripped from the prompt for edited poses and 3D
# scenes, and a skeleton looks nearly the same from the front and from behind, so the view must be said in words
# (seen 2026-11-30: a back-view scene generated facing the camera, pose match 0.21, with no view words left).
VIEW_WORDS = re.compile(r",?\s*(seen from (behind|the back|the side|above|below)|(with )?(his|her|their|the) back to the "
                        r"(camera|viewer)|(three-quarter )?back view|side view|profile view|three-quarter view|"
                        r"(full[- ]body )?front view|(full[- ]body )?front[- ]facing( pose)?|facing (the camera|forward|front)|"
                        r"(camera at )?eye level|"
                        r"neutral camera angle|high[- ]angle( shot)?|low[- ]angle( shot)?|partly turned away from the camera|"
                        r"head turned to look back over the shoulder( toward the camera)?|[a-z]+ side toward the camera)",
                        re.I)
BACK_VIEWS = ("back", "back_three_quarter")

# The LLM's pose description goes into the image prompt. It sometimes ignored "don't mention the mannequin" and wrote
# sentences like "A nude mannequin is captured mid-air ... The scene is viewed from a high angle" (52 of 295 generate
# prompts on 2026-12-02 said "mannequin", several "nude"), which pulls the image toward a bare figure; and removing
# only the view words left fragments ("viewed from a,"). Redo reused the stored text, so every retry carried it.
# Clean it: the subject becomes "the person", body-surface words go, and any clause about the view, the camera, the
# scene or the background is dropped whole (the view is added separately from scene_view / skeleton_view).
_POSE_SUBJECT = re.compile(r"\b(an?|the|this)\s+(?:(?:nude|naked|bare|plain|grey|gray|smooth|featureless|bald|"
                           r"3d|white|human|faceless)\s+)*(mannequin|figure|model|dummy|doll|render|body|character)\b",
                           re.I)
_POSE_DROP_WORDS = re.compile(r"\b(nude|naked|unclothed|bare|featureless|faceless|bald|mannequin)\b\s*", re.I)
_POSE_SCENE_CLAUSE = re.compile(r"\b(viewed|seen|shot|captured|camera|angle|perspective|scene|background|backdrop|"
                                r"vantage|viewer|frame|render|offering|emphasi[sz]ing|creating)\b", re.I)


def _clean_pose_text(text: str | None) -> str | None:
    if not text:
        return None
    t = _POSE_SUBJECT.sub("the person", text)
    t = re.sub(r"\b(mannequin|figure|dummy)\b", "person", t, flags=re.I)
    t = re.sub(r"\bits\b", "their", t, flags=re.I)
    t = re.sub(r"^\s*(a\s+)?view of\s+", "", t, flags=re.I)
    clauses = [c.strip() for c in re.split(r"[.;,]|\bwhile\b|\band then\b", t) if c.strip()]
    keep = [c for c in clauses if not VIEW_WORDS.search(c) and not _POSE_SCENE_CLAUSE.search(c)]
    out = ", ".join(_POSE_DROP_WORDS.sub("", c).strip() for c in keep)
    out = re.sub(r"\bthe person is,\s*", "the person ", out, flags=re.I)
    if re.match(r"with\b", out, re.I):   # its subject clause was dropped ("… captured mid-air, with arms …")
        out = "the person " + out        # "the person is, with its arms…"
    out = re.sub(r"\s{2,}", " ", out).strip(" ,.")
    words = out.split()
    if len(words) > 40:
        out = " ".join(words[:40]).rsplit(",", 1)[0]
    return out or None


def _rotate(q: list, v: tuple) -> tuple:
    x, y, z, w = q
    cx, cy, cz = y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]         # q x v
    dx, dy, dz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx                     # q x (q x v)
    return v[0] + 2 * (w * cx + dx), v[1] + 2 * (w * cy + dy), v[2] + 2 * (w * cz + dz)


def scene_view(scene: dict, visibility: dict | None = None) -> tuple[str, str]:
    """(phrase, kind) from the scene camera vs. the body's facing. kind: front | three_quarter | side |
    back_three_quarter | back."""
    import math
    cam = scene["camera"]
    fx, _, fz = _rotate(scene["joints"]["pelvis"], (0.0, 0.0, 1.0))      # the body faces +z in its rest pose
    tx, ty, tz = (cam["position"][i] - cam["target"][i] for i in range(3))
    yaw = math.degrees(math.atan2(fx * tz - fz * tx, fx * tx + fz * tz))  # signed angle body-facing -> camera
    elev = math.degrees(math.atan2(ty, math.hypot(tx, tz)))
    a = abs(yaw)
    if a < 35:
        kind, words = "front", ""
    elif a < 70:
        kind, words = "three_quarter", "three-quarter view"
    elif a < 110:
        # the person's left is +x in the rest pose: turned so the camera sits on their left when yaw < 0
        kind, words = "side", f"side view, {'left' if yaw < 0 else 'right'} side toward the camera"
    elif a < 150:
        kind, words = "back_three_quarter", "three-quarter back view, partly turned away from the camera"
    else:
        kind, words = "back", "seen from behind, back to the camera"
    face = ((visibility or {}).get("face") or {}).get("state") if isinstance((visibility or {}).get("face"), dict) \
        else (visibility or {}).get("face")
    if kind in BACK_VIEWS and face in ("visible", "partial"):
        words += ", head turned to look back over the shoulder toward the camera"
    if elev > 25:
        words += (", " if words else "") + "high angle, seen from above"
    elif elev < -15:
        words += (", " if words else "") + "low angle, seen from below"
    return words, kind


def skeleton_view(pose: dict) -> str:
    """A 2D skeleton's view, from which face points it has (no face but ears/shoulders = from behind)."""
    people = pose.get("people") or []
    if not people:
        return ""
    b = people[0]["body"]
    ok = lambda i: b[i][2] >= 0.3
    if not ok(0) and not ok(14) and not ok(15) and (ok(16) or ok(17) or (ok(2) and ok(5))):
        return "seen from behind, back to the camera"
    if ok(0) and ok(14) != ok(15):
        return "side view"
    return ""


class GenerateStep(Step):
    name = "generate"

    def build_inputs(self, ctx: Context) -> dict:
        plan, identity = ctx.plan, ctx.accepted("identity")
        pose = ctx.chain.get("pose") or ctx.chain.get("scene")   # the 2D skeleton step or the 3D scene step
        from_scene = bool(pose and pose["step"] == "scene")
        refs = [a for a in identity["outputs"]["artifacts"] if a.get("role") == "identity_ref"]
        control = next((a for a in pose["outputs"]["artifacts"] if a.get("role") == "control"), None) if pose else None
        depth = next((a for a in pose["outputs"]["artifacts"] if a.get("role") == "depth_control"), None) if pose else None
        refs = [{**a, "request_id": a.get("request_id", ctx.req.id)} for a in refs]
        prev = ctx.previous["inputs"] if ctx.previous else None
        prompt = identity["inputs"].get("generation_prompt") or plan["generation_prompt"]
        char = character(ctx)
        plan = {**plan, "character_description": char["description"], "style": char["style"]}   # as adjusted
        info, new_seed = None, False
        edited = bool(pose and (from_scene or pose["inputs"].get("mode") == "edited"))
        # The prompt's pose wording only describes the plan's own pose. Edited poses, 3D scenes and saved poses
        # (from another request) differ from it, and a prompt that contradicts the skeleton gives a mix of the
        # reference's layout and the skeleton (seen: a saved side view with "facing forward, arms at sides": 0.24).
        strip_pose = bool(pose and (edited or pose["inputs"].get("mode") == "asset"))
        if strip_pose and ctx.previous is None:
            # The skeleton now defines the pose; old pose wording in the prompt fights it (seen: an edited
            # raised arm ignored). Remove it, keep who/what/where.
            rev, info = ctx.agent.revise_prompt(
                "generate", prompt,
                "The pose is now defined by a skeleton the user set by hand. Remove every description of the "
                "pose, stance, gesture, limbs, hands and movement. Keep the person, clothing, style, framing and "
                "background exactly, and keep any object the person holds or interacts with.", plan)
            prompt = rev["prompt"] if info.get("engine") == "local" else (
                f"the person in the reference image, {char['description'].rstrip('.')}, "
                f"plain light-grey studio background, full body in frame")
            info = {**info, "rationale": "pose wording removed: the "
                    + ("saved" if pose["inputs"].get("mode") == "asset" else "edited") + " skeleton defines the pose"}
        strategy, view, view_kind, strategy_note = None, "", None, None
        if from_scene:
            sc_scene, _ = _scene_output(ctx.req, pose)
            sc_art = next((a for a in pose["outputs"]["artifacts"] if a.get("role") == "scene"), None)
            sc_vis = json.loads(ctx.req.path_of(sc_art).read_text()).get("visibility") if sc_art else None
            view, view_kind = scene_view(sc_scene, sc_vis) if sc_scene else ("", None)
        elif strip_pose and control is not None:   # an edited or saved 2D pose: the plan's view words were stripped too
            pa = next((a for a in pose["outputs"]["artifacts"] if a.get("role") == "pose"), None)
            view = skeleton_view(json.loads(ctx.req.path_of(pa).read_text())["pose"]) if pa else ""
        if from_scene:   # how the character is put onto the 3D shot (phase-4 comparison, docs §11.7)
            strategy = (prev or {}).get("strategy") or config.SCENE_STRATEGY
            if prev is None and strategy == "AN" and view_kind in BACK_VIEWS:
                # a body's normal map looks the same from the front and from behind; it turned a back view to the front
                strategy, strategy_note = "A", "skeleton only: the normal map can't tell a back view from a front view"
            fb = (ctx.feedback or "").lower()
            for k in ("B", "A", "AN"):
                if any(w in fb for w in SCENE_STRATEGY_WORDS[k]):
                    strategy = k
                    break
        feedback = ctx.feedback
        if feedback and from_scene:   # strategy words switch the strategy; only the rest goes to the prompt
            for words in SCENE_STRATEGY_WORDS.values():
                for w in words:
                    feedback = re.sub(re.escape(w), "", feedback, flags=re.I)
            if len(re.findall(r"[a-zA-Z]{3,}", feedback)) < 3:
                feedback = None
        if ctx.previous is not None and feedback:
            base = prev.get("character_prompt") or prev["prompt"]
            rev, info = ctx.agent.revise_prompt("generate", base, feedback, plan)
            prompt, new_seed = rev["prompt"], rev["new_seed"]
            info = {**info, "rationale": rev["rationale"]}
        elif ctx.previous is not None:   # e.g. only a strategy switch: same character prompt as before
            prompt = prev.get("character_prompt") or prev["prompt"]
        if from_scene:   # the framing comes from the scene's camera, not from the plan's wording
            prompt = _scene_framing(ctx.req, pose, prompt)
        # The pose in words. Stripping the pose wording (above) left the skeleton alone, and for unusual poses the model
        # then fell back to a standing figure drawn from the reference: a "mix" of identity and pose (pose match ~0.5
        # for hands behind the head; with the pose described again, the pose was followed). Describe the target pose.
        pose_text = (prev or {}).get("pose_text") if ctx.previous is not None else None
        if strip_pose and pose_text is None:
            # 3D scenes: the shaded render (described well); 2D poses: the skeleton image (arms/legs only; the view
            # comes from skeleton_view, since a skeleton from behind looks like one from the front)
            render = next((a for a in pose["outputs"]["artifacts"] if a.get("role") == "scene_render"), None)
            img = render if from_scene else control
            if img is not None:
                pose_text, _ = ctx.agent.describe_pose(ctx.req.path_of(img).read_bytes(),
                                                       "render" if from_scene else "skeleton")
        stored = pose_text
        pose_text = _clean_pose_text(pose_text)   # also cleans a description stored by an older attempt (Redo reuses it)
        if stored and stored != pose_text and stored in prompt:   # ...whose prompt still carries the old wording
            prompt = re.sub(r"\s*,\s*,+", ",", prompt.replace(stored, pose_text or ""))
        if pose_text and pose_text.lower() not in prompt.lower():   # an adjusted prompt already carries it
            prompt = f"{prompt.strip().rstrip(',.')}, {pose_text}"
        if view or pose_text:   # ...and the view (front / side / from behind), which the skeleton alone can't show
            prompt = VIEW_WORDS.sub("", prompt).strip().rstrip(",.") + (f", {view}" if view else "")
        character_prompt = prompt
        if strategy == "B":   # edit the shaded render: image 1 = the render, image 2.. = identity references
            render = next(a for a in pose["outputs"]["artifacts"] if a.get("role") == "scene_render")
            refs = [{**render, "request_id": render.get("request_id", ctx.req.id)}] + refs
            prompt = SCENE_EDIT_TEMPLATE.format(character=character_prompt.rstrip("."))
        w, h = config.GENERATE_SIZE
        if control is not None:  # output follows the skeleton's aspect ratio (~1MP, multiples of 32)
            ratio = control["width"] / control["height"]
            w, h = round((1048576 * ratio) ** 0.5 / 32) * 32, round((1048576 / ratio) ** 0.5 / 32) * 32
        scene_maps = {}
        if from_scene:   # the scene's own maps: normal map for AN, the render (made grey in execute) for B
            for role in ("normal_map", "scene_render", "body_mask"):
                a = next((x for x in pose["outputs"]["artifacts"] if x.get("role") == role), None)
                if a:
                    scene_maps[role] = {**a, "request_id": a.get("request_id", ctx.req.id)}
        out = {"prompt": prompt, "references": refs, "strategy": strategy, "scene_maps": scene_maps or None,
               "view": view or None, "strategy_note": strategy_note, "pose_text": pose_text,
               "character_prompt": character_prompt if strategy else None,
               "control": ({**control, "request_id": control.get("request_id", ctx.req.id)} if control else None),
               "depth": ({**depth, "request_id": depth.get("request_id", ctx.req.id)} if (control and depth) else None),
               # the model chosen on the card stays for later attempts (Adjust); a new request starts with the default
               "params": {"model": _model(ctx, prev),
                          "seed": _seed(prev, new_seed), "width": w, "height": h,
                          "ref_resolution": config.SCENE_EDIT_REF_RESOLUTION if strategy == "B" else config.REF_RESOLUTION,
                          "control_scale": (config.CONTROL_SCALE_SCENE if from_scene else
                                            config.CONTROL_SCALE_EDITED if edited else config.CONTROL_SCALE)
                          if control else None,
                          "depth_scale": config.DEPTH_SCALE if (control and depth) else None}}
        if info:
            out["agent_revision"] = info
        return out

    def execute(self, ctx: Context, inputs: dict) -> StepOutput:
        if inputs.get("mode") == "inpaint":   # area edit of the generated image; the identity helps face edits
            ident = next((a for a in ctx.accepted("identity")["outputs"]["artifacts"] if a.get("role") == "identity_ref"), None)
            art, out = _execute_inpaint(ctx, inputs, "candidate",
                                        identity=ctx.req.path_of(ident).read_bytes() if ident else None)
            self._pose_check(ctx, inputs, art, out)
            return out
        if (inputs.get("params") or {}).get("model") == "flux2":
            out = self._execute_flux2(ctx, inputs)
            self._pose_check(ctx, inputs, out.artifacts[0], out)
            return out
        refs = [ctx.req.path_of(a).read_bytes() for a in inputs["references"]]
        control = ctx.req.path_of(inputs["control"]).read_bytes() if inputs.get("control") else None
        params, adv = dict(inputs["params"]), {}
        strategy, maps = inputs.get("strategy"), inputs.get("scene_maps") or {}
        if strategy == "B" and refs:   # image 1: the render in clay grey (skin-coloured renders stayed unchanged)
            refs[0] = _grey(refs[0])
        if strategy == "AN" and maps.get("normal_map") and control is not None:
            params["extra_controls"] = [(ctx.req.path_of(maps["normal_map"]).read_bytes(), config.SCENE_NORMAL_SCALE,
                                         "normal", config.SCENE_NORMAL_END)]
        depth_scale = params.pop("depth_scale", None)
        if inputs.get("depth") and depth_scale:
            # blurred: keeps only coarse near/far layering; the mannequin's sharp silhouette gets copied otherwise
            import io
            from PIL import Image, ImageFilter
            buf = io.BytesIO()
            Image.open(ctx.req.path_of(inputs["depth"])).convert("L").filter(
                ImageFilter.GaussianBlur(config.DEPTH_BLUR_PX)).save(buf, "PNG")
            params["extra_controls"] = [(buf.getvalue(), depth_scale, "depth")]
        try:
            png, meta = client.generate(prompt=inputs["prompt"], references=refs, control_image=control, **params)
        except client.ServiceError as e:
            # 413 = refused before running: retry once at the largest reference size the server says fits.
            fit = e.detail.get("max_ref_resolution") if isinstance(e.detail, dict) else None
            if e.status != 413 or not fit:
                raise
            adv["note"] = f"ref_resolution lowered {params.get('ref_resolution')} -> {fit} to fit the VRAM budget"
            params["ref_resolution"] = fit
            png, meta = client.generate(prompt=inputs["prompt"], references=refs, control_image=control, **params)
        art = ctx.req.add_artifact(png, kind="image", source="generated", role="candidate")
        arts = [art]
        if strategy == "B" and maps.get("scene_render") and maps.get("body_mask"):
            left = _mannequin_left(png, _grey(ctx.req.path_of(maps["scene_render"]).read_bytes()),
                                   ctx.req.path_of(maps["body_mask"]).read_bytes())
            adv["mannequin_left"] = left
            if left > 0.03:   # A never exceeded 0.015 in the comparison; grey arms or hands left 0.03-0.06
                adv["warning"] = (f"about {round(left * 100)}% of the body still looks like the grey 3D mannequin; "
                                  f"redo, or adjust with \"more freedom\"")
        out = StepOutput(artifacts=arts, advisory=adv, gpu_seconds=meta.get("gpu_seconds", 0),
                         service={"endpoint": "/generate", "host": client.hosts_used(),
                                  "models": [meta.get("model")], "meta": meta}, mode=meta.get("vram_mode"))
        self._pose_check(ctx, inputs, art, out)
        return out

    @staticmethod
    def _execute_flux2(ctx: Context, inputs: dict) -> StepOutput:
        """EXPERIMENTAL (§11.10): FLUX.2 klein 9B + RefControl pose LoRA. Image 1 = the skeleton, image 2 = the
        identity figure. No ControlNet, normal map or depth; strategy B's render edit doesn't apply (the character
        prompt is used instead of the edit instruction)."""
        if not inputs.get("control"):
            raise ValueError("FLUX.2 needs a pose skeleton; this request has none. Switch back to Qwen-Image Turbo.")
        ids = [a for a in inputs["references"] if a.get("role") == "identity_ref"]
        ref = next((a for a in ids if a.get("crop") != "face"), ids[0] if ids else None)
        if ref is None:
            raise ValueError("no identity image to use as the reference")
        p = inputs["params"]
        # the service adds the LoRA's trigger phrase and puts the skeleton first when a control image is given
        png, meta = client.generate(prompt=inputs.get("character_prompt") or inputs["prompt"], model="flux2",
                                    references=[ctx.req.path_of(ref).read_bytes()],
                                    control_image=ctx.req.path_of(inputs["control"]).read_bytes(),
                                    width=p["width"], height=p["height"], seed=p["seed"])
        art = ctx.req.add_artifact(png, kind="image", source="generated", role="candidate")
        adv = {"model_note": "FLUX.2 klein + pose LoRA: the skeleton and the identity are given as images; the scene's "
                             "normal map and depth are not used"}
        return StepOutput(artifacts=[art], advisory=adv, gpu_seconds=meta.get("gpu_seconds", 0),
                          service={"endpoint": "/generate", "host": client.hosts_used(), "models": [meta.get("model")],
                                   "meta": meta}, mode=meta.get("vram_mode"))

    @staticmethod
    def _pose_check(ctx: Context, inputs: dict, art: dict, out: StepOutput) -> None:
        """Advisory: does the result follow the target skeleton? (DWPose on the result.)"""
        pose_log = ctx.chain.get("pose") or ctx.chain.get("scene")
        if not (inputs.get("control") and pose_log):
            return
        target = next(a for a in pose_log["outputs"]["artifacts"] if a.get("role") == "pose")
        target_pose = json.loads(ctx.req.path_of(target).read_text())["pose"]
        try:
            got = client.pose_extract(ctx.req.path_of(art).read_bytes())
            out.advisory.update(advisory.pose_similarity(target_pose, got["pose"]))
            out.artifacts.append(ctx.req.add_artifact(got["overlay_png"], kind="image", source="dwpose", role="pose_check"))
        except client.ServiceError as e:
            out.advisory.update(pose_similarity=None, pose_check_error=str(e))


# ---- matte (background removal; last step, its output becomes final.png) --------------------------
def latest_image(ctx: Context, before: str) -> dict:
    """The accepted image this step works on: the output of the closest accepted image step before it."""
    full = ["generate", "refine", "matte"]   # category requests hold only one step; their image is a source log
    order = full[:full.index(before)]
    for name in reversed(order):
        log = ctx.chain.get(name)
        if log:
            img = next((a for a in log["outputs"]["artifacts"] if a.get("role") in ("candidate", "refined")), None)
            if img:
                return {**img, "request_id": img.get("request_id", ctx.req.id), "from_step": name}
    raise ValueError(f"no accepted image before '{before}'")


SILHOUETTE_WARN_IOU = 0.5   # clothing and hair change the outline; only a big difference is worth a warning


class MatteStep(Step):
    """BiRefNet alpha matte + foreground colour estimation (exact pixels, ~3s) by default. Adjust switches
    method: feedback mentioning qwen / re-render uses Qwen-Image-2.1 native extraction (re-renders the
    subject, ~20-60s); anything else goes back to BiRefNet."""
    name = "matte"

    def build_inputs(self, ctx: Context) -> dict:
        method = "birefnet"
        if ctx.feedback and any(w in ctx.feedback.lower() for w in ("qwen", "re-render", "rerender", "native")):
            method = "qwen"
        return {"image": latest_image(ctx, "matte"), "method": method,
                "options": {"resolution": 2048, "decontaminate": True} if method == "birefnet" else {"seed": 0}}

    @staticmethod
    def _silhouette_check(ctx: Context, rgba: bytes) -> dict:
        """3D-scene requests: the cutout vs. the scene's body silhouette (advisory only)."""
        scene_log, gen = ctx.chain.get("scene"), ctx.chain.get("generate")
        mask = next((a for a in (scene_log or {}).get("outputs", {}).get("artifacts", []) if a.get("role") == "body_mask"), None)
        if mask is None:
            return {}
        iou = _silhouette_iou(rgba, ctx.req.path_of(mask).read_bytes())
        if iou is None:
            return {}
        out = {"silhouette_iou": iou}
        sim = ((gen or {}).get("advisory") or {}).get("pose_similarity")
        if iou < SILHOUETTE_WARN_IOU and (sim is None or sim >= config.SCENE_REFINE_MIN_POSE):
            out["warning"] = (f"the cutout overlaps the 3D body's silhouette only {round(iou * 100)}%: check for a "
                              f"missing limb or leftover background")
        return out

    def execute(self, ctx: Context, inputs: dict) -> StepOutput:
        src = ctx.req.path_of(inputs["image"]).read_bytes()
        png, meta = client.matte(src, inputs["method"], **inputs["options"])
        art = ctx.req.add_artifact(png, kind="image", source=f"matte:{inputs['method']}", role="final_candidate")
        adv = {"alpha": meta.get("alpha")}
        adv.update(self._silhouette_check(ctx, png))
        return StepOutput(artifacts=[art], data={"method": inputs["method"]}, advisory=adv,
                          gpu_seconds=meta.get("gpu_seconds", meta.get("seconds", 0)),
                          service={"endpoint": "/matte", "host": client.hosts_used(), "meta": meta})


def _silhouette_iou(rgba: bytes, mask: bytes) -> float | None:
    size = (112, 144)
    a = Image.open(io.BytesIO(rgba))
    if a.mode != "RGBA":
        return None
    al = a.split()[-1].resize(size).load()
    m = Image.open(io.BytesIO(mask)).convert("L").resize(size).load()
    inter = union = 0
    for y in range(size[1]):
        for x in range(size[0]):
            p, q = al[x, y] > 128, m[x, y] > 128
            inter += p and q
            union += p or q
    return round(inter / union, 3) if union else None


class RefineStep(Step):
    """Face/hand restoration (regions found by DWPose keypoints). Only faces/hands the service confirms as
    visible are refined; hidden ones (in a pocket, behind the back, out of frame) are skipped with a reason.
    Adjust feedback: mention only 'face' or only 'hand(s)' to restrict regions, 'skip' to pass the image
    through unchanged, 'different'/'new seed' to retry, 'anyway'/'force refine' to refine without the visibility check."""
    name = "refine"

    def build_inputs(self, ctx: Context) -> dict:
        fb = (ctx.feedback or "").lower()
        prev = ctx.previous["inputs"] if ctx.previous else None
        regions = prev["regions"] if prev else ["face", "hands"]
        if any(w in fb for w in ("skip", "no refine", "don't refine", "leave it")):
            regions = []
        elif "face" in fb and "hand" not in fb:
            regions = ["face"]
        elif "hand" in fb and "face" not in fb:
            regions = ["hands"]
        identity = next((a for a in (ctx.chain.get("identity") or {"outputs": {"artifacts": []}})["outputs"]["artifacts"]
                         if a.get("role") == "identity_ref"), None)   # REFINE requests may have no identity
        new_seed = any(w in fb for w in ("different", "another", "new seed", "reroll"))
        verify = prev.get("verify", True) if prev else True
        if any(w in fb for w in ("anyway", "force refine", "even if hidden")):
            verify = False
        image = latest_image(ctx, "refine")
        hint, hint_note = self._scene_hint(ctx, image) if verify else (None, None)   # "anyway" overrides the scene too
        return {"image": image, "verify": verify, "regions_hint": hint, "hint_note": hint_note,
                "identity": {**identity, "request_id": identity.get("request_id", ctx.req.id)} if identity else None,
                "regions": regions, "style": character(ctx)["style"],
                "params": {"seed": _seed(prev, new_seed), "model": _model(ctx, prev)}}

    @staticmethod
    def _scene_hint(ctx: Context, image: dict) -> tuple[dict | None, str | None]:
        """3D-scene requests: the scene's skeleton and per-part visibility, if the generated image follows it."""
        scene_log, gen = ctx.chain.get("scene"), ctx.chain.get("generate")
        if not scene_log or not gen or image.get("from_step") != "generate":
            return None, None
        sim = (gen.get("advisory") or {}).get("pose_similarity")
        if sim is None or sim < config.SCENE_REFINE_MIN_POSE:
            return None, (f"the generated pose differs from the 3D scene (match {sim if sim is not None else 'unknown'} "
                          f"< {config.SCENE_REFINE_MIN_POSE}), so faces and hands are found by detection")
        arts = scene_log["outputs"]["artifacts"]
        pose_a = next(a for a in arts if a.get("role") == "pose")
        sc = next(a for a in arts if a.get("role") == "scene")
        vis = json.loads(ctx.req.path_of(sc).read_text()).get("visibility") or {}
        return ({"pose": json.loads(ctx.req.path_of(pose_a).read_text())["pose"],
                 "visibility": {k: v.get("state", "visible") for k, v in vis.items()}},
                f"face and hand visibility from the 3D scene (pose match {sim})")

    def execute(self, ctx: Context, inputs: dict) -> StepOutput:
        src = ctx.req.path_of(inputs["image"]).read_bytes()
        if not inputs["regions"]:
            return StepOutput(artifacts=[{**inputs["image"], "role": "refined"}], data={"skipped": True},
                              service={"endpoint": None, "host": "mac"})
        ident = ctx.req.path_of(inputs["identity"]).read_bytes() if inputs.get("identity") else None
        r = client.refine(src, ident, inputs["regions"], inputs["style"], inputs["params"]["seed"],
                          verify=inputs.get("verify", True), regions_hint=inputs.get("regions_hint"),
                          model=_attempt_model(inputs) or config.DRAFT_MODEL)
        found = [g["kind"] for g in r["regions"]]
        # Nothing visible to refine: pass the input through instead of storing an identical copy.
        refined = (ctx.req.add_artifact(r["png"], kind="image", source="refine", role="refined") if found
                   else {**inputs["image"], "role": "refined"})
        arts = [refined, ctx.req.add_artifact(r["overlay_png"], kind="image", source="refine", role="refine_overlay")]
        adv = {"regions": r["regions"], "skipped": [{k: g.get(k) for k in ("kind", "part", "conf", "reason")}
                                                    for g in r["skipped"]],
               "verify": r["meta"].get("verify"), "wall_seconds": r["meta"].get("wall_seconds")}
        if inputs.get("hint_note"):
            adv["scene_hint"] = inputs["hint_note"]
        if not found:
            adv["warning"] = "no visible face/hands to refine; the image is unchanged"
        return StepOutput(artifacts=arts, data={"regions": found}, advisory=adv, gpu_seconds=r["meta"]["gpu_seconds"],
                          service={"endpoint": "/refine", "host": client.hosts_used(), "meta": r["meta"]})


STEPS: dict[str, Step] = {s.name: s for s in (PlanStep(), IdentityStep(), PoseStep(), SceneStep(), GenerateStep(),
                                             RefineStep(), MatteStep(), *(ViewStep(v) for v in ("left", "back", "right")))}
