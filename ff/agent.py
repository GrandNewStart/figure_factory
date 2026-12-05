"""The orchestrator's helper agent. It never approves anything; it only proposes.

Fully local. Two engines:
- `local`: Qwen3.5-9B on the workstation (POST /llm/chat). Replies are JSON, validated with
  pydantic; an invalid reply gets one repair attempt.
- `rules`: deterministic fallback with no LLM (FF_AGENT=rules, or when the LLM call fails). The
  user's prompt is used as-is and adjust feedback is appended to the prompt.

Every call returns `(result, info)`. `info` records which engine produced the result (plus model,
request id, notes), and goes into the step log.
"""
from __future__ import annotations

import base64
import io
import json
import logging
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from . import client, config

log = logging.getLogger("ff.agent")


# ---- schemas -------------------------------------------------------------------------------------
class Plan(BaseModel):
    title: str = Field(description="Short title for this request, under 8 words")
    style: str = Field(description="Visual style, e.g. 'photorealistic studio photo', 'anime cel illustration'")
    character_description: str = Field(description="Who the character is: face, hair, body, outfit, accessories")
    identity_mode: Literal["generated", "reference", "reuse"]
    identity_prompt: str = Field(description="Complete image prompt for a neutral reference image of this "
                                             "character: the full character description and style, then full "
                                             "body, front view, standing upright, arms relaxed, plain light-grey "
                                             "studio background. Must NOT contain the target pose. Empty string "
                                             "if identity_mode is not 'generated'.")
    pose_description: str = Field(description="The target pose in concrete body terms (limbs, weight, gaze)")
    generation_prompt: str = Field(description="Prompt for the final generation, which receives the identity "
                                               "image(s) as references: refer to 'the person in the reference "
                                               "image', describe the pose, keep identity/outfit unchanged, plain "
                                               "light-grey studio background, full body in frame")
    notes: str = Field(description="Assumptions you made and anything the reviewer should check")


class GenerationRevision(BaseModel):
    prompt: str = Field(description="The revised prompt")
    new_seed: bool = Field(description="True only if the feedback asks for a different variation or the "
                                       "requested change cannot be reached from the same seed")
    rationale: str = Field(description="One sentence: what you changed and why")


SHEET_KEYS = ("style", "sex", "age", "ethnicity", "features", "outfit")   # required; the LLM may add more


class CharacterSheet(BaseModel):
    """The character of an identity, as one JSON object (the identity image's prompt). Extra keys allowed."""
    model_config = ConfigDict(extra="allow")
    style: str
    sex: str
    age: str
    ethnicity: str
    features: str
    outfit: str


class CharacterBuild(BaseModel):
    character: CharacterSheet = Field(description=(
        'One JSON object describing the character, string values only. REQUIRED keys: "style" (visual style / '
        'medium, e.g. "photorealistic studio photo", "anime cel illustration"), "sex", "age", "ethnicity", '
        '"features" (face, skin, body build, distinguishing marks), "outfit" (every garment and the shoes, with '
        'colours). ADD any other key the character needs, e.g. "hair", "accessories", "expression", "makeup". '
        'Nothing about pose, gesture, background, lighting or framing'))
    generation_prompt: str = Field(description="The current generation prompt rewritten so its character AND its "
                                               "style match the sheet exactly (no overridden value left); its pose, "
                                               "framing and background wording unchanged")
    new_seed: bool = Field(False, description="True only if the newest entry asks for a different variation")
    rationale: str = Field("", description="One sentence: what the newest entries changed")

    @model_validator(mode="before")
    @classmethod
    def _nest_flat_reply(cls, v):
        """The local LLM sometimes writes the sheet's keys at the top level instead of under "character"."""
        if isinstance(v, dict) and "character" not in v and any(k in v for k in SHEET_KEYS):
            own = ("generation_prompt", "new_seed", "rationale")
            return {**{k: v[k] for k in own if k in v}, "character": {k: x for k, x in v.items() if k not in own}}
        return v


class ViewRevision(BaseModel):
    description: str = Field(description="The person's appearance with the feedback applied (no pose, no view, "
                                         "no style words)")
    style: str = Field(description="The visual style/medium with the feedback applied, e.g. 'photorealistic "
                                   "studio photo' or 'anime cel illustration'")
    new_seed: bool = Field(description="True only if the feedback asks for a different variation")
    rationale: str = Field(description="One sentence: what you changed and why")


class ReferenceIdentityRevision(BaseModel):
    edit_instruction: str = Field(description="One or two imperative sentences for an image-editing model that "
                                              "describe ONLY the requested change to the person's appearance "
                                              "(e.g. 'Change her hair to short platinum-blonde hair.'). Empty "
                                              "string if the feedback only chooses which person or which crop "
                                              "to use, or asks for nothing visual")
    generation_prompt: str = Field(description="The generation prompt with the same appearance change applied, "
                                               "pose unchanged; unchanged if edit_instruction is empty")
    character_description: str = Field(description="The character's description (face, hair, body, outfit, "
                                                    "accessories) with the feedback applied; unchanged otherwise")
    style: str = Field(description="The visual style with the feedback applied (e.g. 'anime cel illustration'); "
                                   "unchanged unless the feedback changes the style")
    new_seed: bool = Field(description="True only if the feedback asks for a different variation")
    rationale: str = Field(description="One sentence: what you changed and why")


class PoseOps(BaseModel):
    operations: list[dict] = Field(description="The edit operations, in order, in the formats listed above")
    rationale: str = Field(description="One sentence: what you changed and why")


class SceneVerdict(BaseModel):
    matches: bool = Field(description="true if the render shows the requested pose and camera view")
    problems: str = Field(description="What differs from the request (empty string if it matches)")


POSE_OPS_SYSTEM = """You pose a 3D human body (SMPL-X, a grey mannequin-like person) for an image pipeline, by \
writing edit operations that a program applies in order. You may be shown the current render.

The neutral pose: standing straight, facing the camera, arms hanging slightly away from the body, relaxed hands, \
camera in front showing the full body. LEFT and RIGHT always mean the PERSON's own left and right (when the \
person faces the camera, their right side is on the image's left).

Operations (JSON objects):
- {"op": "reset"}: back to the neutral pose (the camera is kept). Use it first when asked for a completely new pose.
- {"op": "arm", "side": "left"|"right"|"both", "upper": DIR, "forearm": DIR}: point the upper arm and the \
forearm. DIR is words relative to the person's torso: up, down, forward, back, out (away from the body to that \
side), across (toward the other side), combined like "out-up" or "down-forward". The elbow bends naturally. \
PREFER this for any arm position.
- {"op": "reach", "side": "left"|"right"|"both", "target": T}: put the hand ON the body (the arm bends to get \
there, the palm faces the body). T is one of hip, waist, belly, chest, heart (the other side of the chest), \
other_shoulder, head (top), back_of_head, forehead, cheek, chin, mouth, neck, thigh, knee, other_knee, \
lower_back, other_hand. Optional "elbow": DIR. ALWAYS use this when a hand touches the body.
- {"op": "leg", "side": "left"|"right"|"both", "thigh": DIR, "shin": DIR}: the same for legs, relative to the hips \
("thigh": "forward", "shin": "down" = sitting). PREFER this for any leg position.
- {"op": "rotate", "joint": J, "motion": M, "degrees": D}: turn a joint RELATIVE to where it is now. Negative \
degrees = the opposite motion.
- {"op": "set", "joint": J, "motion": M, "degrees": D}: put the joint back to neutral, then turn it. Use for \
absolute positions (an arm straight up is set left_shoulder raise_side 170). Several "rotate"s after one "set" \
on the same joint combine.
- {"op": "hand", "side": "left"|"right"|"both", "preset": P}: P is one of open, relaxed, fist, point, grip, \
pinch, thumbs up. Optional "curl": [thumb, index, middle, ring, pinky] from 0 (straight) to 1 (fully bent) \
and "spread" from -0.5 to 1. Objects can't be added: pose the hand as if holding them (grip, pinch).
- {"op": "camera", ...} with any of: "view": front|back|left|right|3/4|top (relative to where the body faces; \
"left" shows the person's left side), "orbit_deg" (move around the body; + = toward the person's left), \
"tilt_deg" (+ = camera higher, looking down; - = low camera looking up), "focal_mm" (24 wide .. 135 tele; 50 \
normal, 85 portrait), "frame": full|upper|portrait (whole body / waist up / head and shoulders), "zoom" (>1 \
closer), "roll_deg".

Joints (J) and motions (M); prefix arms and legs with left_ or right_:
- body (the whole body, from the hips): turn (+ = toward the person's left), lean_forward, lean_side (+ = to the left)
- spine (lower back) and chest: bend_forward, bend_side (+ = to the left), turn (+ = to the left)
- neck and head: nod (+ = chin down), tilt (+ = ear toward the left shoulder), turn (+ = look to the left)
- left_collar / right_collar: shrug
- left_shoulder / right_shoulder (the upper arm): raise_side (0 = arm hanging, 90 = horizontal out to the side, \
170 = straight up), raise_front (0 = hanging, 90 = pointing forward, 170 = straight up in front; negative = \
behind the body), twist
- left_elbow / right_elbow: bend (0 = straight .. 150 = fully bent; the hand comes forward and up)
- left_wrist / right_wrist: bend (+ = palm toward the forearm), side, twist
- left_hip / right_hip (the thigh): raise_front (0 = standing, 90 = thigh horizontal forward; negative = leg \
behind), raise_side, twist
- left_knee / right_knee: bend (0 = straight .. 150; the foot goes back)
- left_ankle / right_ankle: point (+ = toes down), turn
- jaw: open (0 .. 30)

Examples:
- "raise the left arm higher" -> [{"op":"rotate","joint":"left_shoulder","motion":"raise_side","degrees":40}]
- "wave with the right hand" -> [{"op":"arm","side":"right","upper":"out","forearm":"up"},\
{"op":"hand","side":"right","preset":"open"}]
- "hands on hips" -> [{"op":"reach","side":"both","target":"hip"}]
- "hands behind the head" -> [{"op":"reach","side":"both","target":"back_of_head"}]
- "resting her chin on her right hand" -> [{"op":"reach","side":"right","target":"chin"}]
- "arms crossed" -> [{"op":"arm","side":"both","upper":"down-forward","forearm":"across-up"}]
- "pointing forward with the left hand" -> [{"op":"arm","side":"left","upper":"forward","forearm":"forward"},\
{"op":"hand","side":"left","preset":"point"}]
- "sitting on a chair" -> [{"op":"reset"},{"op":"leg","side":"both","thigh":"forward","shin":"down"}]
- "kneeling on the right knee" -> [{"op":"reset"},{"op":"leg","side":"left","thigh":"forward","shin":"down"},\
{"op":"leg","side":"right","thigh":"down","shin":"back"}]
- "show her from the side, closer" -> [{"op":"camera","view":"left","frame":"upper"}]
Tested recipes: use them for these pose families instead of inventing joint angles, and adapt them:
- sitting cross-legged on the floor: {"op":"leg","side":"both","thigh":"forward-out","shin":"in"} (+ hands on knees: \
{"op":"reach","side":"both","target":"knee"})
- kneeling on both knees: {"op":"leg","side":"both","thigh":"down","shin":"back"}
- squatting: {"op":"leg","side":"both","thigh":"forward-out","shin":"down-back"}, {"op":"rotate","joint":"left_ankle",\
"motion":"point","degrees":-35}, {"op":"rotate","joint":"right_ankle","motion":"point","degrees":-35}, \
{"op":"rotate","joint":"spine","motion":"bend_forward","degrees":20}
- sitting on a chair: {"op":"leg","side":"both","thigh":"forward","shin":"down"}; legs crossed: then \
{"op":"leg","side":"right","thigh":"forward-in-up","shin":"down-in"}
- lying on the back: {"op":"rotate","joint":"body","motion":"lean_forward","degrees":-90} (face down: +90), and a camera \
from above, e.g. {"op":"camera","view":"left","tilt_deg":40}
- bending forward with the hands on the knees: spine bend_forward 35, chest bend_forward 15, left_hip and right_hip \
raise_front 25, left_knee and right_knee bend 30, then {"op":"reach","side":"both","target":"knee"}
- hands clasped behind the back: {"op":"reach","side":"both","target":"lower_back"}
- running (fast, knee high): one leg {"thigh":"forward","shin":"down"}, the other {"thigh":"down-back","shin":"back"}; \
the opposite arm {"upper":"down-forward","forearm":"forward-up"}, the other arm {"upper":"down-back","forearm":"forward"}
- walking (a normal stride, NOT running): one leg {"thigh":[0,-1,0.4],"shin":[0,-1,0.05]}, the other \
{"thigh":[0,-1,-0.35],"shin":[0,-1,-0.6]} (DIR may also be an [x,y,z] vector: x = the person's left, y up, z forward); \
arms swing a little: {"upper":[0,-1,0.35],"forearm":[0,-1,0.6]} and {"upper":[0,-1,-0.35],"forearm":[0,-1,-0.1]}
- touching the hair or the head: {"op":"reach","side":"left","target":"head"} (back of the head: "back_of_head")
- pointing somewhere: the upper arm and the forearm both point there, e.g. pointing to the person's left with the \
right arm: {"op":"arm","side":"right","upper":"across","forearm":"across"} with {"op":"hand","side":"right",\
"preset":"point"}; and turn the head the same way

Use only the joints, motions and keys listed. Keep everything the request doesn't mention as it is. Keep the \
whole body in frame (no "frame" key) unless the request asks for a closer shot. Facial expressions, gaze, clothing \
and objects are NOT posed here (they go into the image prompt): ignore them, except "jaw" "open" for an open mouth."""

SCENE_CHECK_SYSTEM = """You check renders of a 3D posing tool. The image shows a plain grey mannequin-like human \
(no clothes, no face details) on a grey background. Judge only the body pose, the hands and the camera view \
against the request; ignore clothing, objects, setting and style words, which the render can't show. LEFT and \
RIGHT mean the person's own sides (when they face the camera, their right side is on the image's left). Be \
strict but fair: small differences in angle are fine."""


PLAN_SYSTEM = """You plan image-generation requests for a pipeline that produces images of one character in a \
requested pose with a plain background. The pipeline: (1) plan (you), (2) identity: get a reference image of the \
character, (3) generate: the image model (Qwen-Image-2.1) receives the identity image(s) as references plus your \
generation_prompt and renders the character in the pose. A human reviews every step.

Identity mode rules: 'reference' if the user supplied identity images, 'reuse' if they reuse an identity from \
an earlier request, otherwise 'generated'. Keep the user's intent; don't invent a different character. Write \
prompts as plain descriptive English for an image model (no markdown, no lists). Every prompt field must be a \
complete, self-contained prompt written for this character: never copy the field descriptions. The identity \
image must be neutral (no target pose), because the pose is applied in the generate step. If the user gave \
reviewer feedback on an earlier plan, rewrite every affected field so the feedback is fully applied (e.g. a \
changed colour must not leave the old colour anywhere), and keep everything else unchanged."""

CHARACTER_SYSTEM = """You keep the character sheet of one image-generation request. You get the history of \
everything said about the character, oldest first: the user's original request, the accepted plan, and each \
reviewer adjustment of the identity image. Build ONE consistent character from the whole history. A later entry \
overrides an earlier one wherever they conflict (style, sex, age, ethnicity, body, hair, clothing, colours, \
accessories...): the sheet must not keep any overridden value anywhere, in any key. Keep everything later entries \
don't change. An entry that only chooses a person or a crop, or asks for nothing visual, changes nothing. Describe \
only the character: no pose, gesture, background, lighting or framing. Values are plain descriptive English for an \
image model."""

REVISE_SYSTEM = """You revise the prompt of one image-generation step based on a human reviewer's feedback. \
The feedback overrides the original request and anything already in the prompt: where they conflict (style, \
medium, clothing, colours, hair, age, body, accessories...), rewrite or remove the conflicting words so nothing in \
the prompt still asks for the old version; never just append the change after wording that contradicts it (e.g. \
for "make it anime", replace "photorealistic photo" with "anime illustration" instead of adding "Style: anime"). \
Change only what the feedback asks for; keep the rest of the prompt word-for-word where possible, so the result \
stays comparable with the previous attempt. Prompts are plain descriptive English for an image model."""


def _clean_sheet(sheet: dict) -> dict:
    """String values only (the LLM sometimes gives a list or an object), required keys first, empty extras dropped."""
    def text(v):
        if isinstance(v, list):
            return ", ".join(text(x) for x in v if x not in (None, ""))
        if isinstance(v, dict):
            return "; ".join(f"{k}: {text(x)}" for k, x in v.items() if x not in (None, ""))
        return "" if v is None else str(v).strip()
    out = {k: text(sheet.get(k)) for k in SHEET_KEYS}
    out.update({k: text(v) for k, v in sheet.items() if k not in SHEET_KEYS and text(v)})
    return out


def _image_part(data: bytes) -> dict:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"type": "image", "image_b64": base64.b64encode(buf.getvalue()).decode()}


def _extract_json(text: str) -> dict:
    """First top-level JSON object in the reply (tolerates code fences / stray prose)."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object in reply")


def _schema_text(schema: type[BaseModel]) -> str:
    props = schema.model_json_schema()["properties"]
    return json.dumps({k: (v.get("description") or " | ".join(v.get("enum", [])) or v.get("type"))
                       for k, v in props.items()}, indent=1)


class Agent:
    """Local agent: prompts the workstation LLM and validates its JSON with pydantic."""

    def __init__(self):
        self.engine = "rules" if config.AGENT_DISABLED else "local"

    def _ask(self, system: str, content: list, schema: type[BaseModel]):
        """One structured call: JSON reply validated against `schema`, one repair retry."""
        sys_msg = (f"{system}\n\nReply with ONLY one JSON object with exactly these keys:\n"
                   f"{_schema_text(schema)}\nNo markdown, no code fences, no text outside the JSON.")
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": content}]
        info: dict = {"engine": "local", "calls": []}
        for attempt in range(2):
            try:
                r = client.llm_chat(messages, max_new_tokens=config.AGENT_MAX_TOKENS,
                                    thinking=config.AGENT_THINKING)
            except client.ServiceError as e:
                log.warning("local LLM unavailable (%s); falling back to rules", e)
                return None, {"engine": "rules", "note": f"local LLM unavailable: {e}"}
            info["model"] = r.get("model")
            info["calls"].append({k: r.get(k) for k in ("call_id", "seconds", "tokens_per_s", "usage", "finish")})
            if r.get("reasoning"):
                info["reasoning"] = r["reasoning"]
            try:
                return schema(**_extract_json(r["text"])), info
            except (ValueError, TypeError, json.JSONDecodeError, ValidationError) as e:
                log.warning("invalid JSON from local LLM (attempt %d): %s", attempt + 1, e)
                messages += [{"role": "assistant", "content": r["text"]},
                             {"role": "user", "content": f"That reply was not valid: {e}. Reply again with "
                                                         f"only the JSON object."}]
        return None, {**info, "engine": "rules", "note": "local LLM gave invalid JSON twice"}

    # ---- plan ----------------------------------------------------------------------------------
    def make_plan(self, user_prompt: str, identity_images: list[bytes], mode: str,
                  previous: dict | None = None, feedback: str | None = None) -> tuple[dict, dict]:
        if self.engine == "local":
            content: list = [_image_part(b) for b in identity_images]
            text = f"User request:\n{user_prompt}\n\nIdentity source: {mode}"
            if identity_images:
                text += (f" ({len(identity_images)} identity image(s) attached above; describe the character "
                         f"from them, and let the user's text override them where it conflicts)")
            if previous:
                text += f"\n\nPrevious plan:\n{Plan(**previous).model_dump_json(indent=2)}\n\nReviewer feedback:\n{feedback}"
            content.append({"type": "text", "text": text})
            plan, info = self._ask(PLAN_SYSTEM, content, Plan)
            if plan is not None:
                plan.identity_mode = mode  # the source of identity is a fact, not the model's choice
                return plan.model_dump(), info
        else:
            info = {"engine": "rules"}
        return self._rules_plan(user_prompt, mode, previous, feedback), info

    @staticmethod
    def _rules_plan(user_prompt: str, mode: str, previous: dict | None, feedback: str | None) -> dict:
        if previous and feedback:
            p = dict(previous)
            for k in ("character_description", "identity_prompt", "pose_description", "generation_prompt"):
                if p.get(k):
                    p[k] = f"{p[k]} Adjustment: {feedback}"
            p["notes"] = (p.get("notes", "") + f" | adjusted by rules: '{feedback}'").strip(" |")
            return p
        bg = "plain light-grey studio background"
        return Plan(
            title=user_prompt[:60],
            style="as described in the request",
            character_description=user_prompt,
            identity_mode=mode,
            identity_prompt=(f"Full-body front view of {user_prompt}. Standing straight, arms relaxed at the sides, "
                             f"neutral expression, looking at the camera, {bg}, even soft lighting.")
            if mode == "generated" else "",
            pose_description=user_prompt,
            generation_prompt=(f"The person in the reference image: {user_prompt}. Keep the face, hair, body and "
                               f"outfit identical to the reference. Full body in frame, {bg}."),
            notes="Rule-based plan (no LLM): the same request text is used for character and pose.",
        ).model_dump()

    # ---- adjust the identity: the character change must reach the generation prompt too ----------
    def build_character(self, history: list[dict], generation_prompt: str, image: bytes | None = None,
                        current: dict | None = None, fallback: dict | None = None) -> tuple[dict, dict]:
        """The character sheet, rebuilt from the whole history (later entries win), plus the generation prompt made
        to match it. `image`: the identity image as it looks now (reference mode), for what the history leaves open.
        `current`: the sheet built from the history without its newest entry, to keep its wording stable.
        `fallback`: {"description", "style"} for the rules engine. Returns ({character, generation_prompt, new_seed,
        rationale}, info)."""
        lines = "\n".join(f"{i + 1}. [{h.get('source')}] {h.get('text')}" for i, h in enumerate(history) if h.get("text"))
        if self.engine == "local":
            text = (f"History, oldest first:\n{lines}\n\n"
                    + (f"Character sheet before the newest entry (keep its wording for everything the newest entry "
                       f"doesn't change):\n{json.dumps(current, ensure_ascii=False)}\n\n" if current else "")
                    + ("The image above shows the person as they look now. The history describes what the user WANTS "
                       "and always wins: every garment, colour, hairstyle, age or style named in the history replaces "
                       "what the image shows (if the history asks for a raincoat, the outfit is the raincoat, not the "
                       "image's clothes). Use the image only for details the history never mentions, such as the face, "
                       "skin, or the hair and clothes when the history says nothing about them.\n\n" if image else "")
                    + f"Current generation prompt (the same character in the target pose, used by a later step):\n"
                    f"{generation_prompt}\n\nWrite the sheet under the key \"character\", and rewrite the generation "
                    f"prompt so its character and its style (e.g. 'in anime cel illustration style') match the sheet.")
            content = ([_image_part(image)] if image else []) + [{"type": "text", "text": text}]
            b, info = self._ask(CHARACTER_SYSTEM, content, CharacterBuild)
            if b is not None:
                out = b.model_dump()
                out["character"] = _clean_sheet(out["character"])
                return out, info
        else:
            info = {"engine": "rules"}
        fb = fallback or {}
        adjusts = [h["text"] for h in history if h.get("source") == "adjust" and h.get("text")]
        sheet = {"style": fb.get("style") or "photorealistic studio photo", "sex": "as described", "age": "as described",
                 "ethnicity": "as described", "features": fb.get("description") or "", "outfit": "as described",
                 **({"adjustments (latest wins)": "; ".join(adjusts)} if adjusts else {})}
        wants_new = bool(adjusts) and any(w in adjusts[-1].lower()
                                          for w in ("different", "another", "variation", "new seed", "reroll"))
        return {"character": sheet, "new_seed": wants_new, "rationale": "rules: adjustments listed in the sheet",
                "generation_prompt": f"{generation_prompt} {adjusts[-1]}".strip() if adjusts else generation_prompt}, info

    def revise_reference_identity(self, generation_prompt: str, feedback: str, image: bytes | None = None,
                                  character: str | None = None, style: str | None = None,
                                  first: bool = False) -> tuple[dict, dict]:
        """Identity from an uploaded reference: turn reviewer feedback into an image-edit instruction for the
        current identity image, and apply the same change to the generation prompt, the character description and
        the style. `first`: the "feedback" is the request itself (first attempt), so `character` is the request."""
        if self.engine == "local":
            text = (f"The character's identity comes from a reference image the user uploaded"
                    f"{' (shown above)' if image else ''}. The reviewer wants it changed.\n\n"
                    f"Generation prompt (the same character in the target pose):\n{generation_prompt}\n\n"
                    + ((f"The requested character (from the user's request):\n{character}\n\n" if first else
                        f"The character as currently described (the original request plus earlier adjustments; the "
                        f"feedback below wins wherever they conflict):\n{character}\n\n") if character else "")
                    + (f"Style:\n{style}\n\n" if style else "")
                    + f"Reviewer feedback on the identity image:\n{feedback}\n\n"
                    f"Write edit_instruction for an image-editing model that edits the identity image: only the "
                    f"requested appearance change (clothing, hair, accessories, colours, age, expression...), "
                    f"nothing about pose or background. Apply the same change to the character in the "
                    f"generation prompt, the character description and the style, keeping the pose unchanged. If the "
                    f"feedback refers to the request, the prompt "
                    f"or the description, the change is every visible difference between the image and the "
                    f"requested character. If the feedback only says which person or which crop to use "
                    f"(left/right/center person, face only, whole image), leave edit_instruction empty and the "
                    f"generation prompt unchanged.")
            content = ([_image_part(image)] if image else []) + [{"type": "text", "text": text}]
            rev, info = self._ask(REVISE_SYSTEM, content, ReferenceIdentityRevision)
            if rev is not None:
                return rev.model_dump(), info
        else:
            info = {"engine": "rules"}
        fb = feedback.lower()
        selection_only = (any(w in fb for w in ("left", "right", "center", "largest", "face only", "only the face",
                                                "original", "whole image", "full image", "uncropped"))
                          and len(fb.split()) <= 6)
        wants_new = any(w in fb for w in ("different", "another", "variation", "new seed", "reroll"))
        return {"edit_instruction": "" if selection_only else feedback.strip(),
                "generation_prompt": generation_prompt if selection_only else f"{generation_prompt} {feedback}".strip(),
                "character_description": (character or "") if selection_only or first
                else f"{character or ''} {feedback}".strip(),
                "style": style or "",
                "new_seed": wants_new, "rationale": "rules: feedback used as the edit instruction"}, info

    # ---- 3D scene: text -> pose-edit operations, and a check of the render -------------------------
    def pose_ops(self, request: str, image: bytes | None = None, history: list | None = None,
                 fresh: bool = False, current_ops: list | None = None) -> tuple[dict, dict]:
        """Returns ({'operations': [...], 'rationale'}, info). `fresh`: the body is in the neutral pose and the
        request describes the whole target pose (from the plan)."""
        if self.engine == "local":
            text = ("The body is in the neutral pose. Write the operations that produce this pose and camera view "
                    f"from it:\n{request}" if fresh else
                    f"The current pose is shown above. Requested change:\n{request}")
            if history:
                text += "\n\nEarlier changes to this pose, oldest first:\n" + "\n".join(
                    f"- {h.get('text')}" for h in history if h.get("text"))
            if current_ops is not None:   # a correction or an edit: build on the current pose, don't start over
                text += (("\n\nThe operations that produced the current render:\n" + json.dumps(current_ops))
                         if current_ops else "") + (
                         "\n\nWrite ONLY the operations for the requested change or fix; they are applied on top of the current "
                         "pose. Do not repeat what is already right, and use reset only if the whole pose is wrong "
                         "(then use the matching recipe). Do not repeat operations that already failed.")
            content = ([_image_part(image)] if image else []) + [{"type": "text", "text": text}]
            r, info = self._ask(POSE_OPS_SYSTEM, content, PoseOps)
            if r is not None:
                ops = [o for o in r.operations if isinstance(o, dict) and o.get("op")]
                return {"operations": ops, "rationale": r.rationale}, info
        else:
            info = {"engine": "rules"}
        return self._rules_pose_ops(request), info

    @staticmethod
    def _rules_pose_ops(request: str) -> dict:
        """Keyword fallback: hand presets, raising an arm, and camera views. Everything else needs the LLM."""
        t = request.lower()
        ops: list[dict] = []
        side = "left" if "left" in t and "right" not in t else "right" if "right" in t and "left" not in t else "both"
        for preset in ("thumbs up", "fist", "point", "open", "grip", "pinch", "relaxed"):
            if preset in t:
                ops.append({"op": "hand", "side": side, "preset": preset})
                break
        if "arm" in t and any(w in t for w in ("raise", "up", "lift")):
            for sd in (["left", "right"] if side == "both" else [side]):
                ops.append({"op": "rotate", "joint": f"{sd}_shoulder", "motion": "raise_side",
                            "degrees": 90 if "up" in t else 40})
        for view in ("back", "left", "right", "front", "top"):
            if f"{view} view" in t or f"from the {view}" in t:
                ops.append({"op": "camera", "view": view})
                break
        if "closer" in t or "close-up" in t:
            ops.append({"op": "camera", "frame": "upper"})
        return {"operations": ops, "rationale": "rules: keywords only (hand presets, raising arms, camera views)"}

    def check_scene(self, image: bytes, description: str, feedback: str | None = None) -> tuple[dict | None, dict]:
        """Vision-LLM verdict on a scene render vs. the wanted pose. Advisory only; None without the LLM.
        `description`: the plan's pose; `feedback`: the reviewer's latest change (may describe the old problem)."""
        if self.engine != "local":
            return None, {"engine": "rules", "note": "no render check without the local LLM"}
        text = f"Wanted pose:\n{description}"
        if feedback:
            text += (f"\n\nThe reviewer then asked for this change (their words may describe what was wrong with "
                     f"the previous render; judge whether THIS render has the change):\n{feedback}\n\nWhere the "
                     f"change and the wanted pose disagree, the change wins.")
        text += "\n\nDoes the render show this pose and camera view?"
        r, info = self._ask(SCENE_CHECK_SYSTEM, [_image_part(image), {"type": "text", "text": text}], SceneVerdict)
        return (r.model_dump() if r is not None else None), info

    # ---- describe the target pose for the image prompt ------------------------------------------
    POSE_DESCRIBE_Q = {
        "render": ("This is a render of a plain grey 3D mannequin in a pose. Describe ONLY its body pose for an "
                   "image-generation prompt, in one short phrase: what the arms, hands, legs and head do, the body's "
                   "orientation to the camera (facing the camera, side view, seen from behind...) and the camera angle "
                   "if it is clearly high or low. Write it about a person: start with 'the person' and never use the "
                   "words mannequin, figure, model, nude or naked. Do not mention clothes, colours, the scene or the "
                   "background. Do not say left or right. Reply with one phrase only (no sentences), under 30 words, "
                   "e.g. 'the person kneels on one knee, both arms raised above the head, head tilted back'."),
        "skeleton": ("This is an OpenPose skeleton (coloured lines on black: the body's limbs; small dots: hands and "
                     "face) of one person. Describe ONLY the body pose for an image-generation prompt, in one short "
                     "phrase: what the arms, hands and legs do, and whether the person stands, sits, kneels or lies. "
                     "Do not say left or right, and do not guess which way the person faces. Reply with the phrase only, under 30 words."),
    }

    def describe_pose(self, image: bytes, kind: str) -> tuple[str | None, dict]:
        """One phrase describing the pose in a 3D render or a skeleton image (None without the local LLM)."""
        if self.engine != "local":
            return None, {"engine": "rules"}
        try:
            r = client.llm_chat([{"role": "user", "content": [_image_part(image),
                                                              {"type": "text", "text": self.POSE_DESCRIBE_Q[kind]}]}],
                                max_new_tokens=160, thinking=False)
        except client.ServiceError as e:
            return None, {"engine": "rules", "note": f"local LLM unavailable: {e}"}
        text = r["text"].strip().strip('"').rstrip(".")
        if r.get("finish") == "length" and "," in text:   # cut off mid-phrase: drop the unfinished last clause
            text = text.rsplit(",", 1)[0]
        return (text or None), {"engine": "local", "model": r.get("model"), "seconds": r.get("seconds")}

    def describe_appearance(self, image: bytes) -> tuple[str | None, dict]:
        """The person's looks in one phrase (no pose, no background), for the turnaround views."""
        if self.engine != "local":
            return None, {"engine": "rules"}
        try:
            r = client.llm_chat([{"role": "user", "content": [_image_part(image), {"type": "text", "text":
                "Describe the person's appearance in one phrase of at most 40 words: sex, approximate age, hair, "
                "facial hair, and every item of clothing, shoes and accessories with colours. Do not describe the "
                "pose, the expression or the background. Reply with the phrase only, e.g. 'a young woman with long "
                "dark hair, in a yellow raincoat, blue jeans and white sneakers'."}]}],
                max_new_tokens=120, thinking=False)
        except client.ServiceError as e:
            return None, {"engine": "rules", "note": f"local LLM unavailable: {e}"}
        text = r["text"].strip().strip('"').rstrip(".")
        return (text or None), {"engine": "local", "model": r.get("model"), "seconds": r.get("seconds")}

    def image_style(self, image: bytes) -> tuple[str | None, dict]:
        """The visual style/medium the image actually has (e.g. 'photorealistic studio photo'), so the turnaround
        views match the identity image rather than what its prompt asked for."""
        if self.engine != "local":
            return None, {"engine": "rules"}
        try:
            r = client.llm_chat([{"role": "user", "content": [_image_part(image), {"type": "text", "text":
                "Name the visual style / medium of this image in at most 6 words, e.g. 'photorealistic studio "
                "photo', 'anime cel illustration', '3D render', 'watercolor painting'. Reply with the words only."}]}],
                max_new_tokens=24, thinking=False)
        except client.ServiceError as e:
            return None, {"engine": "rules", "note": f"local LLM unavailable: {e}"}
        text = r["text"].strip().strip('"').strip("'").rstrip(".")
        return (text or None), {"engine": "local", "model": r.get("model"), "seconds": r.get("seconds")}

    def revise_view(self, description: str, style: str, feedback: str) -> tuple[dict | None, dict]:
        """A turnaround view's adjust: apply the feedback to the appearance and the style. None with the rules
        engine (the caller then adds the feedback as a note)."""
        if self.engine != "local":
            return None, {"engine": "rules"}
        text = (f"A turnaround view of a character is generated from the identity image, this appearance "
                f"description and this style.\n\nAppearance:\n{description}\n\nStyle:\n{style}\n\n"
                f"Reviewer feedback on the view:\n{feedback}\n\nApply the feedback to the appearance and/or the "
                f"style (a request about realism, anime, drawing, rendering... changes the style). Leave anything "
                f"the feedback doesn't ask about unchanged.")
        rev, info = self._ask(REVISE_SYSTEM, [{"type": "text", "text": text}], ViewRevision)
        return (rev.model_dump() if rev is not None else None), info

    def area_description(self, instruction: str) -> str:
        """For regenerating an area from scratch: "replace the shoes with black boots" -> "black leather boots"."""
        if self.engine == "local":
            try:
                r = client.llm_chat([{"role": "user", "content": [{"type": "text", "text":
                    "An area of a photo is regenerated from a text description. Rewrite this edit request as a short "
                    "description of what the area should show (a noun phrase, no verbs like 'make' or 'replace'), "
                    f"under 15 words. Reply with the description only.\n\nEdit request: {instruction}"}]}],
                    max_new_tokens=48)
                text = r["text"].strip().strip('"').rstrip(".")
                if text:
                    return text
            except client.ServiceError:
                pass
        return instruction

    # ---- adjust a generation step ---------------------------------------------------------------
    def revise_prompt(self, step: str, prompt: str, feedback: str, plan: dict | None) -> tuple[dict, dict]:
        """Returns ({'prompt', 'new_seed', 'rationale'}, info)."""
        if self.engine == "local":
            text = (f"Step: {step}\n\nCurrent prompt:\n{prompt}\n\nReviewer feedback:\n{feedback}"
                    + (f"\n\nApproved plan for context:\n{plan}" if plan else ""))
            rev, info = self._ask(REVISE_SYSTEM, [{"type": "text", "text": text}], GenerationRevision)
            if rev is not None:
                return rev.model_dump(), info
        else:
            info = {"engine": "rules"}
        wants_new = any(w in feedback.lower() for w in ("different", "another", "variation", "new seed", "reroll"))
        return {"prompt": f"{prompt} {feedback}".strip(), "new_seed": wants_new,
                "rationale": "rules: feedback appended to the prompt"}, info
