# figure_factory — System Documentation

_Version as of 2026-12-04. Describes the system as implemented, not as planned._

**Goal:** a light-weight agentic system that consistently generates human figures in instructed poses. It
targets a 16 GB VRAM system: a single 16 GB GPU is enough. (Named Vision Factory until 2026-12-04.)

figure_factory produces images of **one consistent character in a chosen pose, with the background
removed** (RGBA PNG). Every step runs on local hardware, and every intermediate result is reviewed by a
person before the pipeline continues. Every attempt is archived with full provenance.

---

## Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [The pipeline](#3-the-pipeline)
4. [Human review](#4-human-review)
5. [Workspace and logs](#5-workspace-and-logs)
6. [Models](#6-models)
7. [Workstation service (GPU)](#7-workstation-service-gpu)
8. [Console application (runs on vf-ws)](#8-console-application-runs-on-vf-ws)
9. [Operations](#9-operations)
10. [Performance reference](#10-performance-reference)
11. [Design decisions and experiment record](#11-design-decisions-and-experiment-record)
12. [Known limitations and roadmap](#12-known-limitations-and-roadmap)

- [Appendix — Environment](#appendix--environment)

---

## 1. Overview

Since 2026-12-01 every request is **one category, one reviewed step** (owner requirement). Results go
to shared libraries, and later requests take their sources from there:

| Category | Sources | Reviewed step | Result (on accept) |
|---|---|---|---|
| **Identity** | a prompt and/or reference images (disk, or a saved identity's image) | identity (§3.2), then `view_left`, `view_back`, `view_right`, each reviewed | the character (front) + left / back / right views → `identities/` |
| **Pose** | a prompt and/or a saved 3D pose to edit; neither = a neutral body to pose by hand | scene (§3.3′) | a 3D scene + skeleton + maps → `poses/` |
| **Generate** | a saved identity + a saved pose (both required), optional setting/style prompt | generate (§3.4) | an image → `images/` |
| **Refine** | one image: library (identity, view, pose, image) or disk | refine (§3.5) | an image → `images/` |
| **Matte** | one image: library or disk | matte (§3.6) | a transparent PNG → `images/` |

Area edits (§3.7) work on Identity and Generate. Every attempt, decision and intermediate image is archived as
before. The older multi-step requests (plan → identity → pose → generate → refine → matte, described in §3 below)
are hidden from the console; their files stay on disk and their accepted identities and poses are in the library.

**Principles**

| Principle              | What it means in practice                                                                                                                              |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Human in the loop      | Each of the six steps stops for review: accept, adjust (with feedback), redo, edit (pose), undo/branch, or reject. Automated scores are advisory only. |
| Full traceability      | Append-only step logs; every image has a UUID; nothing is overwritten.                                                                                 |
| Completely local       | All models run on the workstation GPU, including the agent LLM. No cloud APIs.                                                                         |
| Stateless compute      | The GPU workstation keeps no request state. The Mac owns all data and decisions.                                                                       |
| Fit a 16 GB GPU safely | Per-job VRAM estimates, a RAM floor, and refusal instead of risk.                                                                                      |

---

## 2. Architecture

```
┌────────────────────────── Mac ──────────────────────────┐        ┌──────── Workstation (GPU) ─────────┐
│  Review UI  (browser, http://127.0.0.1:8765)             │        │  vf-api  (FastAPI, <vf-ws-ip>:8000)│
│    • review cards · history tree · 3D pose editor        │        │    stateless endpoints:            │
│            ▲ decisions                                   │        │    /generate /pose/* /matte        │
│  vf.web server ─► Orchestrator (state machine) ─ REST ───┼──────► │    /refine /identity/analyze       │
│                     │  Agent (prompts, JSON checks)      │◄───────┼─   /llm/chat /health /models       │
│                     ▼ writes                             │ images │  ModelManager                      │
│  Workspace  workspace/requests/{id}/… (Mac only)          │ + meta │    VRAM budget · RAM floor · LRU   │
│  CLI  (python -m vf)                                      │        │  Models: Qwen-Image-2.1, ControlNet│
└──────────────────────────────────────────────────────────┘        │    DWPose, BiRefNet, Qwen3.5-9B     │
                                                                    └────────────────────────────────────┘
                         connection: Tailscale (private network); SSH alias `vf-ws`
```

A second workstation, **vf-ws2** (Windows + WSL Ubuntu, <vf-ws2-ip>:8000), runs the same service and models; the
console spreads work over both (§7.6).

**Since 2026-12-02 the console and the workspace run on vf-ws, not the Mac** (owner requirement). The
diagram's "Mac" box is now the `vf-web` service on vf-ws: the review server, orchestrator, agent prompts and
`workspace/` live in `~/Desktop/vision_factory/` there, next to the GPU service. Any browser on the tailnet opens it
at **http://<vf-ws-ip>:8765** (the Mac, the phone). The GPU services stay stateless; only the console holds data.
The Mac keeps the source copy that is edited and deployed (§9) — since 2026-12-04 the single git repository of
console and GPU service (figure_factory; the workstations keep their two runtime folders, filled by `tools/deploy_ws.sh`) — plus the old workspace as a backup snapshot taken at
the move (not used any more: never start the Mac console against it).

- **Workstation: stateless compute.** Each call carries its inputs (prompt, parameters, base64
  images) and returns outputs (base64 images + metadata). Nothing request-specific is stored. Only
  model weights stay loaded between calls.
- **Console (on vf-ws since 2026-12-02): state and decisions.** The orchestrator runs each request as a sequence of steps, writes
  every input, output and decision to the workspace, and stops for review after each step.
- **Agent.** Writes the plan, revises prompts from feedback, and reads reference images. It runs as
  **Qwen3.5-9B on the workstation** via `/llm/chat`. Prompts and JSON validation live on the Mac
  (`vf/agent.py`). It never approves anything.

---

## 3. The pipeline

### 3.0 Category requests (`Orchestrator.create_category` / `begin`)
- **Create** (fast): validates the sources and records them in log 1 (`input`, with `category`, `prompt`, `uploads`,
  `sources`: the library ids used). Library files are **copied** into the request, as before.
- **Begin** (background): writes the sources the step needs as logs accepted by the system (`derivation: "source"`,
  reviewer `system`), then runs the one reviewed step. The steps below run unchanged; they find their sources like
  accepted earlier steps.

  | Category | Source logs |
  |---|---|
  | identity | `plan` (the agent's plan from the prompt and reference images; neutral pose) |
  | pose | `plan` (`pose_description` = the prompt) |
  | generate | `plan` (agent: the prompt + the identity's description), `identity` (saved identity, mode `asset`, views included), `scene` or `pose` (saved pose, mode `asset`) |
  | refine | `identity` (when the image comes from a saved identity, or from a generated image that records one), `generate` (the input image as `candidate`) |
  | matte | `generate` (the input image as `candidate`) |

- **Pose requests:** prompt only → the LLM poses a neutral body (with the correction loop); a saved pose + prompt →
  the prompt is applied to the saved scene (mode `asset_edit`); a saved pose alone → it is rendered again (mode
  `asset`); neither → a neutral body (mode `manual`) to pose with "Edit in 3D".
- **Identity requests review the turnaround one image at a time** (owner request 2026-12-01): pipeline `identity` →
  `view_left` → `view_back` → `view_right` (`config.category_pipeline`). The identity step makes only the character
  image, which is its front. Each accept runs the next view, so a wrong character costs one image instead of five.
  - A view step (`ViewStep`) uses the accepted identity image of its branch and the method of §3.2. The vision LLM
    describes the character once (first view); later views reuse that description.
  - Review of a view: **Accept**, **Redo** (same seed), **Try another seed** (decision `views`, derivation `seed`),
    **Adjust** (your note is added to the prompt, same seed), **Edit an area** (§3.7), **Undo** (e.g. back to the
    front to change the character; the views after it run again).
  - Accepting the right view saves one identity: the front (the identity image, also stored as `view_front`), the
    three accepted views and a **sheet** with all four side by side (`turnaround.sheet`, asset file `sheet`).
    `final.png` is the front.
  - **Download** (owner request 2026-12-01): `identity_<prompt>.zip` in the request folder (`summary.final_package`)
    holds `<prompt>_front.png`, `_left`, `_back`, `_right` and `_turnaround.png` (the sheet; `summary.final_sheet`).
- **Accept** of the last step completes the request (`final.png`) and saves the result to the library
  (`review.saved_as`). Earlier accepts in an identity request save nothing.
- If a source fails (e.g. the LLM is unreachable), the step shows as a failed attempt; Redo runs it again.

### 3.0′ The older multi-step pipeline (hidden, kept for the archive)

One request produces one final image. Each attempt produces one candidate (no batches).

| #   | Step                                     | What happens                                                                                                                                | Workstation calls                                                       | Reviewer sees                                               |
| --- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | ----------------------------------------------------------- |
| 0   | input                                    | Prompt and uploads are recorded (not reviewed)                                                                                              | —                                                                       | —                                                           |
| 1   | **plan**                                 | Agent writes title, style, character description, identity prompt (neutral pose), pose description, generation prompt, notes                | `/llm/chat`                                                             | All plan fields                                             |
| 2   | **identity**                             | Mode A: generate a neutral full-body reference · Mode B: analyse an uploaded image · Mode C: link an accepted identity from another request | `/generate` or `/identity/analyze`                                      | Identity reference(s) + warnings                            |
| 3   | **pose**                                 | Skeleton from the user's pose photo, or from a generic figure rendered from the plan's pose text; optionally edited in the 3D editor        | `/generate` + `/pose/extract`, `/pose/render`                           | Skeleton over its source, point counts                      |
| 3′  | **scene** (3D requests, instead of pose) | A posed SMPL-X body and a camera; exact skeleton and maps rendered from it                                                                  | `/llm/chat`, `/pose/render` (the render itself runs in the review page) | Skeleton over the 3D render, maps, visibility, render check |
| 4   | **generate**                             | Character from identity references in the pose (ControlNet), optional depth map                                                             | `/generate`, `/pose/extract` (check)                                    | Result + detected skeleton + pose-match score               |
| 5   | **refine**                               | Face and hands restored at high resolution and pasted back                                                                                  | `/refine`                                                               | Before/after slider, region boxes                           |
| 6   | **matte**                                | Background removed → RGBA; becomes `final.png` on accept                                                                                    | `/matte`                                                                | Cutout on checker / dark / white                            |

Each request chooses its pose source when it is created: **2D skeleton** (`pose` step) or **3D scene**
(`scene` step). The request's `summary.json` stores its own pipeline; everything else is shared.

All image generation uses **Qwen-Image-2.1-Turbo** (8 steps) at 896×1152 by default. The output size
of step 4 follows the skeleton's aspect ratio (~1 MP, multiples of 32).

### 3.1 Plan

- Uploaded identity images (and a reused identity) are shown to the LLM, which describes the character from them. The user's text wins where it conflicts.
- The identity mode is set from facts (uploads → reference, reuse → reuse, else generated), not chosen by the LLM.
- **Adjust:** the LLM rewrites every affected field so the feedback is fully applied (e.g. a colour change leaves no trace of the old colour).
- Output: JSON validated against a schema. On invalid JSON there is one repair retry, then a rule-based fallback (logged).

### 3.2 Identity

| Mode         | Input                  | Process                                                                                                                                                                                                                   | Adjust                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ------------ | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A. generated | plan's identity prompt | `/generate` (neutral standing, plain background)                                                                                                                                                                          | LLM revises **both** the identity prompt and the generation prompt, so a character change reaches step 4 (carried in the log as `generation_prompt`)                                                                                                                                                                                                                                                                                                                                                         |
| B. reference | uploaded image(s)      | **First attempt:** the LLM compares the upload with the plan's character description and writes an edit for every visible difference (outfit, hair, …), applied to the figure crop, so this step already shows the requested character. Then `/identity/analyze`: DWPose finds people → chooses one (largest / left / right / center) → face crop from face keypoints + figure cutout (BiRefNet) on light grey; warns about several people, small face, low resolution | **Crop keywords** (`left`, `right`, `center`, `largest`, `face only`, `original`, `figure`) re-crop the upload. **Appearance feedback** ("red leather jacket, short blonde hair") is turned by the LLM into an edit instruction; Qwen-Image edits the current identity image, the face crop is re-derived from the edited figure, and the same change goes into the generation prompt. Edits stack across attempts (listed in the log as `edits`); a crop change starts again from the upload and drops them |
| C. saved     | a saved identity (§5.4) | Copied from `identities/`; no generation (older requests: `reuse` links another request's identity)                                                                                                                       | not adjustable; "Use a saved identity" swaps in another one                                                                                                                                                                                                                                                                                                                                                                                                                                                  |

Generation receives the identity images as **references** (Qwen-Image-2.1 keeps identity from
reference images; no identity adapters are used).

**What the identity step shows is what generate uses.** In reference mode the generation prompt changes only together
with an edit of the image (or a crop change). Before 2026-11-30 the LLM could put a requested change into the prompt
alone, for example "apply the descriptions of the prompt". The identity then looked unchanged, and the change first
appeared in the generated image. Since then, the first attempt applies the requested character, and the LLM gets the
character description for every adjust. That first-attempt edit is applied again after a crop change.

**Standard front image from a reference (since 2026-12-02).** An upload is not used as it is: after the crop and
the first-attempt edit, the step generates the character's **standard front image** with that crop as the reference,
by the same method as the turnaround views (`turnaround.generate_views(…, views=["front"])`: standing front skeleton
via the ControlNet, "standing still and upright, arms relaxed at the sides, … front view, full body, plain light-grey
studio background", the plan's character description). The front becomes the identity (`identity_ref`, crop
`figure`, source `identity_front`) and the face crop is taken from it; the upload's crops stay logged as
`identity_source` (and `identity_pre_edit` before an edit). Inputs carry `standardize: true`; appearance adjusts then
edit the front image, a crop change generates the front again from the upload, and the feedback "keep the photo as
is" turns it off (older logs without the flag stay as they were). Tested 2026-12-02 on a scratch upload (arms crossed,
underwear; request: black leather jacket): the front stood upright, arms down, same face and hair, jacket applied;
~3.5 min for the first attempt including the LLM edit, and a later "make the skirt red" edited the front.

Reference-mode edits keep the face: the edit prompt tells the model to change only the requested
appearance and keep the face, identity, body shape, pose and framing. The image before each first
edit is logged with role `identity_pre_edit`. Tested on 2026-11-30: a jacket and hair change, then
glasses stacked on top, kept the same face; one edit takes roughly 1–2 minutes (LLM revision, model swap, edit, re-crop; not yet timed precisely).

### 3.3 Pose

- **Sources:** the user's pose photo (`--pose-ref` / "Pose photo" in the UI) → DWPose; or a generic grey-clothed figure generated from the plan's pose description → DWPose.
- **Skeleton:** OpenPose-18 body + 2×21 hand + 68 face + 6 foot points, stored as normalised JSON plus a rendered control image.
- **Adjust:** the LLM revises the pose-source prompt and keeps the seed. Photo-sourced poses are not adjustable by text.
- **3D edit:** "Edit in 3D" opens the 3D pose editor (§8.4). Saving creates a new pose attempt (`derivation: edit`, `mode: edited`).

### 3.3′ Scene (3D-scene requests)

- **Start:** the neutral pose (standing, arms slightly out, relaxed hands, camera in front, 50 mm). The local
  LLM turns the plan's pose description into **pose-edit operations**, and the editor applies them.
- **Operations** (applied in order; camera operations last, after the feet are put back on the floor):

  | Operation        | Example                                                       | Effect                                                                                                                                                                                                                                                                                    |
  | ---------------- | ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | `arm` / `leg`    | `{"op":"arm","side":"right","upper":"out","forearm":"up"}`    | Points the upper and lower segment in directions given in words, relative to the torso (arms) or hips (legs). The shoulder/hip twists so the elbow/knee bends as a hinge onto the second direction (0–150°)                                                                               |
  | `reach`          | `{"op":"reach","side":"both","target":"hip"}`                 | Puts the palm on a body point (hip, waist, belly, chest, heart, other shoulder, head, back of head, forehead, cheek, chin, mouth, neck, thigh, knee, other knee, lower back, other hand) with two-bone IK, turns the palm toward the body, and points the elbow naturally for that target |
  | `hand`           | `{"op":"hand","side":"left","preset":"fist"}`                 | Hand presets, or per-finger `curl` and `spread`                                                                                                                                                                                                                                           |
  | `rotate` / `set` | `{"op":"rotate","joint":"head","motion":"turn","degrees":30}` | Named motions of the body, spine, chest, neck, head, jaw, collarbones, shoulders, elbows, wrists, hips, knees and ankles, relative (`rotate`) or from neutral (`set`). Elbows, knees and the jaw are clamped to their range                                                               |
  | `camera`         | `{"op":"camera","view":"3/4","frame":"upper","focal_mm":85}`  | Views relative to where the body faces, orbit, tilt, focal length, framing (full / upper / portrait), zoom, roll                                                                                                                                                                          |
  | `reset`          | `{"op":"reset"}`                                              | Back to the neutral pose (a completely new pose)                                                                                                                                                                                                                                          |

  Anything that can't be applied is listed as a note on the review card.

- **Rendering:** the review page renders the scene (§8.5) through `vf/scene_jobs.py`. The step queues a render
  job and waits, and the open review page picks it up (polling every 1.5 s), renders it with a hidden editor
  and posts the export back. If no page claims the job within 90 s (no page open, or the CLI), the attempt
  fails with a hint; press Redo with the page open. Logs stay complete: each attempt stores its inputs (base
  scene + operations) and all outputs.
- **Outputs:** the skeleton over the render (`pose_overlay`), `scene_render`, `control` (the skeleton drawn
  by `/pose/render` from the exact keypoints), `depth_map`, `normal_map`, `body_mask`, `pose` JSON, and
  `scene` JSON with per-part visibility.
- **Render check and automatic correction:** the vision LLM compares the render with the plan's pose description and
  the reviewer's latest feedback.
  - If it differs, its complaint goes back to the LLM as a correction. The LLM sees the render and the operations so
    far, and adds fixes on top: no reset unless the whole pose is wrong. The scene is rendered again, up to
    `SCENE_CHECK_ROUNDS` = 2 times.
  - Earlier renders are kept (`scene_render_round`), and the card lists what was corrected. The review still decides.
- **Pose recipes:** the LLM's instructions include tested operation recipes for pose families it got wrong on its own:
  cross-legged, kneeling, squatting, sitting on a chair (legs crossed), lying on the back or front, bending forward with
  hands on knees, hands behind the back, running, walking, touching the head, pointing. Each recipe was rendered and
  checked before it was added.
- **Measured on 2026-12-01:** 15 pose descriptions through the real pipeline (a saved identity, scratch workspace).

  | Version | Right first time (render check) | After corrections (render check) | By eye |
  |---|---|---|---|
  | correction loop only | 7 / 15 | 8 / 15 | — |
  | + recipes, corrections build on the current pose | 12 / 15 | 13 / 15 | 11 / 15 |
  | + walking / touch the head / pointing recipes (the 4 misses rerun) | — | — | 14 / 15 |

  - Before the recipes, corrections started with a reset and repeated the same mistake (hands behind the back came out
    identical three times).
  - The render check passed two wrong poses (a hand "touching the hair" pointing straight up; "pointing" that looked
    like a salute), so its verdicts are advisory.
  - Remaining miss: "sitting on a chair with legs crossed". The chair isn't in the 3D scene and the check can't judge it.
  - Cost: about 20–40 s per correction round; 54 s on average for the scene step in the second run.
- **Adjust:** the feedback becomes operations on the previous attempt's scene. The LLM sees its render and
  the earlier requests, which are kept in the scene's `history`. Redo re-renders exactly.
- **Edit in 3D:** opens the scene editor; saving creates a new attempt (`derivation: edit`, `mode: edited`).
- **Redo of a failed attempt** that never got its inputs (e.g. the LLM call failed) starts again from the plan.
- **Lost LLM replies:** LLM calls time out after 5 minutes (`LLM_TIMEOUT_S`) and are retried once, then the agent falls
  back to its rules. Before 2026-11-30 a reply lost on the Tailscale link (the workstation answered in 36 s) left the
  step waiting 15 minutes and then failing.
- A pose photo can't be combined with the 3D source (the photo is copied as a 2D skeleton).

### 3.4 Generate

- References: the accepted identity images. ControlNet: the accepted skeleton (or the scene's exact skeleton).
- **Control strength:** 1.0 for detected poses, **1.4 for edited poses**, 1.0 for 3D scenes (their skeleton has hands, face and feet).
- **3D scenes** use one of three strategies (§11.7). The review card shows which, and Adjust switches with these words:
  - **AN (default):** skeleton plus the scene's normal map at 0.4, for the first half of the steps.
  - **A:** skeleton only ("more freedom").
  - **B:** Qwen-Image edits a grey version of the 3D render into the character, with the identity as image 2 and the
    skeleton as control ("closer to the 3D body"). References are 640 px, because two references plus the control don't
    fit at 768. B is checked for leftover mannequin: if more than 3% of the body still has the grey render's pixels, a
    warning says so. Switching strategy doesn't send the switch words to the prompt reviser.
  - The prompt's framing words are replaced by the scene camera's framing: full body, waist up, or head and shoulders.
- **View in words.** For 3D scenes and hand-edited poses the pose wording is stripped from the prompt, and that used to
  remove the view too. A skeleton looks nearly the same from the front and from behind, and the identity reference faces
  front, so the person came out facing the camera. Seen 2026-11-30: a back-view scene at pose match 0.21. Now the view
  is added back in words (logged as `view`):
  - 3D scenes: from the camera vs. the body's facing (front / three-quarter / side with which side / three-quarter back /
    from behind, plus "looking back over the shoulder" when the face is visible, and high or low angle).
  - Edited 2D poses: from the skeleton (no face points but ears or shoulders = from behind; one eye = side view).
  - Back views use skeleton only instead of the normal map (`strategy_note`), because a normal map can't tell front
    from back. In a test it turned a back view to the front even with the view phrase.
  - Tested on 2026-11-30, back-view scene, man in a suit, 3 seeds: without the phrase 0.25 / 0.91 / 0.88 (one turned to
    the front); skeleton only with it 0.83 / 0.89 / 0.90. A full request ("back to the camera") then scored 0.92.
- **Pose in words.** Stripping the pose wording (edited poses, 3D scenes, and since 2026-11-30 saved poses too) left the
  skeleton as the only instruction. For unusual poses Turbo then fell back to a standing figure drawn from the reference,
  a "mix" of identity and pose. Your requests on 2026-11-30 scored 0.24 and 0.50. The generate step now describes the
  target pose in one phrase (`pose_text`, logged; Redo reuses it):
  - 3D scenes: the vision LLM describes the scene's render. This is accurate, including the view.
  - Edited or saved 2D poses: it describes the skeleton image (arms, legs, sitting/standing only; the view comes from
    `skeleton_view`, because skeleton descriptions mistook a back view for front).
  - View words in the description are removed and replaced by the derived view.
  - **Cleaned before use (since 2026-12-02).** The LLM sometimes ignored "don't mention the mannequin" and wrote
    sentences such as "A nude mannequin is captured mid-air … The scene is viewed from a, emphasizing…". 52 of 295
    generate prompts contained "mannequin", several "nude", which pulls the image toward a bare figure. Removing only
    the view words also left fragments like "viewed from a". Redo reused the stored text, so every retry carried it;
    one request stayed at pose match ~0.6 for 23 attempts.
    - `_clean_pose_text` (`vf/steps.py`): mannequin / figure / body becomes "the person"; nude, bare, bald and similar
      words are removed; any clause about the view, camera, scene or background is dropped whole.
    - It also cleans a description stored by an older attempt and swaps it in the reused prompt.
    - The LLM's instruction now asks for a phrase that starts with "the person", with an example.
  - Saved poses used to keep the plan's own pose wording, so the prompt could contradict the skeleton (a saved side
    view prompted "facing forward, arms at sides"). They are now stripped like edited poses.
  - Experiment on 2026-11-30, hard poses (hands behind the head from a low camera, arms open from a high camera, a back
    view), 2 characters, fixed seeds:

    | Variant | Pose match (mean of 6) |
    |---|---|
    | as before (no pose words, skeleton 1.0) | 0.57 |
    | reference 512 px / face crop only / reference aligned to the skeleton | 0.58 / 0.59 / 0.61 |
    | skeleton 1.4 / 1.8 | 0.57 / 0.68 |
    | **pose in words** | **0.76**, and every pose visibly right |

    The reference image's layout was not the cause: with only a face crop as reference, the person still stood with the
    arms down. A full request ("hands behind her head", 3D scene) then generated the pose at 0.94.
- **VRAM:** each extra control image (the normal map) adds about 0.9 GB. The estimate counts it since 2026-11-30;
  before that, two skeleton + normal map jobs ran out of memory. Such jobs now get a smaller reference size (about
  576 px) through the 413 retry. For edited poses and scenes the LLM also strips pose wording from the prompt, because it conflicted with the skeleton; held objects are kept.
- **Depth (optional):** if the edited pose was saved with a depth map, it is sent as a second control, blurred 24 px at strength 0.5 (see §11.4 for why it's opt-in).
- **VRAM:** control jobs run in `no_kv_cache` mode. If the workstation refuses a job (HTTP 413), the step retries once at the suggested `ref_resolution` and records it as a note.
- **Advisory:** DWPose on the result vs. the target → pose-match score (0–1) and least-matching joints, plus the detected skeleton image.
- **Adjust:** the LLM revises the prompt. Wording like "different / another / new seed" changes the seed.
- **Model choice:** see §3.8. With FLUX.2 the Generate step sends only the skeleton and the identity figure (not the
  face crop), uses the character prompt, and skips the scene's normal map, depth and strategy B's render edit.

### 3.5 Refine

- Regions come from DWPose's face and hand keypoints. Each crop is expanded, upscaled to 1024², restored by Qwen-Image-2.1 (the identity image is a second reference for faces), **colour-matched** to the original crop and pasted with a feathered mask.
- **Only visible parts are refined.** DWPose predicts face and hand keypoints even when the part is hidden (in a pocket, behind the back, under an arm), and editing such a region paints a hand that isn't there. Two gates run before any edit:
  1. _Confidence:_ the part's mean keypoint confidence must be ≥ 0.5. If both hand predictions land on the same hand (box overlap > 0.5), the weaker one is dropped.
  2. _Visibility:_ the local vision LLM is shown each remaining crop and asked a yes/no question. If the check fails, only parts with confidence ≥ 0.85 are refined.
- Skipped parts and their reasons are logged in the step's advisory and drawn as grey boxes on the overlay. If nothing is visible, the input passes through unchanged.
- Measured on 2026-11-30 (22 hands: 14 from the workspace, 8 from test images): visible hands had confidence 0.78–0.98; hands behind the back 0.36–0.46; hidden hands in pockets or under arms 0.70–0.77, so confidence alone can't separate them. The LLM check classified every case correctly and adds about 20–30 s per refine (the LLM load plus the image model reload).
- **3D-scene requests:** if the generated image follows the scene (pose match ≥ 0.85), refine sends the scene's
  skeleton and per-part visibility (`regions_hint`). DWPose still locates the parts in the generated image.
  - A part hidden in the scene is skipped without the LLM.
  - A visible part that DWPose finds where the scene has it is refined without the LLM. A partly visible part also gets
    "keep the hidden part hidden" in its edit prompt.
  - A part DWPose finds elsewhere, or doesn't find at all, goes to the LLM check. Refining the scene's empty box once
    painted in a hand at the chin that the generated image had left at the side, so the scene's box is never refined alone.
  - "refine anyway" sends no hint.
  - Measured on 2026-11-30 (5 images from §11.7): 49.5 s on average with the hint vs 80.9 s with the LLM check. The
    kneeling scene's hidden hand was skipped without the LLM, and a partly visible hand was refined without added fingers.
- **Adjust keywords:** mention only `face` or only `hand(s)` to restrict regions; `skip` passes the image through unchanged; `different` / `new seed` retries with another seed; `anyway` / `force refine` refines without the visibility check.

### 3.6 Matte

- **Default:** BiRefNet_HR-matting at 2048 + blur-fusion foreground colour estimation (no hair halo, exact original pixels, ~3 s); alpha values ≤ 8 are cleared.
- **Alternative:** "use qwen re-render" on adjust → Qwen-Image-2.1 native RGBA extraction (re-renders the subject, ~20–60 s).
- Accepting this step completes the request: the cutout is copied to `final.png`.


### 3.7 Area edits (inpainting): identity and generate
"Edit an area" on the identity or generate review card opens the area editor (`inpaint.js`). Paint the part to change
(brush with a size slider, eraser, rectangle, undo) and say what it should become. Only that area changes: pixels
outside the painted area, beyond a thin blend ring, are the original's, bit for bit.
- **New attempt:** the area edit is a new attempt of the same step (review decision `inpaint`, `derivation: inpaint`).
  The mask is stored (`inpaint_mask`) and the result outlined in red (`inpaint_overlay`); the card shows a before/after
  slider. The attempt keeps the previous attempt's inputs, so Adjust, Redo (bit-identical, same seed) and the next
  steps behave as before. Edits stack: the next area edit starts from this result.
- **Workstation:** `POST /inpaint` crops a box around the mask (+25%, min 64 px), scales it to about 1 MP and changes
  it. A colour offset is measured on the ring just outside the mask, using only pixels the model left unchanged; a
  whole-crop colour match would undo a requested colour change. The mask is grown by the feather and pasted back.
  - **Default, crop and edit:** Qwen-Image-2.1 edits the crop from the instruction. For generate-step edits the
    identity is image 2, for edits that touch the face.
  - **"Regenerate the area from scratch"** (checkbox): masked generation through Fun ControlNet-Union's inpaint inputs
    (keep-mask + the image with the area greyed out). The latents outside the mask follow the original at every step.
    The LLM first rewrites the instruction as a description ("replace the sneakers with red boots" → "red leather
    ankle boots"). Better for shape changes; peaks at 14.5 GB, and if refused it retries smaller.
- **Identity edits** also change the generation prompt the same way, so generate draws what the identity shows.
  Tested 2026-11-30: red ankle boots painted onto an identity were drawn by generate (pose match 0.99). For uploads used
  as figure + face, the face crop is re-derived. An accepted area-edited identity is saved to the library as a new
  identity.
- No new model: Qwen-Image-2.1-Turbo and the ControlNet already installed.

---

#### Turnaround views (front, left, back, right)
Identity requests make the views as separate reviewed steps, one at a time (§3.0); the identity image is the front.
In the older pipeline, every identity attempt also shows the character **standing still from four sides**
(`vf/turnaround.py`, added 2026-12-01). They are artifacts with role `identity_view` and `view` (`front` / `left` / `back` / `right`); they are
kept apart from `identity_ref`, so the generate step still uses only the identity image.

- **How:** one generation per view: the identity image as reference, a standing skeleton seen from that side
  (ControlNet, built from a canonical 3D figure turned around the vertical axis) and the prompt
  "the person in the reference image, {appearance}, standing still …, {view}". `{appearance}` is the vision LLM's
  description of the identity image (clothes, hair; no pose), so edits made to the image are described too.
- **Profiles:** the model draws every side view facing image-right, whatever the skeleton or the wording says. The
  right view is generated directly. The left view is generated from the **mirrored** identity image and mirrored
  back, which gives the person's real left side with asymmetric details on the correct side. DWPose checks the
  facing direction (nose vs ears, toes vs heels); a profile facing the wrong way is generated again with another seed
  (`IDENTITY_VIEW_RETRIES = 2`), and a warning remains if it still fails.
- **When they are made:** after the identity image, on every attempt that changes it (generated, reference, edits,
  area edits). A redo whose identity image is unchanged and a saved identity with views keep the existing views.
  **New views** (review button, decision `views`, derivation `views`) generates them again with other seeds and
  keeps the identity image.
- **Saved with the identity** (§5.4) as `{id}.view_front.png` … `{id}.view_right.png`.
- **Cost:** about 40 s per view on the 5060 Ti (~3 min per attempt, more with retries), plus ~10 s for the
  description. `IDENTITY_VIEWS = False` in `vf/config.py` turns them off.
- Comparison of methods: §11.9.

### 3.8 Image model choice (every generation)
Owner requests 2026-12-02 (Generate) and 2026-12-03 (every step and sub-step).

| Model | What it is | Notes |
|---|---|---|
| `turbo` | Qwen-Image-2.1 Turbo, 8 steps (default) | Everything, including RGBA and masked area regeneration |
| `base` | Qwen-Image-2.1, 40 steps | About 4× slower |
| `flux2` | FLUX.2 klein 9B, 4 steps (experimental, §11.10) | Text-to-image and reference edits; with a skeleton the RefControl pose LoRA is switched on ("apply pose from image 1 with reference from image 2"). vf-ws only |

Where it is chosen:
- **New request:** "Image model" for every image the request generates (stored as `summary.image_model`; old
  requests and the CLI default to Turbo).
- **Each generating step's card:** **Model** + **Run on this model** re-runs the attempt under review with the same
  inputs and seed on the chosen model (`derivation: model`; chips say "#10 on turbo"). Later Adjust / Redo / New
  views keep that attempt's model. Steps: identity (text-to-image, reference edits, the standard front image, the
  turnaround views), the separate view steps of identity requests, pose (the generated pose photo), generate, refine,
  and area-edit attempts (the edit is re-run on the chosen model). Not shown where nothing is generated (saved identity
  or pose, photo or 3D-editor skeletons, a skipped refine), with the reason.
- **Area editor:** a model list (default: the model of the attempt being edited).
- A step's first attempt uses the request's model, not the model picked on an earlier step's card.

What FLUX.2 can't do (refused with a message before anything runs): native RGBA (Matte's "Qwen re-render"),
image-to-image, and "Regenerate the area from scratch" (masked generation through Qwen-Image's ControlNet). Matte,
plan and the 3D scene step have no model choice (BiRefNet, the LLM and the browser render don't generate images).

Workstation (`services/stages/flux2.py`): `/generate`, `/refine` and `/inpaint` take `model` (turbo / base / flux2);
FLUX.2 runs through `Flux2Engine.generate`, which takes the Qwen engine's arguments.
- Transformer FP8 on the GPU (~9–10 GB); the pose LoRA is kept apart and added in forward hooks only when a skeleton is
  given; the text encoder (Qwen3-8B) stays bf16 in CPU RAM (~16 GB) and is streamed to the GPU per layer.
- FLUX.2 and Qwen-Image can't both stay loaded (their text encoders need ~16 GB and ~21.5 GB of the 30 GB RAM), so
  the first image after switching takes about 1–1.5 minutes longer (unload, load); later ones ~10–20 s.
- The GPU cache is released after each FLUX image: without that, DWPose (checking a side view's direction) could not
  start next to it (seen 2026-12-03, the left view failed with a CUDA allocation error).
- Code (Mac): `config.GENERATE_MODELS`, `steps._model` / `_attempt_model`, `Orchestrator.MODEL_STEPS` /
  `model_applies` / `rerun_model`, `POST /api/requests/{id}/model`, `GET /api/models`.

## 4. Human review

Every step ends in `awaiting_review` (or `failed`, which is reviewed the same way).

**Stalled requests and Recover (since 2026-12-03).** A step's log is written only when it finishes. If the console
or the workstation's services stop while a step runs (seen 2026-12-03: `Linger=no` on vf-ws stopped every user service
whenever the last SSH session closed), the request stays `running` with no attempt to review, and Redo / Undo / going
back all refuse it. The console shows such a request as **stalled** (status `running` but no action of this console
behind it) with a **Recover** button (tap twice). `Orchestrator.recover` writes the cut-off attempt as a `failed` log
with an `interrupted` note (the decision that started it, e.g. the Adjust text, which is put back in the Adjust box)
and the previous attempt's inputs, and puts the request back under review: Redo, Adjust, Undo or going back to an
earlier attempt then work as usual. A cut-off first attempt of a step is redone from scratch. Playground runs left
`queued`/`running` are marked failed when the console starts.

| Action                                    | Effect                                                                                                                                                                  | Available                                   |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| **Accept**                                | Marks the attempt accepted; runs the next step (or completes the request after matte)                                                                                   | not on failed attempts                      |
| **Adjust** + feedback                     | New attempt of the same step, with inputs changed from the feedback                                                                                                     | all steps except reuse / photo-sourced pose |
| **Redo**                                  | New attempt with **identical inputs** (same seed)                                                                                                                       | always                                      |
| **Edit in 3D**                            | New pose attempt from the 3D editor                                                                                                                                     | pose step                                   |
| **Edit an area**                          | New attempt where only the painted area changes (§3.7; decision `inpaint`)                                                                                              | identity, view and generate steps           |
| **New views**                             | New attempt with new turnaround views (other seeds); the identity image stays (§3.2; decision `views`)                                                                  | identity step (older pipeline)              |
| **Try another seed**                      | New attempt of the same view with another seed (§3.0; decision `views`, derivation `seed`)                                                                              | view steps of identity requests             |
| **Undo to step k** / **Branch from here** | Starts a new branch after accepted attempt _k_; the step after _k_ runs again. Also works after completion (the old `final.png` is withdrawn; its image stays archived) | not on rejected requests                    |
| **Go back to this attempt**               | Any earlier attempt (a retry, adjustment, area edit, another seed…) is under review again: a new log copies its result and inputs (derivation `revisit`, `revisit_of`; no GPU run), hung under the original's parent so the steps accepted before it on its branch are the chain again. The attempt that was under review is marked `abandoned`; after completion the final files are withdrawn. In the UI: the "Earlier attempts of this step" strip on the review card, or select any attempt in the history tree | not on rejected requests, failed attempts or source logs |
| **Reject**                                | Stops the request permanently (`status: rejected`); everything stays archived                                                                                           | always (two-click confirm in the UI)        |

Advisory information (pose match, detected point counts, alpha statistics, identity warnings,
VRAM notes) is displayed but never decides anything.

---

## 5. Workspace and logs

The workspace lives **only on the Mac**: `vision_factory/workspace/` (override with `VF_WORKSPACE`).

```
workspace/
  identities/                       global identity assets, shared by all requests (§5.4)
    {identity_id}.png                     the identity image; {identity_id}.face.png the face crop
    {identity_id}.json                    label, character description, generation prompt, source request/log
  poses/                            global pose assets (2D skeletons and 3D scenes)
    {pose_id}.png                         preview (skeleton on its source, or the 3D render)
    {pose_id}.control.png                 the skeleton sent to the ControlNet (+ .pose_overlay, and for 3D
                                          scenes .depth_map, .normal_map, .body_mask)
    {pose_id}.json                        the pose JSON (+ the scene JSON for 3D scenes), label, source
  requests/                         every request, one folder each
    {request_id}/                   e.g. 20261128-234207-c9c6f8
      intermediates/{uuid}.{png|jpg|json} every image, skeleton, plan, 3D pose — never overwritten
      logs/NNNN_{step}.json               one file per attempt (0001_input, 0002_plan, …)
      final.png                           RGBA result (present only while the request is completed)
      summary.json
```
Request folders moved from the workspace root into `requests/` on 2026-11-30.
Asset ids are random UUIDs. Images keep their source format (PNG), and data sits next to them as JSON.

### 5.1 Step log (`logs/NNNN_{step}.json`)

| Field                                                            | Meaning                                                                                                                                                                                                   |
| ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `seq`, `step`, `attempt`                                         | Global sequence number, step name, attempt number of that step                                                                                                                                            |
| `parent_seq`                                                     | The log this attempt builds on (a fresh attempt → the accepted previous step; adjust/redo/edit → the attempt it derives from)                                                                             |
| `derivation`                                                     | `fresh` \| `adjust` \| `redo` \| `edit` \| `revisit` (+ `revisit_of`)                                                                                                                                                                  |
| `status`                                                         | `awaiting_review` \| `failed` \| `recorded` (input log)                                                                                                                                                   |
| `mode`                                                           | identity mode (`generated` \| `reference` \| `reuse`) for identity logs                                                                                                                                   |
| `inputs`                                                         | Everything needed to re-run: prompt, params (seed, model, size, `ref_resolution`, `control_scale`, `depth_scale`), artifact descriptors used, agent revision                                              |
| `service`                                                        | Endpoint, host, model names, full workstation metadata (VRAM mode, peaks per phase, timings)                                                                                                              |
| `agent`                                                          | Engine (`local` \| `rules`), model, call timings, notes                                                                                                                                                   |
| `outputs`                                                        | `artifacts` (descriptors) and `data` (e.g. the plan)                                                                                                                                                      |
| `advisory`                                                       | Pose match, warnings, alpha stats, notes                                                                                                                                                                  |
| `gpu_seconds`, `error`, `traceback`, `started_at`, `finished_at` |                                                                                                                                                                                                           |
| `review`                                                         | `null` until reviewed, then written **exactly once**: `{decision, feedback, reviewer, at}`; decisions `accept`, `reject`, `adjust`, `redo`, `edit`, `abandoned` (set by an undo or a go-back on an unreviewed attempt) |

Logs are append-only; the only mutation is filling `review` once.

### 5.2 Artifact descriptors

`{uuid, kind, source, file, role, width, height, mode}`. Artifacts from another request (identity
reuse) carry `request_id` and are linked, not copied.

| Role                                                                        | Produced by                                                          |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `identity_upload`, `pose_upload`, `depth_upload`                            | user inputs                                                          |
| `plan`                                                                      | plan                                                                 |
| `identity_ref`                                                              | identity                                                             |
| `identity_pre_edit`                                                         | identity (reference mode: the crop before the first appearance edit) |
| `pose_source`, `pose_overlay`, `control`, `pose`, `pose3d`, `depth_control` | pose                                                                 |
| `candidate`, `pose_check`                                                   | generate                                                             |
| `refined`, `refine_overlay`                                                 | refine                                                               |
| `final_candidate`                                                           | matte                                                                |

### 5.3 `summary.json`

`request_id`, `prompt`, `pipeline`, `status` (`in_progress` \| `running` \| `awaiting_review` \|
`completed` \| `rejected`), `current_step`, `current_seq`, `accepted_chain` (list of `seq`),
`final_artifact`, `final_file`, `gpu_seconds_total`, timestamps.

The accepted chain is derived by following `parent_seq` links and keeping logs whose review is
`accept`. This is also how agent tools can rebuild the context of a request.

### 5.4 Global assets: identities, poses and images (`vf/assets.py`)
- **Images** (`images/{id}.png` + `.json`, added 2026-12-01): accepted Generate, Refine and Matte results. The record
  keeps `step`, `prompt`, `rgba` (matte) and `sources` (identity / pose / image ids), so refining a generated
  image finds its identity for face restoration.
- **Saved automatically:** accepting an identity, pose or scene attempt saves its result to `identities/` or
  `poses/`. An identity is saved with its turnaround views (`{id}.view_front.png`, `view_left`, `view_back`,
  `view_right`); a request that uses it gets the views without generating them again. The accepted log's review records it as `saved_as: {kind, id}`. Attempts that only used an asset are
  not saved again.
- **Used by any request:** in the new-request form ("Saved identity", "Saved pose"), or during review
  ("Use a saved identity / pose" on the identity, pose and scene cards). A 3D-scene request needs a saved 3D scene.
  The asset's files are **copied** into the request's `intermediates/` (artifacts carry `asset_id`) and the log
  records the asset id (`mode: "asset"`).
- **Swapping in a saved identity** during review: the LLM rewrites the character in the generation prompt and keeps
  pose, framing and style. The review decision is `replace`; the new attempt has `derivation: asset`.
- **Library** (header button): browse both kinds, open the source request, and delete (click twice). Deleting removes
  the asset's files only; requests that used it keep their copies, so their history stays complete.
- CLI: `vf assets [identity|pose]`, `vf assets --delete KIND ID`, `vf new … --identity ID --pose ID`.
- Requests made before the store existed were imported once on 2026-11-30 (`Assets().backfill()`): 17 identities and
  20 poses. Older logs may still link an identity from another request (`mode: reuse`); that keeps working.

---

## 6. Models

All weights live in `~/Desktop/vision_factory_services/models/<org>__<repo>` (downloaded by
`download_models.sh`, not the global Hugging Face cache).

| Model                                                     | Role                                                                                                                    | Precision / residency                                                                            | VRAM              | License                                                           |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ | ----------------- | ----------------------------------------------------------------- |
| Qwen-Image-2.1-Turbo (7B DiT, 8 steps)                    | all image generation and edits                                                                                          | transformer FP8 (torchao, per-row dynamic) on GPU; VAE on GPU (768 px tiles)                     | 7.3 GB            | Qwen Research (non-commercial)                                    |
| Qwen-Image-2.1 (40 steps)                                 | installed, **not used by the pipeline yet**                                                                             | same                                                                                             | 7.3 GB            | Qwen Research                                                     |
| Qwen-Image-2.1 text encoder (Qwen3-VL fine-tune, 17.5 GB) | prompt + reference-image encoding                                                                                       | bf16 in **pinned CPU RAM**, streamed to GPU per layer                                            | ~1.2 GB transient | Qwen Research                                                     |
| Qwen-Image-2.1-Fun-ControlNet-Union                       | pose (and depth) control                                                                                                | FP8 blocks (`before_proj`, `control_img_in` bf16); loaded block by block; released before decode | 3.7 GB            | Qwen Research                                                     |
| DWPose-L + YOLOX-L (ONNX)                                 | whole-body keypoints                                                                                                    | ONNX Runtime CUDA                                                                                | ~1 GB             | Apache-2.0                                                        |
| BiRefNet_HR-matting                                       | background removal, figure cutouts                                                                                      | fp16                                                                                             | ~1 GB             | MIT                                                               |
| SMPL-X v1.0 (neutral / male / female)                     | 3D body for the planned 3D-scene pipeline: 10,475 vertices, 55 joints (body, fingers, jaw, eyes), 10 shape coefficients | CPU-only asset: converted once to skinned glTF, posed in the browser                             | —                 | SMPL-X licence (non-commercial research); downloaded by the owner |
| Qwen3.5-9B                                                | agent LLM (vision-language)                                                                                             | FP8, loaded on demand                                                                            | 10.7 GB           | Apache-2.0                                                        |

**SMPL-X assets.** The owner downloads the model from the SMPL-X site. Only the `.npz` files are copied
to `models/smplx/`, which is git-ignored; the `.pkl` copies are not used, because loading them runs pickle.
`tools/build_smplx_assets.py` reads the `.npz` files with `allow_pickle=False` and writes, per gender, to
`models/smplx/build/`:

- `body_<gender>.glb`: a skinned mesh in metres, +Y up, facing +Z. Rest-pose joints come from the joint
  regressor, and each vertex keeps its 4 largest skin weights (at most 4.7% of weight dropped).
  The 10 shape coefficients are morph targets.
- `body_<gender>.json`: joint names and parents, rest joint positions, joint offsets per shape coefficient
  (so the bones follow the body shape), relaxed-hand means, the source file's SHA-256, and the points the
  skeleton export needs: 68 face landmarks (the 17 jaw-contour points of the frontal bin plus the 51 static
  ones, as barycentric points on mesh faces) and the vertex ids of the nose, eyes, ears, fingertips, toes and heels.

Checked against the official `smplx` package on 2026-11-30. Joints match exactly. Vertices differ by
2.2 mm on average (95th percentile 5.7 mm, max 11.9 mm) under a random pose, because glTF skinning has no
pose-corrective shapes and is limited to 4 weights. For that check, `smplx` was given a pickle-free copy of
the file.

`Bingsu/adetailer` YOLO weights are downloaded but **unused**: they are pickled `.pt` files, so face
and hand regions come from DWPose instead.

---

## 7. Workstation service (GPU)

### 7.1 Layout

```
~/Desktop/vision_factory_services/        (git repository)
  .venv/                     Python 3.12, PyTorch 2.14.1+cu130
  services/api.py            FastAPI app (endpoints below)
  services/stages/           generate.py, controlnet.py, pose.py, matte.py, refine.py, identity.py, llm.py
  common/                    config.py, model_manager.py, gpu.py, imageio.py
  models/                    weights (git-ignored)
  logs/                      api.log, probe outputs (git-ignored)
  tools/                     probes, smoke tests, ram_watchdog.sh
  download_models.sh · requirements.txt · deploy/vf-api.service
```

### 7.2 API reference

Base URL `http://<vf-ws-ip>:8000` (Tailscale address only; no authentication — the tailnet is the
boundary). Images travel as base64 PNG/JPEG.

| Endpoint                                             | Purpose                                          | Main inputs → outputs                                                                                                                                                                                                                                                                                                                         |
| ---------------------------------------------------- | ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /health`                                        | GPU/RAM status, busy job, queue, loaded models   | —                                                                                                                                                                                                                                                                                                                                             |
| `GET /models`                                        | Registered models, residency, VRAM/RAM figures   | —                                                                                                                                                                                                                                                                                                                                             |
| `POST /generate`                                     | Text-to-image, reference-based edits, ControlNet, image-to-image | `prompt`, `model` (`turbo`\|`base`), `references[]` (≤10), `width`/`height`, `steps`, `seed`, `ref_resolution`, `vram_mode` (`auto`\|`standard`\|`no_kv_cache`), `rgba`, `control_image`, `control_scale`, `extra_controls[]` (`image_b64`, `scale`, `kind`, `end`), `init_image` + `strength` (image-to-image: the last `strength` share of the sigma schedule, from the encoded image noised to its first sigma) → `image_png_b64`, `meta` (VRAM mode, estimate, peaks per phase, timings) |
| `POST /pose/extract`                                 | DWPose                                           | `image_b64` → `pose` JSON, `summary`, skeleton PNG, overlay PNG                                                                                                                                                                                                                                                                               |
| `POST /pose/render`                                  | Skeleton image from pose JSON                    | `pose`, `width`, `height`, `background_b64` → PNG                                                                                                                                                                                                                                                                                             |
| `POST /identity/analyze`                             | Mode B identity                                  | `image_b64`, `select` → face PNG, figure PNG, people, warnings                                                                                                                                                                                                                                                                                |
| `POST /refine`                                       | Face/hand restoration (visible parts only)       | `image_b64`, `identity_b64`, `regions`, `style`, `seed`, `verify` (default true), `regions_hint` (3D scene: `pose`, `visibility`) → PNG, overlay, refined `regions`, `skipped` (with reasons), `meta.verify`                                                                                                                                                                                   |
| `POST /inpaint`                                      | Area edit (§3.7)                                 | `image_b64`, `mask_b64` (white = change), `instruction`, `identity_b64`, `method` (`edit`\|`inpaint`), `seed` → PNG, overlay PNG, meta (box, work size, timings) |
| `POST /matte`                                        | Background removal                               | `image_b64`, `method` (`birefnet`\|`qwen`), `resolution`, `decontaminate` → RGBA PNG, alpha stats                                                                                                                                                                                                                                             |
| `GET /body/model?gender=` · `GET /body/meta?gender=` | SMPL-X body assets (static, no GPU)              | `neutral` / `male` / `female` → skinned glTF · joint and shape JSON. 404 until the assets are built                                                                                                                                                                                                                                           |
| `POST /llm/chat`                                     | Local LLM                                        | `messages` (text / `image_b64` parts), `max_new_tokens`, `temperature`, `thinking` → `text`, `reasoning`, `usage`, timings                                                                                                                                                                                                                    |
| `POST /admin/unload`                                 | Free one model or all                            | `name` (optional)                                                                                                                                                                                                                                                                                                                             |

Errors: **413** job too large even in `no_kv_cache` (body includes `max_ref_resolution`), **507** out
of GPU memory / insufficient RAM, **422** bad input, **500** other failures (logged in `logs/api.log`).

### 7.3 ModelManager

- One GPU job at a time; other requests queue.
- Each model declares `resident_gb`, `load_peak_gb`, `ram_gb`, `ram_load_peak_gb`, and dependencies (`requires`, e.g. both Qwen engines need the text encoder).
- Before a load it evicts least-recently-used models until **VRAM ≤ 14.5 GB budget** and **≥ 3 GB system RAM stays available**; otherwise it refuses (507). On an unexpected OOM during load it evicts everything not needed and retries once.
- Big jobs (generate, refine) run **exclusive**: models they don't need are unloaded first.
- Unloading releases PyTorch's pinned host cache (`torch._C._host_emptyCache()`), without which RAM was never returned.

### 7.4 VRAM policy for generation

The service estimates three peaks (encode / denoise / decode) from output size and reference sizes,
with coefficients fitted from measured runs (estimates within ~0.05 GB):

- References resized to `ref_resolution`² (default 768).
- The reference **KV cache is freed after the last denoising step**, and the **ControlNet is released before decode**, so decode stays at ~11 GB.
- Mode choice: `standard` (KV cache on) if it fits, else `no_kv_cache`, else **refuse with 413** and the largest `ref_resolution` that would fit. One automatic retry in `no_kv_cache` on OOM. ControlNet jobs always use `no_kv_cache`.

### 7.5 ControlNet adapter

The Fun ControlNet-Union (VideoX-Fun format) is attached to the diffusers transformer with hooks:
block 0's pre-hook runs the 16 control blocks on block 0's exact inputs, with control features only
on the **target image tokens** (text and reference tokens get zeros — this is what makes control work
together with identity references). Even blocks add the summed control output. Several control images
(skeleton + depth) each get their own pass; outputs are summed with per-control strength and an
optional step window (`end`).

---

### 7.6 Two workstations (`vf/client.py`, `config.API_HOSTS`, `config.HOST_AVOID`)

- **Hosts:** `vf-ws` (Ubuntu, <vf-ws-ip>) and `vf-ws2` (Windows 11 + WSL2 Ubuntu 26.04, <vf-ws2-ip>). Same git
  commit, same package versions (`uv pip freeze` identical), same model revisions (file sizes checked).
  The list comes from `VF_API_URLS="label=url,…"` (set in vf-web's unit on vf-ws); `VF_API_URL` alone means one
  host; with neither, the console uses a GPU service on the same machine (`http://127.0.0.1:8000`). The services
  bind to `VF_HOST` (default `127.0.0.1`), set in each `vf-api` unit to the machine's Tailscale address. No address is
  in the code (since 2026-12-04, for the public repository).
- **Choice per step:** every UI action / CLI command runs in `client.session()`, which picks the reachable host
  with the least work (this process's steps there + its `busy` flag + `queue_depth`; ties go to `vf-ws`) and keeps
  the whole step there, so its models stay loaded. An unreachable host is asked again after 30 s.
- **Heavy calls avoid vf-ws2:** Windows keeps part of that card's VRAM, so jobs that need nearly all 16 GB spill
  into system RAM and run 3–4× slower (measured 2026-12-02: ControlNet generate 140–167 s vs 45 s, refine 144 s vs
  93 s; a plain generate is equal, 16 s warm). `HOST_AVOID = {"vf-ws2": ("control", "refine")}`: a ControlNet
  generate, a masked-generation area edit or a refine from a step on vf-ws2 is sent to vf-ws (queuing there).
- **Logs:** a step's `service.host` lists every host it used, e.g. `vf-ws2+vf-ws`. The UI header shows both hosts.
- **vf-ws2 settings** (in its `vf-api.service`): `VF_RAM_FLOOR_GB=1.5`; `VF_TE_PIN=0` (WSL refuses to pin more than
  ~14 GB, so the text encoder is pinned layer by layer while copied: same output); `PYTORCH_CUDA_ALLOC_CONF=
  garbage_collection_threshold:0.8` (expandable segments fail under WSL: "Failed to create GPU mapping", then an
  allocator assert). Windows `.wslconfig`: `memory=29GB`, `swap=8GB`, `vmIdleTimeout=-1`.
- **vf-ws2 only runs while WSL runs:** after a Windows reboot, open Ubuntu once (linger is on, so the service then
  starts by itself). Until then the Mac uses vf-ws alone.

## 8. Console application (runs on vf-ws)

### 8.1 Layout

```
vision_factory/
  vf/            config.py · client.py (REST) · workspace.py · assets.py · orchestrator.py · steps.py · scene_jobs.py
                 turnaround.py · agent.py · advisory.py · cli.py
  vf/web/        server.py (FastAPI) · static/{index.html, app.js, style.css, pose3d.js, body3d.js, scene.html, vendor/three/}
                 (vendor/three: three 0.187.0 core, Orbit/TransformControls, GLTFLoader + utils; npm tarball sha512-verified)
                 /api/body/{model,meta}: the SMPL-X assets, fetched from the workstation and cached in memory (never written to disk)
                 /api/scene/check: DWPose on a 3D-editor render vs. its exported skeleton (stores nothing)
                 /api/scene/jobs/next, /api/scene/jobs/{id}: render jobs of the scene step (vf/scene_jobs.py)
                 /api/scene/ops: text -> pose-edit operations for the editor's text box
                 POST /api/requests: a new request: category + prompt, identity_asset, pose_asset, image_kind/id/role, images (§3.0)
                 /api/requests/{id}/scene_edit: a scene saved in the editor becomes a new scene attempt
                 /api/assets?kind=, DELETE /api/assets/{kind}/{id}, /assets/{kind}/{file}: the library (§5.4)
                 /api/requests/{id}/use_asset: swap a saved identity / pose into the step awaiting review
                 /api/requests/{id}/inpaint: area edit of the identity / generate attempt awaiting review (§3.7)
                 /api/requests/{id}/views: another seed for the view awaiting review (§3.0), or new turnaround
                 views for an older request's identity attempt (§3.2)
                 /api/requests/{id}/revisit {seq}: go back to an earlier attempt (§4; no GPU run)
  tools/         smoke_generate.py · smoke_vram.py
  workspace/     requests/, identities/, poses/ (git-ignored if put under git)
  .venv/         Python, requirements.txt (fastapi, uvicorn, pydantic, pillow, python-multipart)
```

### 8.2 Review UI — `vf-web` service on vf-ws → http://<vf-ws-ip>:8765

- **Where it runs:** systemd user unit `vf-web.service` on vf-ws (`~/Desktop/vision_factory`, its own `.venv`),
  bound to the Tailscale IP only, so only tailnet devices reach it (no login screen). Log: `logs/web.log`.
  It starts at boot once linger is on (§9); `vf-api` is a separate unit, so restarting one never kills the other.
- **Phone (since 2026-12-02):** at ≤ 760 px the list and the request are two screens (“‹ Requests” or the back
  gesture returns; the address `#<request id>` can be bookmarked); Library and the 3D editor sit in the “⋯” menu;
  dialogs are full-screen sheets with the buttons at the bottom; images fill the width and come as ≤ 1024 px
  previews from `/thumb` (the full file opens in the lightbox, with a ✕ to close). The Library is a sheet with a sticky header (title + Close, then the three tabs), its explanation clamped to two lines (tap to expand), and 2 columns of cards with sharper previews (`?w=480`); tapping a card's image opens it full size; in pick mode “Use” fills the card's width and an identity's four views are a row of buttons under it. Touch screens get 36–40 px
  buttons and 16 px inputs (no iOS zoom on focus). The area editor paints with one finger and pinch-zooms / pans
  with two (also the mouse wheel on desktop; “Fit view” resets); the canvas holds the image at full size, so zoomed
  painting is precise, and the brush keeps its on-screen size at any zoom. The 3D editors stack the panel under the
  view; one finger orbits or drags a joint, two fingers zoom and pan (OrbitControls). “Add to Home Screen” opens
  it full screen (`manifest.webmanifest`, `icon-180/512.png`).
- **3D scene renders need an open page in the foreground:** iOS pauses background tabs, so a Pose step started from
  the phone fails after 90 s if the phone locks or switches apps before the render is picked up (the step can be
  redone). A phone renders a scene in about 8 s.

- **Sidebar:** "+ New request" with a category tab (Identity · Pose · Generate · Refine · Matte) and that category's
  fields: prompt, reference images, library pickers (saved identity, saved 3D pose, or any library image, including
  an identity's four views, for Refine and Matte) and a disk upload. Below it, a category filter and the request list
  (old multi-step requests are hidden).
- **3D scenes:** keep a review page open while a Pose request runs; the page renders it (§3.3′).
- **Library** (header): Identities (with their four views), Poses, Images (§5.4). "Use a saved pose" on the Pose
  review card.
- **Sources card:** a category request shows what its step works on (identity and views, pose, input image).
- **Request view:** pipeline chips, the review card of the current step, the final image with background toggles and download, and a **history tree** of every attempt (green = accepted chain; click to inspect any log; "Go back to this attempt", "Branch from here"). Under the review card, "Earlier attempts of this step" shows the step's other results as thumbnails: one click goes back to one.
- Steps run in background threads; the page polls (2 s while busy, 10 s idle) and only redraws when data changes. Feedback drafts survive redraws. One action per request at a time (HTTP 409 otherwise). UI files are served `no-cache`.

### 8.3 CLI — on vf-ws: `ssh vf-ws 'cd ~/Desktop/vision_factory && .venv/bin/python -m vf …'`

`new "PROMPT" [--ref IMG …] [--pose-ref IMG] [--reuse REQ[:UUID]]` · `session …` (interactive) ·
`session --resume [REQ]` · `accept` · `reject` · `adjust "FEEDBACK"` · `redo` · `undo --to SEQ` · `revisit SEQ` (go back to an earlier attempt) ·
`status [REQ]` · `show [REQ] [SEQ]` · `list` · `health`. `--no-open` disables opening images in Preview.

### 8.4 3D pose editor (`pose3d.js`, three.js 0.187 vendored, MIT)

- **Start:** the step's 2D skeleton lifted to 3D from bone lengths (depth = √(L² − d²), L from the longer observed side). A saved 3D pose reopens as saved.
- **What you pose is a 3D body**, not a skeleton. It is built procedurally on the rig, so every part sits exactly on the skeleton that is sent to the image model:
  - a smooth torso made from a width/depth profile, split at the waist so the chest turns against the hips;
  - a head with eyes, nose, ears and hair, so front and back are obvious;
  - tapered limbs, hands with fingers from the detected hand points, and feet.
  - The person's **right side is warm-coloured, the left side cool**. Proportions scale with the torso length.
  - "Show skeleton" overlays the actual control skeleton, with the body turned see-through. No model files are downloaded.
- **Edit:** hovering a body part highlights it and names it.
  - Dragging an arm or leg part swings it around its parent joint: the grabbed point follows the cursor and bone lengths stay fixed.
  - Clicking a part opens the rotation rings that move that part: forearm → elbow, upper arm → shoulder, hand → wrist, head → head, chest → upper body, hips → whole body.
  - Also available: move the whole body, flip the clicked part's depth, copy a limb's pose to the other side, undo, and front/side/top views.
- **Hands, face, feet** ride rigidly on wrist, head and ankles; rotating a wrist turns its hand. The head's neutral orientation is upright on the torso, with its turn taken from the ear line (the lifted nose depth is unreliable).
- **Depth map:** rendered from the same body ("Experimental", off by default; §11.4).
- **Camera:** orthographic; the frame equals the output image, and the view you leave is the generation camera. Saving is refused if any visible point is outside the frame.

### 8.5 3D scene editor (`body3d.js`; preview page `/scene.html`)

The editor of the scene step (§3.3′): "Edit in 3D" on a scene review card. The same page also runs hidden
to render scene jobs. A stand-alone preview page, linked from the header ("3D scene editor (preview)"),
exports, checks the export with DWPose (`/api/scene/check`), and saves nothing.

- **Text box:** "Describe a change" sends the words and the current render to the local LLM
  (`/api/scene/ops`). The operations it returns are applied as one undoable change. "Apply" only changes the body in the editor
  (the window stays open to keep adjusting; nothing is sent until "Use this scene"). "Apply & use" applies the
  change and then uses the scene, which closes the editor. The Cancel / "Use this scene" row stays pinned to the
  bottom of the panel while it scrolls. Closing always removes the window, even if freeing a WebGL resource fails.
- **Touch screens** (coarse pointer, or a window ≤ 760 px wide): a toolbar on the view picks what one finger does,
  with a tip line above it:
  - **✋ View** (the default): one finger orbits, two fingers pinch-zoom and pan, anywhere on the view, so nothing
    moves by accident.
  - **☝ Drag**: the mouse behaviour: drag a limb to swing it, a hand or foot to pull it.
  - **⟳ Rotate**: turns the selected joint (the whole body in "Move whole body" mode) wherever the finger is. A
    horizontal drag turns it about the screen's vertical axis, a vertical drag about the horizontal axis, and a
    two-finger twist about the viewing direction. Each gesture is one undo step.
  - **↶** undoes.
- **Rotate the selected joint** (panel, under the joint list; phone and desktop): buttons that turn the selected
  joint by a step of 2, 5 or 15°. **Twist** turns it about its own bone (toward the next joint), so a forearm
  twist leaves the wrist where it is. **Turn** ← → and **tilt** ↑ ↓ turn it about the screen's vertical and
  horizontal axes. Holding a button keeps turning (after 0.4 s, every 70 ms). One press, held or not, is one undo
  step. The box is dimmed until a joint is selected; pressing a button without a selection says how to select.
  A tap selects the part under the finger in every tool. A **joint** list in the panel picks any joint by name
  (fingers included; the desktop has it too). The rotation rings are bigger on touch screens.
- **Body:** the skinned SMPL-X mesh (§6), neutral, female or male. Shape is set with "size", "weight" and 8 more
  sliders (the 10 shape coefficients); joints and bind matrices follow the shape, and the body is put back on
  the floor after each change. The person's right side is warm-coloured, the left side cool (editor only).
- **Posing:** hovering a part names it.
  - Dragging an arm or leg part swings it around its joint.
  - Dragging a hand, a finger or a foot pulls it with two-bone IK: the elbow or knee bends in its current plane.
  - Clicking a part opens rotation rings on its joint: hips turn the whole body, back/chest bend the upper
    body, collarbones shrug, a finger segment bends that joint.
  - Also: move the whole body, reset a joint or the pose (A-pose), copy a side to the other (mirrored), undo.
- **Hands:** presets (open, relaxed, fist, point, grip, pinch, thumbs up) and per-finger curl plus spread
  sliders, for one hand or both. Curl axes are computed from the rest-pose finger geometry; the thumb curls
  toward the middle finger.
- **Camera:** perspective with a focal length of 24–135 mm (35 mm-equivalent, long side; changing it moves the
  camera so the subject keeps its size), camera height, roll, front/left/back/right/¾/top views,
  "Frame the body", and an orthographic option. The canvas has the output's aspect ratio; the view is the shot.
- **Export** (all from the exact posed mesh, at the output size):

  | Output                                                                                                                                                                            | How                                                                                                                                                                                                                                                                                                               |
  | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | `pose`: OpenPose/DWPose-format JSON (18 body points, 21 per hand, 68 face, 6 feet)                                                                                                | Joints and surface vertices projected through the camera. Neck = shoulder midpoint; hips shifted 5 cm up and 4.5 cm out in the pelvis frame (COCO hips sit higher and wider than SMPL-X hip joints; calibrated against DWPose)                                                                                    |
  | Confidences and `visibility` (face, each hand: visible / partial / hidden, visible fraction, box)                                                                                 | Rays from the camera against the posed mesh. Nose/eyes/ears and face points that are hidden get confidence 0 (no face from behind); a hidden hand is dropped; points behind another body part are dropped; points outside the frame get 0                                                                         |
  | Shaded render (grey background), depth (near = white, range fitted to the body), normals (view space, RGB = x right / y up / z toward camera, background 128,128,255), silhouette | Offscreen WebGL renders with the same camera                                                                                                                                                                                                                                                                      |
  | `scene` JSON                                                                                                                                                                      | Gender, model hash, betas, translation, every joint's quaternion, SMPL-X axis-angle parameters (`global_orient`, `body_pose`, jaw, eyes, hands with `flat_hand_mean`), hand slider state, camera (type, focal, position, orientation, roll, K, view matrix). Reopening it reproduces the keypoints within 0.02 px |

  Exporting takes about 0.5 s (mostly the ray casts). The skeleton image itself is drawn by `/pose/render`
  from the JSON, the same renderer used for DWPose output.

### 8.5′ Playground (`vf/playground.py`, `playground.js`; owner request 2026-12-03)
A separate panel (top bar: **Playground**) for free generation outside the request pipeline; nothing is reviewed.
- Model (Turbo / base / FLUX.2, §3.8), any prompt, and up to 8 input images, each a **reference** (image 1, image 2…)
  or the one **pose skeleton** (Qwen: ControlNet; FLUX.2: the pose LoRA, which needs a reference too: the skeleton is
  image 1, the first reference image 2). Size presets, custom W×H, or "match the skeleton, else image 1" (~1 MP);
  1–4 images per run (seeds seed, seed+1, …; random when empty); steps (model default when empty).
- Runs are saved on vf-ws under `~/Desktop/vision_factory/playground/<run id>/`: `run.json` (model, prompt,
  settings, inputs with roles, outputs with seed / model / GPU seconds, status, error), `in_<n>.<ext>`, `out_<n>.png`.
  `VF_PLAYGROUND` moves it (tests). The folder is not part of the deploys or of the workspace.
- History of runs, newest first: tap a result for full size; **Use these settings** refills the form (model, prompt,
  size, seed, inputs); **Use result as input** adds an output as a new input image, for iterating.
- API: `GET /api/playground`, `GET /api/playground/{id}`, `POST /api/playground` (multipart: model, prompt, size,
  width, height, seed, steps, count, roles JSON, images), files at `/pg/{id}/{file}` and `/pg-thumb/{id}/{file}`.

### 8.6 Agent (`vf/agent.py`)

Engines: `local` (Qwen3.5-9B via `/llm/chat`; replies must be one JSON object matching a pydantic
schema; one repair retry) and `rules` (deterministic fallback, used when the LLM fails or with
`VF_AGENT=rules`). Thinking mode is off (`VF_AGENT_THINKING=1` enables it; ~2 min per plan, no better
in tests).

---

## 9. Operations

| Task                            | Command                                                                                                               |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Connect                         | `ssh vf-ws` · second workstation: `ssh <user>@<vf-ws2-ip>` (WSL; §7.6)                                              |
| Service status / restart        | `ssh vf-ws 'systemctl --user status vf-api'` · `… restart vf-api`                                                     |
| Service log                     | `ssh vf-ws 'tail -f ~/Desktop/vision_factory_services/logs/api.log'`                                                  |
| Health                          | `.venv/bin/python -m vf health` or `curl http://<vf-ws-ip>:8000/health`                                           |
| Free GPU/RAM                    | `curl -X POST -H 'Content-Type: application/json' -d '{}' http://<vf-ws-ip>:8000/admin/unload`                    |
| Start at boot (optional)        | on the workstation: `sudo loginctl enable-linger $USER` (otherwise the service starts at login)                      |
| Re-download / add models        | edit and run `~/Desktop/vision_factory_services/download_models.sh` (resumable; use one `--include` flag per pattern) |
| Smoke tests (Mac)               | `python3 tools/smoke_generate.py` · `python3 tools/smoke_vram.py` (write to `workspace/_smoke`)                       |
| Review UI                       | http://<vf-ws-ip>:8765 · `ssh vf-ws 'systemctl --user status vf-web'` · log `~/Desktop/vision_factory/logs/web.log` |
| Deploy                          | on the Mac (the git repo): `tools/deploy_ws.sh` — rsyncs the console (vf/, docs, tools) and the GPU service (services/, common/, tools/, deploy/) to vf-ws, never workspace/, playground/ or models/; commits each copy there; restarts vf-web only if its Python changed AND no request is running; `--restart-gpu` also restarts vf-api when it is idle. Targets come from the git-ignored `.deploy.env` (`VF_DEPLOY_HOST`, `VF_CONSOLE_URL`, `VF_API_URL`) |
| Console start at boot           | on vf-ws, once: `sudo loginctl enable-linger $USER` (without it vf-web and vf-api only run while someone is logged in) |
| Test without touching real data | on vf-ws: `VF_WORKSPACE=/some/other/dir .venv/bin/python -m vf.web --host <vf-ws-ip> --port 8766`                |

**Safety rules learned in operation**

- Never pin more CPU RAM on the workstation: the text encoder already pins ~21.5 GB of 30 GB. Streaming the transformer from pinned RAM froze the machine once (hard reset). Run memory experiments under `tools/ram_watchdog.sh`.
- Run long jobs on the workstation with `nohup`; the Tailscale link has dropped for long periods before.

---

## 10. Performance reference

Measured on the RTX 5060 Ti 16 GB with Turbo unless noted.

| Operation                                       | Time                                | Peak VRAM |
| ----------------------------------------------- | ----------------------------------- | --------- |
| Text-to-image 1024²                             | ~15 s                               | 11.0 GB   |
| + 1 reference @768                              | ~16 s                               | 11.0 GB   |
| + 3 references @768                             | ~21 s                               | 13.4 GB   |
| 5 references @768 (`no_kv_cache`)               | ~58 s                               | 11.4 GB   |
| Generate with ControlNet, 1 reference           | 25–32 s                             | ~14.5 GB  |
| Generate with ControlNet, 2 references          | 30–41 s                             | ~14.4 GB  |
| + depth as a second control                     | +~10 s                              | ~14.7 GB  |
| Base model (40 steps) 1024²                     | ~61 s                               | 11.0 GB   |
| Refine (per face/hand region)                   | 17–20 s                             | —         |
| Refine visibility check (LLM load + model swap) | +20–30 s per refine                 | —         |
| Matte (BiRefNet 2048)                           | ~3 s                                | ~1 GB     |
| DWPose extraction                               | ~0.04 s (after warm-up)             | ~1 GB     |
| Plan (LLM, non-thinking)                        | 20–26 s                             | 10.7 GB   |
| Model swaps (LLM ⇄ image engine)                | 13–17 s each way                    | —         |
| First call after service start                  | +~40 s (text encoder + engine load) | —         |

Pose-match on edited poses (3 seeds): 0.98–0.99. Occasional misses (e.g. 0.87) are flagged by the
advisory score.

---

## 11. Design decisions and experiment record

### 11.1 Engine

SDXL + IP-Adapter/InstantID (original idea) was replaced by **Qwen-Image-2.1**, one model covering
generation, reference-based identity, local edits and RGBA. FP8 transformer, CPU-streamed text
encoder and 768 px VAE tiles (smaller tiles left seams) make it fit 16 GB.

### 11.2 Pose control — three approaches tested

| Approach                                                   | Identity                    | Fine pose (crossed arms) | Verdict  |
| ---------------------------------------------------------- | --------------------------- | ------------------------ | -------- |
| Skeleton as a 2nd reference image                          | kept                        | ✗ coarse only            | rejected |
| Pose photo as a 2nd reference                              | ✗ copies the photo's person | —                        | rejected |
| **ControlNet-Union + identity reference** (custom adapter) | kept                        | ✓                        | adopted  |

Edited (3D) poses: the old prompt's pose wording fought the skeleton (pose match 0.74), so it is
stripped and the strength raised to 1.4 (0.98+). Adding hand/face points made 1.0 sufficient too; 1.4 is
kept as margin.

### 11.3 Background removal

Native RGBA generation was visibly worse than normal generation. Generating normally and matting
with BiRefNet + foreground colour estimation gives clean hair edges and keeps the exact pixels.

### 11.4 Depth control from a 3D mannequin — did not help

Test: arm reaching toward the camera, 2 seeds.

| Depth setting                           | Effect                                           |
| --------------------------------------- | ------------------------------------------------ |
| sharp, 1.0                              | renders a wooden mannequin instead of the person |
| sharp, 1.0, first 25–40 % of steps only | still mannequin-like, broken anatomy             |
| sharp, 0.5                              | no benefit, sometimes damages clothing           |
| blurred, 0.35–0.6 / sharp 0.25          | clean, but no visible effect                     |

So depth is opt-in and sent in the harmless setting (blurred 24 px, 0.5). Possible future routes: a
realistic body mesh, depth estimated from a real pose photo, or the 40-step base model for depth jobs.

### 11.5 Local agent

A cloud LLM was dropped by owner decision (everything local). Qwen3.5-9B (vision-language,
Apache-2.0) was chosen over reusing the Qwen-Image text encoder, which is a fine-tune of unknown chat
quality. The rule-based fallback alone was inadequate: it can only append feedback (e.g. "make the
jacket green" left "red" in the prompt).

### 11.6 Memory incidents (all fixed)

- 15.0 GB budget had no margin → OOM at an estimated 14.98 GB → budget 14.5 GB.
- Leftover small models weren't in per-job estimates → exclusive big jobs.
- A strong reference in the ControlNet hooks kept an evicted transformer alive → weak reference.
- FP8 per-row quantization produced NaNs on a layer whose input rows can be all zero → that layer stays bf16.
- Pinned RAM wasn't returned after unload → host cache release.
- Pinning the transformer in RAM froze the workstation → removed; RAM floor + watchdog added.

### 11.7 Putting the character onto a 3D scene: four strategies compared (phase 4)
On 2026-11-30: 10 scenes × 2 characters, fixed seeds, Turbo at 896×1152.
- **Scenes:** wave plus hand on hip, arms crossed ¾, seated with hands on knees, kneeling side view, hands behind
  the head from a low camera, pointing close-up at 85 mm, back view looking over the shoulder, walking ¾, thinking,
  arms open from a high camera at 28 mm.
- **Characters:** a generated identity, and a man cropped from a generated street photo (standing in for an
  uploaded reference).
- **Measures:**
  - pose match (DWPose on the result vs. the exact skeleton) and hand error (point distance / hand size);
  - mannequin left over: the share of the body that still has the render's pixels;
  - inspection of every contact sheet by eye.

| Strategy | Pose match (mean) | Hand error (median) | Mannequin left in the image | What the images look like |
|---|---|---|---|---|
| A: skeleton only | 0.73 | 0.28 | 0/20 | Most natural, identity kept; hard poses often ignored (no hands behind head, no pointing, the man facing front in the back view) |
| **A+N: skeleton + normal map 0.4, first 50 %** | **0.79** | **0.17** | **0/20** | Like A, better pose; chosen as the default |
| B: edit the skin-coloured render (render = image 1) | 0.91 | 0.08 | 7/20 complete | Best pose when it works. Returns the mannequin unchanged in 7 of 20; once a bare torso; clothes sometimes skin-tight |
| B2: B on a grey render | 0.88 | 0.08 | 3/20 complete, more partial | Fewer complete failures, but grey arms, hands or feet often remain, and clothes often cling like a bodysuit |
| B3: identity = image 1, grey mannequin = image 2, "pose transfer" wording | 0.95* | 0.06* | 16/20 | Almost always returns the mannequin (*the score measures the mannequin) |
| C: image-to-image from the render, strength 0.875 | 0.78 | 0.21 | 0/20 | Ghosting and see-through artifacts. At 0.6–0.8 Turbo returns the mannequin, because its 8-step schedule starts at σ≈0.93 even after dropping steps |

- The pose score flatters B: DWPose reads a leftover mannequin as a perfect pose.
- The "B" strategy in the pipeline is B2.
- Edit-based strategies show what the 3D body could give, but Turbo doesn't repaint the mannequin reliably.
  The base model (40 steps) or a LoRA trained on render → photo pairs are the candidates for a later test.
- Results and contact sheets are in the session scratchpad (not kept in the repo).

### 11.8 Area edits: crop-and-edit vs. masked generation
On 2026-11-30, 8 edits with masks from DWPose keypoints, each run with both methods. Pixels outside the mask were
unchanged in every result.

| Edit | Crop and edit | Masked generation |
|---|---|---|
| raincoat → bright red | ✓ clean | ✓ |
| brown shoes → black boots | ✗ black shoes, not boots | ✓ real boots |
| add glasses | ✓ | ✓ |
| blonde bob | ✓ | ✓ |
| fix a hand | hardly changed | hardly changed |
| add a red tie | ✓ more natural | ✓ |
| add a wristwatch | ✓ | ✗ watch floating on the sleeve |
| smile | ✓ | ✓ |

- The default is crop-and-edit: it blends small changes and additions better and runs a little faster (about 45–60 s
  per edit including model swaps). Masked generation is the "regenerate from scratch" option for shape changes.
- Two first-version problems fixed during the test:
  - A whole-crop colour match turned a red coat orange with a green fringe, because the model also recoloured
    the sleeves outside the mask. Fix: an offset from unchanged ring pixels only.
  - Masked generation ignored "make the raincoat red" (an instruction). It needs a description ("a bright red raincoat").

### 11.9 Turnaround views: three methods compared
On 2026-12-01, 4 identities (red hoodie with arms crossed, white tee, curly red hair with hands behind the head, navy
suit), 4 views each, fixed seeds:

| Method | Result |
|---|---|
| A. Edit the identity image ("the same person … seen from behind"), no skeleton | Drifts: the hoodie became a yellow coat in the back and right views |
| B. Identity as reference + a standing skeleton per view | Consistent outfit and person in all views. Both profiles faced image-right |
| C. One 4-panel turnaround sheet (1536×1024, skeleton sheet) | Consistent, but each view is only 384 px wide; the reference had to drop to 576 px (VRAM); both profiles faced right |

- Wording the direction ("faces the left edge of the image, the left arm nearest to the camera") gave the same image
  pixel for pixel: the profile direction comes from the model's bias, not from the prompt or the skeleton's nose.
- Chosen: **B + mirror trick for the left view** (§3.2). On the same 4 identities: 16 of 16 views correct, every
  profile facing the right way at the first try (the DWPose check agreed every time), the outfit, hair and
  shoes the same in all four views, and arms crossed / hands behind the head turned into a relaxed standing pose.
  About 40–50 s per view.

### 11.10 Other image models for hard poses (2026-12-02)
The owner reported that generation often misses the pose. In the logs, 88 of 266 generate attempts scored below 0.7,
concentrated in a few 3D-scene requests retried many times: three-quarter back views from a low camera (0.07–0.25,
29 attempts on one request) and a high-angle mid-air pose (~0.6, 23 attempts).

Test: 7 hard poses (the owner's 3 failing skeletons, used as stick figures only, plus 4 hard scenes from §11.7) ×
the 2 test characters of §11.7 × 2 seeds. Pipeline-style prompts with the cleaned pose text (§3.4).

| Model | Mean pose score | Time per image | Notes |
|---|---|---|---|
| Qwen-Image-2.1-Turbo + ControlNet (current) | 0.56 | ~45–60 s per call | Pose visibly right on the crawl and back-view cases |
| Qwen-Image-2.1 base, 40 steps | no better (0.13 / 0.30 on the two cases run) | ~3.5 min | Stopped after 2 cases |
| FLUX.2 klein 9B (4 steps) + RefControl pose LoRA | 0.54 | 17–22 s + ~35 s load per batch | Slightly better from a high camera (0.91 vs 0.86); worse on the mid-air pose (stood the person upright); 12.6 GB peak |

Findings:
- **No model is clearly better on pose.** FLUX.2 is faster, and its identity and image quality are good. It stays
  installed (`POST /flux2/batch`, `services/stages/flux2.py`); the owner can pick it for any generation (§3.8).
  - Weights: `black-forest-labs/FLUX.2-klein-9B` (FLUX Non-Commercial License) and the RefControl pose LoRA
    (Apache-2.0).
  - Loading: the text encoder (Qwen3-8B FP8) and the transformer (FP8, LoRA merged in bf16 on the CPU, quantized
    block by block) never share the GPU. Free RAM never went below 11 GB.
- **The old pose text did real damage.** With the pre-fix "A nude mannequin is…" wording, Turbo drew a bald mannequin
  head or a bare mannequin body (8 of 8 images on those poses). Fixed in §3.4.
- **The pose score misleads on extreme camera angles.** It scales both skeletons by torso length. In the owner's
  low-camera scene the projected torso is 101 px, so the target's legs are 4.4 torso lengths long (about 1.4 in a
  normal photo). Images with the right pose (back turned, hands on hips) scored 0.07–0.19, and the mannequins drawn
  by the old wording scored higher than correct images. The many retries on those requests were partly chasing a
  score that couldn't rise. No model reproduces such strong foreshortening: all of them draw normal proportions.
- FLUX.2 klein **base** 9B (50 steps, recommended for the LoRA) is behind a separate Hugging Face gate and was not
  tested. FLUX.3 klein (5.6B) was not tested: its README mentions no pose control.

---

## 12. Known limitations and roadmap

**Limitations**

- Only Turbo is used; a final high-quality pass with the 40-step base model is not wired into the pipeline.
- Advisory checks lack face similarity (needs an ArcFace-type model) and a VLM critique.
- 2D-skeleton editor (`pose3d.js`): fingers and facial expressions can't be posed; no learned 3D lifting from photos. The 3D scene editor (§8.5) poses fingers but not yet facial expressions. Only elbows, knees and the jaw have joint limits (operations), and the body has no collision: hands placed with `reach` can sink slightly into the body.
- The scene step needs an open review page to render (§3.3′); the CLI can't run it.
- Depth control doesn't improve results (§11.4).
- LLM speed ~5–14 tokens/s: the `causal_conv1d` fast kernel is missing; installing it via the `kernels` package (prebuilt binaries) awaits the owner's approval.
- The workstation API has no authentication beyond the private Tailscale network.
- The Mac project is not under git.

**In progress: the 3D-scene pipeline.** This is an alternative pose source. You pose a realistic SMPL-X
body (fingers included) by text and by hand, choose a camera, and the image model paints the character onto
that shot, conditioned on exact maps from the render: skeleton, depth, normals and mask.

- Phase 0 is done: the body assets are built and served (§6, §7.2), and the browser loads them with GLTFLoader.
- Phase 1 is done: the editor (§8.5). Gate: DWPose run on the editor's shaded render must match the exported
  skeleton (pose similarity ≥ 0.95, the advisory metric of §4). Results on 2026-11-30, eight scenes:

  | Scene                                   | Pose similarity | Hand error (left / right) |
  | --------------------------------------- | --------------- | ------------------------- |
  | A-pose, front, 50 mm                    | 0.989           | 0.050 / 0.057             |
  | walking, ¾ view                         | 0.975           | 0.036 / 0.063             |
  | arms raised, open hands                 | 0.984           | 0.057 / 0.050             |
  | arms reaching forward, fists, side view | 0.954           | 0.160 / 0.140             |
  | crouching, ¾ view, 35 mm                | 0.977           | 0.142 / hidden            |
  | back view                               | 0.986           | 0.138 / 0.129             |
  | pointing, low camera, 24 mm             | 0.948           | 0.096 / 0.066             |
  | body turned, head turned back, 85 mm    | 0.979           | 0.062 / 0.102             |
  | hand dragged up in the UI (IK), front   | 0.99            | 0.058 / 0.048             |

  Hand error is the mean point distance divided by the hand's size. Before the hip correction the A-pose
  scored 0.889. The 24 mm low-angle scene misses by 0.002, with 14–18 px knee differences on a small figure.
  DWPose reads open hands well (≈0.05) and fists or hands seen from behind poorly (≈0.14). In those cases
  the exported hand is the exact one, and the error is DWPose's.

- Phase 2 is done: the scene step (§3.3′). Gate: one request end to end through scene → generate with
  strategy A. On 2026-11-30, "waving with her right hand, left hand on her hip" (test workspace):
  - The first operation set raised both arms with the forearms pointing at the camera. The render check
    flagged it ("the left hand is not placed on the hip"). That led to the direction-based `arm` / `leg`
    operations: wave, hands on hips, arms crossed, sitting and kneeling then rendered correctly.
  - Placing a hand on the body needs a target, not a direction: a direction-based "hand on hip" put the
    hand 10 cm inside the waist (the visibility rays reported it hidden). `reach` fixed it.
  - With `reach`, a fresh attempt from the plan got the pose right first time and the check said it matched.
  - Generate (strategy A, skeleton at 1.0): the character waves with the right hand and has the left hand on
    the hip; pose match 0.85 (ankles least matching, under a long coat).
  - Edit in 3D with the editor's text box ("turn her head to look at her raised hand, ¾ view") saved a new
    attempt that kept the history of text changes.
- Text-to-pose stays on the LLM operations, revisited on 2026-12-01: the correction loop and the pose recipes took the
  15-pose test from 7 to 14 correct by eye (§3.3′), without a new model.
- Phase 3 (a dedicated text-to-pose model) was skipped on 2026-11-30. HY-Motion 1.0 needs 24–26 GB of VRAM, ships
  pickled weights, and its licence excludes the EU, UK and South Korea. PoseScript is old (Python 3.7), needs SMPL-H
  and GloVe, and is likely weaker than the LLM operations.
- Phase 4 is done: §11.7. The default is A+N. B ("closer to the 3D body") stays available, with a leftover warning.
- Phase 5 is done: refine uses the scene's visibility (§3.5). Matte compares the cutout with the scene's body
  silhouette: the overlap is shown, and below 50% it warns about a missing limb or leftover background, when the
  image followed the scene. The 3D-scene plan is complete.

**Roadmap candidates**
Final-quality pass with the base model · face-similarity and VLM-critique advisories · realistic body
mesh or photo-based depth · whole-limb IK and finger posing in the 3D editor · alternative engine
(FLUX.3-image-klein, access already granted) · LoRA training from accepted images for stronger
character consistency.

---

## Appendix — Environment

|          | Workstation                                                                                                                                                 | Mac                                              |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| Host     | `vf-ws` (Tailscale `<vf-ws-ip>`). Second: `vf-ws2` (Windows + WSL2, Tailscale `<vf-ws2-ip>`)                        | MacBook (Apple silicon)                           |
| OS       | Ubuntu 24.04.4                                                                                                                                              | macOS                                            |
| Hardware | Ryzen 5 7500F, 30 GB RAM, RTX 5060 Ti 16 GB (Blackwell, sm_120), driver 580.173 (CUDA 13.0). vf-ws2: 16 cores, 31 GB (WSL gets 29), RTX 5060 Ti 16 GB, Windows driver 610.88 | —                                                |
| Python   | 3.12 `.venv`: torch 2.14.1+cu130, diffusers (git main, `QwenImage21Pipeline`), transformers 5.24, torchao 0.18, onnxruntime-gpu 1.32, fla 0.6, kornia, timm | 3.14 `.venv`: fastapi, uvicorn, pydantic, pillow |
| Services | `vf-api.service` (systemd user unit) on :8000; `vf-web.service` (review console + workspace) on <vf-ws-ip>:8765 since 2026-12-02                      | edits + `tools/deploy_ws.sh`; browser only        |
