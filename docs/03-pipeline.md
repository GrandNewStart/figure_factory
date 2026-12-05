# 3. The pipeline

## 3.0 Category requests (`Orchestrator.create_category` / `begin`)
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

## 3.0′ The older multi-step pipeline (hidden, kept for the archive)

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

## 3.1 Plan

- Uploaded identity images (and a reused identity) are shown to the LLM, which describes the character from them. The user's text wins where it conflicts.
- The identity mode is set from facts (uploads → reference, reuse → reuse, else generated), not chosen by the LLM.
- **Adjust:** the LLM rewrites every affected field so the feedback is fully applied (e.g. a colour change leaves no trace of the old colour).
- Output: JSON validated against a schema. On invalid JSON there is one repair retry, then a rule-based fallback (logged).

## 3.2 Identity

| Mode         | Input                  | Process                                                                                                                                                                                                                   | Adjust                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ------------ | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A. generated | the JSON character sheet (below) | `/generate` with the sheet as the prompt, plus fixed shot (neutral standing, front view) and background keys | the LLM rebuilds the sheet from the whole history with the feedback appended, and rewrites the generation prompt to match it, so a character change reaches step 4 (carried in the log as `generation_prompt`) |
| B. reference | uploaded image(s)      | **First attempt:** the LLM compares the upload with the plan's character description and writes an edit for every visible difference (outfit, hair, …), applied to the figure crop, so this step already shows the requested character. Then `/identity/analyze`: DWPose finds people → chooses one (largest / left / right / center) → face crop from face keypoints + figure cutout (BiRefNet) on light grey; warns about several people, small face, low resolution | **Crop keywords** (`left`, `right`, `center`, `largest`, `face only`, `original`, `figure`) re-crop the upload. **Appearance feedback** ("red leather jacket, short blonde hair") is turned by the LLM into an edit instruction; Qwen-Image edits the current identity image, the face crop is re-derived from the edited figure, and the same change goes into the generation prompt. Edits stack across attempts (listed in the log as `edits`); a crop change starts again from the upload and applies all of them again |
| C. saved     | a saved identity (§5.4) | Copied from `identities/`; no generation (older requests: `reuse` links another request's identity)                                                                                                                       | not adjustable; "Use a saved identity" swaps in another one                                                                                                                                                                                                                                                                                                                                                                                                                                                  |

Generation receives the identity images as **references** (Qwen-Image-2.1 keeps identity from
reference images; no identity adapters are used).

**What the identity step shows is what generate uses.** In reference mode the generation prompt changes only together
with an edit of the image (or a crop change). Before 2026-11-30 the LLM could put a requested change into the prompt
alone, for example "apply the descriptions of the prompt". The identity then looked unchanged, and the change first
appeared in the generated image. Since then, the first attempt applies the requested character, and the LLM gets the
character description for every adjust. That first-attempt edit is applied again after a crop change.

**Character sheet: the identity image's prompt is JSON (since 2026-12-05).** Adjusting a prompt step by step left
contradictions behind (seen: "Convert the style to anime" became "A photorealistic portrait … Style: anime.", and the
image stayed a photo). Now each identity attempt keeps `character_history`: the request, the accepted plan
(description and style) and every identity adjust, oldest first. The local LLM (`agent.build_character`) rebuilds one
`character_sheet` from the **whole** history on the first attempt and on every adjust; a later entry overrides an
earlier one wherever they conflict, and no overridden value may remain. It also gets the previous sheet, to keep its
wording stable for what the newest entry doesn't change.

- Required keys: `style`, `sex`, `age`, `ethnicity`, `features`, `outfit`. The LLM adds any other key the character
  needs (e.g. `hair`, `accessories`, `expression`). Values are strings; nothing about pose, background or framing.
- Generated mode: the identity prompt is the sheet as JSON plus fixed `shot` and `background` keys set by code.
- Reference mode: the sheet is built with the image as it looks now, which only fills what the history never
  mentions (face, skin; hair or clothes if the history says nothing about them). Without that rule spelled out the
  LLM described the upload's clothes and dropped a requested raincoat. The sheet is
  rebuilt on the first attempt and whenever an adjust edits the image or changes the crop (a new person starts without
  the old sheet or image). The standard front image's prompt is the sheet as JSON with `subject` ("the person in the
  reference image"), `view`, `pose`, `framing` and `background` keys. Appearance edits stay image-edit instructions.
- Turnaround views and the generate step keep prose prompts. `character` = `{description, style}` is derived from the
  sheet (`steps.sheet_character`) for the consumers that take prose: refine's style, a saved identity's description and
  the views' fallback (`steps.character(ctx)`). View feedback stays view-only and doesn't enter the history.
- Older logs without a history get one rebuilt: request, plan, and the earlier attempt's prompt (or its image edits).
- The console shows the sheet as a table on the identity card, with the history collapsed under it.
- A/B on Qwen-Image-2.1 Turbo (2026-12-05, same seed, prose vs JSON prompt, a photo, an anime and a mixed case): the
  JSON was followed as well as the prose (style, every garment and colour) and no JSON text was drawn into the image.

**Views follow the image, not its prompt.** A prompt can ask for one style and the image show another (seen: "A
photorealistic portrait … Style: anime." drew a photo, while the stored style said anime, so the left view came out
anime). The turnaround views therefore take their style from the identity image itself (`agent.image_style`, one
short local-LLM call per identity, reused by the other views), falling back to `character.style`. Adjusting a view
revises its description **and** style (`agent.revise_view`); before, the feedback was only appended to the
description, and the fixed style at the end of the prompt won. An identity adjust also resolves a prompt that already
contradicts itself, in favour of the later, reviewer-added wording.

**Standard front image from a reference (since 2026-12-02).** An upload is not used as it is: after the crop and
the first-attempt edit, the step generates the character's **standard front image** with that crop as the reference,
by the same method as the turnaround views (`turnaround.generate_views(…, views=["front"])`: standing front skeleton
via the ControlNet, "standing still and upright, arms relaxed at the sides, … front view, full body, plain light-grey
studio background", the character description and style as adjusted, see above). The front becomes the identity (`identity_ref`, crop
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

## 3.3 Pose

- **Sources:** the user's pose photo (`--pose-ref` / "Pose photo" in the UI) → DWPose; or a generic grey-clothed figure generated from the plan's pose description → DWPose.
- **Skeleton:** OpenPose-18 body + 2×21 hand + 68 face + 6 foot points, stored as normalised JSON plus a rendered control image.
- **Adjust:** the LLM revises the pose-source prompt and keeps the seed. Photo-sourced poses are not adjustable by text.
- **3D edit:** "Edit in 3D" opens the 3D pose editor (§8.4). Saving creates a new pose attempt (`derivation: edit`, `mode: edited`).

## 3.3′ Scene (3D-scene requests)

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

- **Rendering:** the review page renders the scene (§8.5) through `ff/scene_jobs.py`. The step queues a render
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

## 3.4 Generate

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
    - `_clean_pose_text` (`ff/steps.py`): mannequin / figure / body becomes "the person"; nude, bare, bald and similar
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

## 3.5 Refine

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

## 3.6 Matte

- **Default:** BiRefNet_HR-matting at 2048 + blur-fusion foreground colour estimation (no hair halo, exact original pixels, ~3 s); alpha values ≤ 8 are cleared.
- **Alternative:** "use qwen re-render" on adjust → Qwen-Image-2.1 native RGBA extraction (re-renders the subject, ~20–60 s).
- Accepting this step completes the request: the cutout is copied to `final.png`.


## 3.7 Area edits (inpainting): identity and generate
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

### Turnaround views (front, left, back, right)
Identity requests make the views as separate reviewed steps, one at a time (§3.0); the identity image is the front.
In the older pipeline, every identity attempt also shows the character **standing still from four sides**
(`ff/turnaround.py`, added 2026-12-01). They are artifacts with role `identity_view` and `view` (`front` / `left` / `back` / `right`); they are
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
  description. `IDENTITY_VIEWS = False` in `ff/config.py` turns them off.
- Comparison of methods: §11.9.

## 3.8 Image model choice (every generation)
Owner requests 2026-12-02 (Generate) and 2026-12-03 (every step and sub-step).

| Model | What it is | Notes |
|---|---|---|
| `turbo` | Qwen-Image-2.1 Turbo, 8 steps (default) | Everything, including RGBA and masked area regeneration |
| `base` | Qwen-Image-2.1, 40 steps | About 4× slower |
| `flux2` | FLUX.2 klein 9B, 4 steps (experimental, §11.10) | Text-to-image and reference edits; with a skeleton the RefControl pose LoRA is switched on ("apply pose from image 1 with reference from image 2"). ff-ws only |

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
