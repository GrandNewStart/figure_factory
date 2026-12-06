# 3. The pipeline

Every request has one category and runs one reviewed step (an identity request also reviews three views). A
reviewer accepts, adjusts (feedback in plain words), redoes, edits an area or undoes each attempt.

Every LLM call returns JSON checked against a schema: one retry on invalid JSON, then a rule-based fallback (logged).

## 3.0 Input (`Orchestrator.create_request` / `begin`)

- **Create:** checks the inputs and records them as log 1 (`0001_input.json`).
- **Begin:** records what the step works on as **source logs** (accepted by the system, `derivation: "source"`), then
  runs the step. A step finds its sources the same way it finds an accepted earlier step.

| Category | Steps                                                 | Source logs                                                                      |
| -------- | ----------------------------------------------------- | -------------------------------------------------------------------------------- |
| identity | `identity` → `view_left` → `view_back` → `view_right` | none (the step reads the prompt and uploads from log 1)                          |
| pose     | `scene`                                               | `plan` (`pose_description` = the prompt)                                         |
| generate | `generate`                                            | `plan` (§3.3.1), `identity` (a saved identity), `scene` or `pose` (a saved pose) |
| refine   | `refine`                                              | `generate` (the input image), and `identity` if the image records one            |
| matte    | `matte`                                               | `generate` (the input image)                                                     |

- Accepting the last step completes the request (`final.png`) and saves the result to the library.
- A source that fails (e.g. the LLM is unreachable) shows as a failed attempt; Redo runs it again.

## 3.1 Identity

The identity step makes one front image of the character. Its prompt is a JSON **character sheet**.

**Character sheet** (`agent.build_character`):

- The step keeps `character_history`: the first request, then every adjust, oldest first. The LLM rebuilds the sheet on every attempt of the whole history; a later entry overrides an earlier one, so no contradiction is left (e.g. "photorealistic" followed by "make it anime" becomes only anime).
- Required keys:
  - `style`
  - `sex`
  - `age`
  - `ethnicity`
  - `features`
  - `outfit`
- The LLM may add more keys (`hair`, `accessories`, …). Nothing about pose, background or framing; code adds those keys.
- Every build also returns a `title`, used as the saved identity's label. The LLM keeps the previous title while it
  still fits and rewrites it when an adjust changes what it names (a young girl adjusted into a middle-aged man gets a
  new title).
- The review console shows the sheet as a table, with the history under it.

**Two modes:**

| Mode      | When                 | First attempt                                                                                                                                                                              | Adjust                                                                                                       |
| --------- | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| generated | no upload            | Build the sheet from the request, then text-to-image with the sheet                                                                                                                        | Rebuild the sheet with the feedback added; same seed unless the feedback asks for another                    |
| reference | an image is uploaded | Crop the person (DWPose + BiRefNet); if the request text differs from the upload, the LLM writes an image edit for the differences; build the sheet; generate the **standard front image** | Appearance feedback becomes an image edit of the current image, and the sheet is rebuilt; crop words re-crop |

- **Reference mode details:**
  - Crop words: `left`, `right`, `center`, `largest` choose the person; `face only`, `whole image`, `figure` choose
    the crop. A crop change starts again from the upload and reapplies every edit so far.
  - Edits stack across attempts (`edits` in the log) and keep the face, body and pose.
  - The **standard front image** is the character standing upright, front view, plain background, generated with the
    edited crop as reference (same method as the views below). "keep the photo as is" uses the crop directly.
  - The sheet uses the image only for what the history doesn't mention (face, skin; clothes if never named), so
    requested clothes win over the upload's.
- A saved identity used in a generate request is copied from the library and isn't adjusted there.

**Turnaround views** (`view_left`, `view_back`, `view_right`, each reviewed after the one before):

- One generation per view: the identity image as reference, a standing skeleton seen from that side, and a prompt
  with the character's description and style.
- The style comes from the identity image itself (`agent.image_style`), not from the sheet, so the views match what
  the front actually shows.
- **Left profile: a detour through a mirror image.**
  - _Problem:_ Qwen-Image draws side views facing image-right whatever it is told. In the 2026-12-01 test (§11.9)
    both profiles of all 4 characters faced right; even wording the direction in detail gave the same image pixel for
    pixel, and flipping the skeleton didn't help. A right-facing profile shows the person's **right** side, so the
    right view comes out correct, but a left view can't be generated directly.
  - _Detour:_ flip the front identity image horizontally, generate a **right** profile of that flipped person (same
    skeleton and prompt as the right view), and flip the result back. The flipped person's right side is the real
    person's left side, so the result faces image-left and shows the left side.
  - _Why not just flip the right view:_ that would show the right side again, with every asymmetric detail (a
    parting, a scar, a bag on one shoulder, text on clothing) on the wrong side. Through the detour each detail goes
    through two flips and ends on its real side, and text reads correctly.
  - _Result:_ 16 of 16 views correct in the test, every profile facing the right way at the first try.
  - _Check:_ DWPose reads which way each profile faces (nose vs ears, toes vs heels). A profile facing the wrong way is
    generated again with another seed, up to 2 times; if it still faces wrong, the card shows a warning.
  - _Limits:_ the two profiles are separate generations, so details the front image can't show (the side of the hair,
    the back of a jacket) are guessed and may differ between them. The prompt text is not flipped
    (pending issue 2 in `pending_issues.md`).
- Adjust revises that view's description and style (`agent.revise_view`); it doesn't change the character.
- Accepting the right view saves the identity: front, three views and a sheet of all four (`identity_<prompt>.zip`
  to download).

## 3.2 Pose

A pose request makes a posed 3D body (SMPL-X) and its skeleton, which the generate step uses as the pose control. What
the step starts from depends on what the request gives:

| Request gives           | Mode         | What happens                                                                                   |
| ----------------------- | ------------ | ---------------------------------------------------------------------------------------------- |
| a prompt                | `text`       | The LLM writes pose operations for the neutral body; the scene is rendered and checked (below) |
| a saved pose + a prompt | `asset_edit` | The LLM writes operations on top of the saved pose (it sees its render); rendered and checked  |
| a saved pose            | `asset`      | The saved pose is rendered again as it is; no LLM, no check                                    |
| nothing                 | `manual`     | The neutral body is rendered, to pose by hand with **Edit in 3D**; no LLM, no check            |

In every case the result is reviewed the same way: Adjust (text → operations), Edit in 3D (by hand) or Accept.

- **Pose operations:** the LLM never moves the body itself. It replies with a JSON list of operations in words (left
  and right are the person's own sides), and the 3D editor turns them into joint rotations:

  | Operation        | Example                                                       | Effect                                                 |
  | ---------------- | ------------------------------------------------------------- | ------------------------------------------------------ |
  | `arm` / `leg`    | `{"op":"arm","side":"right","upper":"out","forearm":"up"}`    | Point the limb segments in words, relative to the body |
  | `reach`          | `{"op":"reach","side":"both","target":"hip"}`                 | Put a palm on a body point (hip, chin, knee, …)        |
  | `hand`           | `{"op":"hand","side":"left","preset":"fist"}`                 | Hand presets, or per-finger curl and spread            |
  | `rotate` / `set` | `{"op":"rotate","joint":"head","motion":"turn","degrees":30}` | Turn a joint, relative or from neutral                 |
  | `camera`         | `{"op":"camera","view":"3/4","frame":"upper","focal_mm":85}`  | View, orbit, tilt, focal length, framing               |
  | `reset`          | `{"op":"reset"}`                                              | Back to neutral                                        |

  The LLM's instructions include tested recipes for hard poses (kneeling, sitting cross-legged, lying, running, …).

- **Render:** the open review page renders the scene in the browser and sends it back (`ff/scene_jobs.py`). With no
  page open for 90 s the attempt fails; Redo with the page open.
- **Check:** the vision LLM compares the render with the request; if it differs, the LLM adds fixes and the scene is
  rendered again, up to 2 times. The verdict is advisory.
- **Outputs:** the render with its skeleton, the exact skeleton (`control`), depth and normal maps, a body mask, and
  the scene JSON with per-part visibility.
- **Adjust:** the feedback becomes operations on top of the current scene (only the change, e.g. "raise the left arm
  higher" is one `rotate`), then render and check as above.
- **Edit in 3D** opens the editor to pose the body by hand; saving makes a new attempt, without the LLM.

## 3.3 Generate

- **Inputs:** the identity image(s) as references, the pose skeleton as ControlNet control, and a text prompt
  (§3.3.1).
- **Pose and view in words:** a skeleton alone often gave a standing figure or the wrong facing, so the step adds one
  phrase describing the pose (the vision LLM reads the scene render or the skeleton, cleaned of words like
  "mannequin") and the view (front, side, from behind, …) computed from the scene camera or the skeleton.
- **3D scenes** use one of three strategies (Adjust switches them by these words):
  - **AN** (default): skeleton plus the scene's normal map at 0.4 for the first half of the steps.
  - **A**: skeleton only ("more freedom"); also used for back views.
  - **B**: edits a grey render of the scene into the character ("closer to the 3D body").
- **Framing** follows the scene camera (full body, waist up, head and shoulders).
- **Control strength:** 1.0, or 1.4 for hand-edited 2D poses. An optional depth map can be a second control.
- **Advisory:** DWPose on the result vs. the target gives a pose-match score (0–1).
- **Adjust:** the LLM revises the prompt; "different / another / new seed" changes the seed.
- **VRAM:** if the GPU service refuses a job (HTTP 413), the step retries once at a smaller reference size.

### 3.3.1 The prompt (`agent.generation_plan`)

Written once, when the generate request begins, and recorded as its `plan` source log. The LLM gets the saved
identity's image and description and the user's text (setting, style; may be empty), and returns `title`, `style` and
`generation_prompt`. The prompt describes "the person in the reference image", the style and the setting (default:
plain light-grey studio), and never the pose: the skeleton sets it, and pose words that disagree with it spoil the
image.

## 3.4 Refine

- Fixes faces and hands: each region found by DWPose is cropped, upscaled, redrawn by Qwen-Image (the identity is a
  second reference for faces), colour-matched and pasted back.
- Only visible parts are refined: a part needs keypoint confidence ≥ 0.5, then the vision LLM confirms it is visible
  (a hidden hand would otherwise be painted in). For 3D scenes the scene's visibility answers this without the LLM.
- Skipped parts are listed on the card. If nothing is visible the image passes through unchanged.
- Adjust words: `face` or `hands` (only those), `skip`, `new seed`, `anyway` (no visibility check).

## 3.5 Matte

- Cuts the figure out: BiRefNet at 2048 px (~3 s), keeping the original pixels.
- Adjust "use qwen re-render" uses Qwen-Image's native RGBA instead (re-draws the subject, slower).
- Accepting completes the request (`final.png`).

## 3.6 Area edits (identity and generate)

"Edit an area" opens the area editor: paint a region and say what it should become. Only that region changes.

- The result is a new attempt of the same step (`derivation: inpaint`), with the mask and a before/after slider.
  Edits stack.
- **Default:** Qwen-Image edits a crop around the mask, and it is pasted back with a soft edge and colour-matched.
- **"Regenerate the area from scratch":** masked generation through the ControlNet, better for shape changes.
- An area-edited identity, once accepted, is saved as a new identity.

## 3.7 Image model choice

| Model   | What it is                                      | Notes                                                   |
| ------- | ----------------------------------------------- | ------------------------------------------------------- |
| `turbo` | Qwen-Image-2.1 Turbo, 8 steps (default)         | Supports everything                                     |
| `base`  | Qwen-Image-2.1, 40 steps                        | About 4× slower                                         |
| `flux2` | FLUX.2 klein 9B, 4 steps (experimental, §11.10) | No RGBA, no image-to-image, no masked area regeneration |

- Chosen per request ("Image model"), and per attempt on each generating step's card ("Run on this model" re-runs it
  with the same inputs and seed). Later Adjust / Redo keep that model.
- Switching between FLUX.2 and Qwen-Image costs about 1–1.5 minutes the first time (they can't both stay loaded).
