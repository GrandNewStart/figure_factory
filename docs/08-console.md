# 8. Console application (runs on vf-ws)

## 8.1 Layout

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

## 8.2 Review UI — `vf-web` service on vf-ws → http://<vf-ws-ip>:8765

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

## 8.3 CLI — on vf-ws: `ssh vf-ws 'cd ~/Desktop/vision_factory && .venv/bin/python -m vf …'`

`new "PROMPT" [--ref IMG …] [--pose-ref IMG] [--reuse REQ[:UUID]]` · `session …` (interactive) ·
`session --resume [REQ]` · `accept` · `reject` · `adjust "FEEDBACK"` · `redo` · `undo --to SEQ` · `revisit SEQ` (go back to an earlier attempt) ·
`status [REQ]` · `show [REQ] [SEQ]` · `list` · `health`. `--no-open` disables opening images in Preview.

## 8.4 3D pose editor (`pose3d.js`, three.js 0.187 vendored, MIT)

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

## 8.5 3D scene editor (`body3d.js`; preview page `/scene.html`)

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

## 8.5′ Playground (`vf/playground.py`, `playground.js`; owner request 2026-12-03)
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

## 8.6 Agent (`vf/agent.py`)

Engines: `local` (Qwen3.5-9B via `/llm/chat`; replies must be one JSON object matching a pydantic
schema; one repair retry) and `rules` (deterministic fallback, used when the LLM fails or with
`VF_AGENT=rules`). Thinking mode is off (`VF_AGENT_THINKING=1` enables it; ~2 min per plan, no better
in tests).
