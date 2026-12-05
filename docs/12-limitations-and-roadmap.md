# 12. Known limitations and roadmap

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
