# 11. Design decisions and experiment record

## 11.1 Engine

SDXL + IP-Adapter/InstantID (original idea) was replaced by **Qwen-Image-2.1**, one model covering
generation, reference-based identity, local edits and RGBA. FP8 transformer, CPU-streamed text
encoder and 768 px VAE tiles (smaller tiles left seams) make it fit 16 GB.

## 11.2 Pose control — three approaches tested

| Approach                                                   | Identity                    | Fine pose (crossed arms) | Verdict  |
| ---------------------------------------------------------- | --------------------------- | ------------------------ | -------- |
| Skeleton as a 2nd reference image                          | kept                        | ✗ coarse only            | rejected |
| Pose photo as a 2nd reference                              | ✗ copies the photo's person | —                        | rejected |
| **ControlNet-Union + identity reference** (custom adapter) | kept                        | ✓                        | adopted  |

Edited (3D) poses: the old prompt's pose wording fought the skeleton (pose match 0.74), so it is
stripped and the strength raised to 1.4 (0.98+). Adding hand/face points made 1.0 sufficient too; 1.4 is
kept as margin.

## 11.3 Background removal

Native RGBA generation was visibly worse than normal generation. Generating normally and matting
with BiRefNet + foreground colour estimation gives clean hair edges and keeps the exact pixels.

## 11.4 Depth control from a 3D mannequin — did not help

Test: arm reaching toward the camera, 2 seeds.

| Depth setting                           | Effect                                           |
| --------------------------------------- | ------------------------------------------------ |
| sharp, 1.0                              | renders a wooden mannequin instead of the person |
| sharp, 1.0, first 25–40 % of steps only | still mannequin-like, broken anatomy             |
| sharp, 0.5                              | no benefit, sometimes damages clothing           |
| blurred, 0.35–0.6 / sharp 0.25          | clean, but no visible effect                     |

So depth is opt-in and sent in the harmless setting (blurred 24 px, 0.5). Possible future routes: a
realistic body mesh, depth estimated from a real pose photo, or the 40-step base model for depth jobs.

## 11.5 Local agent

A cloud LLM was dropped by owner decision (everything local). Qwen3.5-9B (vision-language,
Apache-2.0) was chosen over reusing the Qwen-Image text encoder, which is a fine-tune of unknown chat
quality. The rule-based fallback alone was inadequate: it can only append feedback (e.g. "make the
jacket green" left "red" in the prompt).

## 11.6 Memory incidents (all fixed)

- 15.0 GB budget had no margin → OOM at an estimated 14.98 GB → budget 14.5 GB.
- Leftover small models weren't in per-job estimates → exclusive big jobs.
- A strong reference in the ControlNet hooks kept an evicted transformer alive → weak reference.
- FP8 per-row quantization produced NaNs on a layer whose input rows can be all zero → that layer stays bf16.
- Pinned RAM wasn't returned after unload → host cache release.
- Pinning the transformer in RAM froze the workstation → removed; RAM floor + watchdog added.

## 11.7 Putting the character onto a 3D scene: four strategies compared (phase 4)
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

## 11.8 Area edits: crop-and-edit vs. masked generation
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

## 11.9 Turnaround views: three methods compared
On 2026-12-01, 4 identities (red hoodie with arms crossed, white tee, curly red hair with hands behind the head, navy
suit), 4 views each, fixed seeds:

| Method | Result |
|---|---|
| A. Edit the identity image ("the same person … seen from behind"), no skeleton | Drifts: the hoodie became a yellow coat in the back and right views |
| B. Identity as reference + a standing skeleton per view | Consistent outfit and person in all views. Both profiles faced image-right |
| C. One 4-panel turnaround sheet (1536×1024, skeleton sheet) | Consistent, but each view is only 384 px wide; the reference had to drop to 576 px (VRAM); both profiles faced right |

- Wording the direction ("faces the left edge of the image, the left arm nearest to the camera") gave the same image
  pixel for pixel: the profile direction comes from the model's bias, not from the prompt or the skeleton's nose.
- Chosen: **B + mirror trick for the left view** (§3.1). On the same 4 identities: 16 of 16 views correct, every
  profile facing the right way at the first try (the DWPose check agreed every time), the outfit, hair and
  shoes the same in all four views, and arms crossed / hands behind the head turned into a relaxed standing pose.
  About 40–50 s per view.

## 11.10 Other image models for hard poses (2026-12-02)
The owner reported that generation often misses the pose. In the logs, 88 of 266 generate attempts scored below 0.7,
concentrated in a few 3D-scene requests retried many times: three-quarter back views from a low camera (0.07–0.25,
29 attempts on one request) and a high-angle mid-air pose (~0.6, 23 attempts).

Test: 7 hard poses (the owner's 3 failing skeletons, used as stick figures only, plus 4 hard scenes from §11.7) ×
the 2 test characters of §11.7 × 2 seeds. Pipeline-style prompts with the cleaned pose text (§3.3).

| Model | Mean pose score | Time per image | Notes |
|---|---|---|---|
| Qwen-Image-2.1-Turbo + ControlNet (current) | 0.56 | ~45–60 s per call | Pose visibly right on the crawl and back-view cases |
| Qwen-Image-2.1 base, 40 steps | no better (0.13 / 0.30 on the two cases run) | ~3.5 min | Stopped after 2 cases |
| FLUX.2 klein 9B (4 steps) + RefControl pose LoRA | 0.54 | 17–22 s + ~35 s load per batch | Slightly better from a high camera (0.91 vs 0.86); worse on the mid-air pose (stood the person upright); 12.6 GB peak |

Findings:
- **No model is clearly better on pose.** FLUX.2 is faster, and its identity and image quality are good. It stays
  installed (`POST /flux2/batch`, `services/stages/flux2.py`); the owner can pick it for any generation (§3.7).
  - Weights: `black-forest-labs/FLUX.2-klein-9B` (FLUX Non-Commercial License) and the RefControl pose LoRA
    (Apache-2.0).
  - Loading: the text encoder (Qwen3-8B FP8) and the transformer (FP8, LoRA merged in bf16 on the CPU, quantized
    block by block) never share the GPU. Free RAM never went below 11 GB.
- **The old pose text did real damage.** With the pre-fix "A nude mannequin is…" wording, Turbo drew a bald mannequin
  head or a bare mannequin body (8 of 8 images on those poses). Fixed in §3.3.
- **The pose score misleads on extreme camera angles.** It scales both skeletons by torso length. In the owner's
  low-camera scene the projected torso is 101 px, so the target's legs are 4.4 torso lengths long (about 1.4 in a
  normal photo). Images with the right pose (back turned, hands on hips) scored 0.07–0.19, and the mannequins drawn
  by the old wording scored higher than correct images. The many retries on those requests were partly chasing a
  score that couldn't rise. No model reproduces such strong foreshortening: all of them draw normal proportions.
- FLUX.2 klein **base** 9B (50 steps, recommended for the LoRA) is behind a separate Hugging Face gate and was not
  tested. FLUX.3 klein (5.6B) was not tested: its README mentions no pose control.
