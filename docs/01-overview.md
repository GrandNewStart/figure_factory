# 1. Overview

| Step         | Input                                                                             | Output                                                            |
| ------------ | --------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| **Identity** | a prompt(mandatory), reference images (optional, from disk or library)            | the character (front) + left / back / right views → `identities/` |
| **Pose**     | a prompt and/or a saved 3D pose to edit; neither = a neutral body to pose by hand | a 3D scene + skeleton + maps → `poses/`                           |
| **Generate** | a saved identity + a saved pose (both required), optional setting/style prompt    | an image → `images/`                                              |
| **Refine**   | one image: library (identity, view, pose, image) or disk                          | an image → `images/`                                              |
| **Matte**    | one image: library or disk                                                        | a transparent PNG → `images/`                                     |

- Area edits (§3.6) work on Identity and Generate.
- Every attempt, decision and intermediate image is archived.

| Principle                  | What it means in practice                                                                                            |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| Human in the loop          | All 5 steps stop for review: accept, adjust, redo, edit, undo/branch, or reject. Automated scores are advisory only. |
| Full traceability          | Append-only step logs; every image has a UUID; nothing is overwritten.                                               |
| Completely local           | All models run on your GPU, including the agent LLM. No cloud APIs.                                                  |
| Service/console separation | The services handle AI tasks while the console handles your requests. Each are deployed separately.                  |
| Stateless compute          | The services keep no request state. The console owns all data and decisions.                                         |
| Fit a 16 GB GPU safely     | Per-job VRAM estimates, a RAM floor, and refusal instead of risk.                                                    |
