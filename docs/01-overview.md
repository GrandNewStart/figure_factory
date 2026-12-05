# 1. Overview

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
