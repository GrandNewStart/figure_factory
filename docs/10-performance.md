# 10. Performance reference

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
| Generate prompt (LLM, non-thinking)             | 5–6 s (the old general plan: 20–26 s) | 10.7 GB   |
| Model swaps (LLM ⇄ image engine)                | 13–17 s each way                    | —         |
| First call after service start                  | +~40 s (text encoder + engine load) | —         |

Pose-match on edited poses (3 seeds): 0.98–0.99. Occasional misses (e.g. 0.87) are flagged by the
advisory score.
