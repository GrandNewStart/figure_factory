# 6. Models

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
