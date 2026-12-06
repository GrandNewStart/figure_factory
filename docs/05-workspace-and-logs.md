# 5. Workspace and logs

The workspace lives **only on the Mac**: `vision_factory/workspace/` (override with `FF_WORKSPACE`).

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
      logs/NNNN_{step}.json               one file per attempt (0001_input, 0002_identity, …)
      final.png                           RGBA result (present only while the request is completed)
      summary.json
```
Request folders moved from the workspace root into `requests/` on 2026-11-30.
Asset ids are random UUIDs. Images keep their source format (PNG), and data sits next to them as JSON.

## 5.1 Step log (`logs/NNNN_{step}.json`)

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

## 5.2 Artifact descriptors

`{uuid, kind, source, file, role, width, height, mode}`. Artifacts from another request (identity
reuse) carry `request_id` and are linked, not copied.

| Role                                                                        | Produced by                                                          |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `identity_upload`, `pose_upload`, `depth_upload`                            | user inputs                                                          |
| `plan`                                                                      | a generate request's source log (§3.3.1)                               |
| `identity_ref`                                                              | identity                                                             |
| `identity_pre_edit`                                                         | identity (reference mode: the crop before the first appearance edit) |
| `pose_source`, `pose_overlay`, `control`, `pose`, `pose3d`, `depth_control` | pose                                                                 |
| `candidate`, `pose_check`                                                   | generate                                                             |
| `refined`, `refine_overlay`                                                 | refine                                                               |
| `final_candidate`                                                           | matte                                                                |

## 5.3 `summary.json`

`request_id`, `prompt`, `pipeline`, `status` (`in_progress` \| `running` \| `awaiting_review` \|
`completed` \| `rejected`), `current_step`, `current_seq`, `accepted_chain` (list of `seq`),
`final_artifact`, `final_file`, `gpu_seconds_total`, timestamps.

The accepted chain is derived by following `parent_seq` links and keeping logs whose review is
`accept`. This is also how agent tools can rebuild the context of a request.

## 5.4 Global assets: identities, poses and images (`ff/assets.py`)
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
- CLI: `ff assets [identity|pose]`, `ff assets --delete KIND ID`, `ff new … --identity ID --pose ID`.
- Requests made before the store existed were imported once on 2026-11-30 (`Assets().backfill()`): 17 identities and
  20 poses. Older logs may still link an identity from another request (`mode: reuse`); that keeps working.
