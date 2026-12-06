# 4. Human review

Every step ends in `awaiting_review` (or `failed`, which is reviewed the same way).

**Stalled requests and Recover (since 2026-12-03).** A step's log is written only when it finishes. If the console
or the workstation's services stop while a step runs (seen 2026-12-03: `Linger=no` on ff-ws stopped every user service
whenever the last SSH session closed), the request stays `running` with no attempt to review, and Redo / Undo / going
back all refuse it. The console shows such a request as **stalled** (status `running` but no action of this console
behind it) with a **Recover** button (tap twice). `Orchestrator.recover` writes the cut-off attempt as a `failed` log
with an `interrupted` note (the decision that started it, e.g. the Adjust text, which is put back in the Adjust box)
and the previous attempt's inputs, and puts the request back under review: Redo, Adjust, Undo or going back to an
earlier attempt then work as usual. A cut-off first attempt of a step is redone from scratch. Playground runs left
`queued`/`running` are marked failed when the console starts.

| Action                                    | Effect                                                                                                                                                                  | Available                                   |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| **Accept**                                | Marks the attempt accepted; runs the next step (or completes the request after matte)                                                                                   | not on failed attempts                      |
| **Adjust** + feedback                     | New attempt of the same step, with inputs changed from the feedback                                                                                                     | all steps except reuse / photo-sourced pose |
| **Redo**                                  | New attempt with **identical inputs** (same seed)                                                                                                                       | always                                      |
| **Edit in 3D**                            | New pose attempt from the 3D editor                                                                                                                                     | pose step                                   |
| **Edit an area**                          | New attempt where only the painted area changes (§3.6; decision `inpaint`)                                                                                              | identity, view and generate steps           |
| **New views**                             | New attempt with new turnaround views (other seeds); the identity image stays (§3.1; decision `views`)                                                                  | identity step (older pipeline)              |
| **Try another seed**                      | New attempt of the same view with another seed (§3.0; decision `views`, derivation `seed`)                                                                              | view steps of identity requests             |
| **Undo to step k** / **Branch from here** | Starts a new branch after accepted attempt _k_; the step after _k_ runs again. Also works after completion (the old `final.png` is withdrawn; its image stays archived) | not on rejected requests                    |
| **Go back to this attempt**               | Any earlier attempt (a retry, adjustment, area edit, another seed…) is under review again: a new log copies its result and inputs (derivation `revisit`, `revisit_of`; no GPU run), hung under the original's parent so the steps accepted before it on its branch are the chain again. The attempt that was under review is marked `abandoned`; after completion the final files are withdrawn. In the UI: the "Earlier attempts of this step" strip on the review card, or select any attempt in the history tree | not on rejected requests, failed attempts or source logs |
| **Reject**                                | Stops the request permanently (`status: rejected`); everything stays archived                                                                                           | always (two-click confirm in the UI)        |

Advisory information (pose match, detected point counts, alpha statistics, identity warnings,
VRAM notes) is displayed but never decides anything.
