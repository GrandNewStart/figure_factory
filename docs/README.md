# figure_factory — System Documentation

_Version as of 2026-12-04. Describes the system as implemented, not as planned._

**Goal:** a light-weight agentic system that consistently generates human figures in instructed poses. It
targets a 16 GB VRAM system: a single 16 GB GPU is enough. (Named Vision Factory until 2026-12-04.)

figure_factory produces images of **one consistent character in a chosen pose, with the background
removed** (RGBA PNG). Every step runs on local hardware, and every intermediate result is reviewed by a
person before the pipeline continues. Every attempt is archived with full provenance.

## Contents

Each section is its own file; references such as §3.4 point to section 3.4, which is in the file numbered 03.

- [1. Overview](01-overview.md)
- [2. Architecture](02-architecture.md)
- [3. The pipeline](03-pipeline.md)
- [4. Human review](04-human-review.md)
- [5. Workspace and logs](05-workspace-and-logs.md)
- [6. Models](06-models.md)
- [7. Workstation service (GPU)](07-gpu-service.md) (7.6: any number of GPU services)
- [8. Console application (runs on vf-ws)](08-console.md)
- [9. Operations](09-operations.md)
- [10. Performance reference](10-performance.md)
- [11. Design decisions and experiment record](11-design-decisions.md)
- [12. Known limitations and roadmap](12-limitations-and-roadmap.md)
- [Appendix — Environment](appendix-environment.md)
