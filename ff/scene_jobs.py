"""Render jobs for the 3D scene step.

The body, the pose-edit operations and every exported map are implemented once, in the browser editor
(ff/web/static/body3d.js). The scene step therefore asks the review UI's open page to render: it queues a
job and waits; the page polls GET /api/scene/jobs/next, renders the job with a hidden editor and posts the
result back. If no page claims the job (the UI is not open, or the step runs from the CLI), the attempt
fails with a hint instead of hanging.
"""
from __future__ import annotations

import secrets
import threading
import time

from . import config


class SceneRenderError(RuntimeError):
    pass


class RenderQueue:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}

    def render(self, spec: dict, claim_timeout: float | None = None, timeout: float | None = None) -> dict:
        claim_timeout = config.SCENE_CLAIM_TIMEOUT_S if claim_timeout is None else claim_timeout
        timeout = config.SCENE_RENDER_TIMEOUT_S if timeout is None else timeout
        jid = secrets.token_hex(6)
        job = {"spec": spec, "event": threading.Event(), "claimed_at": None, "result": None, "error": None,
               "created": time.time()}
        with self._lock:
            self._jobs[jid] = job
        try:
            if not job["event"].wait(claim_timeout) and job["claimed_at"] is None:
                raise SceneRenderError("no review page picked up the render: the 3D scene is rendered by the "
                                       "review UI's browser page, so keep the review page open and press Redo")
            if not job["event"].wait(timeout):
                raise SceneRenderError(f"the browser did not finish rendering within {timeout:.0f}s")
            if job["error"]:
                raise SceneRenderError(f"the browser could not render the scene: {job['error']}")
            return job["result"]
        finally:
            with self._lock:
                self._jobs.pop(jid, None)

    def next_job(self) -> tuple[str, dict] | None:
        """Claim the oldest unclaimed job (or one claimed >30 s ago by a page that went away)."""
        now = time.time()
        with self._lock:
            for jid, job in sorted(self._jobs.items(), key=lambda kv: kv[1]["created"]):
                if job["event"].is_set():
                    continue
                if job["claimed_at"] is None or now - job["claimed_at"] > 30:
                    job["claimed_at"] = now
                    return jid, job["spec"]
        return None

    def complete(self, jid: str, result: dict | None = None, error: str | None = None) -> bool:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None or job["event"].is_set():
                return False
            job["result"], job["error"] = result, error
            job["event"].set()
            return True


queue = RenderQueue()
