"""REST client for the workstation GPU services (stateless: every call carries its own inputs)."""
from __future__ import annotations

import base64
import contextlib
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import config


class ServiceError(Exception):
    def __init__(self, status: int, detail):
        self.status, self.detail = status, detail
        super().__init__(f"HTTP {status}: {detail}")


# ---- which workstation: every call of one step goes to the same one (its models stay loaded there) ----------
_local = threading.local()
_lock = threading.Lock()
_leases: dict[str, int] = {}          # label -> steps of this process running there
_probe: dict[str, tuple] = {}         # label -> (time, health dict | None)


def _stale(label: str, max_age: float = 5.0) -> bool:
    t, h = _probe.get(label, (0.0, None))
    return time.time() - t > (max_age if h is not None else 30.0)


def _health_of(label: str, max_age: float = 5.0) -> dict | None:
    t, h = _probe.get(label, (0.0, None))
    if time.time() - t > (max_age if h is not None else 30.0):   # an unreachable host is asked again after 30 s
        try:
            h = _get(config.API_HOSTS[label], "/health", 5)
        except ServiceError:
            h = None
        _probe[label] = (time.time(), h)
    return h


def pick_host() -> str:
    """The reachable workstation with the least work: this process's steps there + its own busy flag and queue
    (which also counts jobs of other processes, e.g. the CLI). Ties go to the first listed."""
    stale = [l for l in config.API_HOSTS if _stale(l)]
    if len(stale) > 1:   # ask the stale hosts together, so a dead one doesn't hold up the choice
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(16, len(stale))) as ex:
            list(ex.map(_health_of, stale))
    best, score = None, None
    for i, label in enumerate(config.API_HOSTS):
        h = _health_of(label)
        if h is None:
            continue
        s = (_leases.get(label, 0) + (1 if h.get("busy") else 0) + int(h.get("queue_depth") or 0), i)
        if score is None or s < score:
            best, score = label, s
    return best or next(iter(config.API_HOSTS))   # none answers: the first, so the error names it


@contextlib.contextmanager
def session():
    """Run one step (or any action) on one workstation."""
    if getattr(_local, "host", None):   # nested: keep the outer choice
        yield _local.host
        return
    with _lock:
        label = pick_host()
        _leases[label] = _leases.get(label, 0) + 1
    _local.host, _local.used = label, [label]
    try:
        yield label
    finally:
        _local.host, _local.used = None, []
        with _lock:
            _leases[label] -= 1


def host_label() -> str:
    """The workstation of the current step (logged in each step's `service.host`)."""
    return getattr(_local, "host", None) or pick_host()


def hosts_used() -> str:
    """For the step log: the GPU service(s) this step's calls went to, e.g. "ws2+ws1" when a call was sent to another
    host (a model it lacks, or a kind of call it avoids)."""
    return "+".join(getattr(_local, "used", None) or [host_label()])


def _url() -> str:
    return config.API_HOSTS[host_label()]


def _call_kind(path: str, payload: dict | None) -> str | None:
    p = payload or {}
    if p.get("model") == "flux2":   # FLUX.2 klein: only installed on ff-ws
        return "flux2"
    if path == "/generate" and (p.get("control_image") or p.get("extra_controls")):
        return "control"
    if path == "/inpaint" and p.get("method") == "inpaint":   # masked generation runs through the ControlNet
        return "control"
    if path == "/refine":
        return "refine"
    return None


_models: dict[str, set] = {}   # label -> registered model names (older services: from /models, asked once)


def _models_of(label: str, h: dict) -> set | None:
    if "models" in h:
        return set(h["models"])
    if label not in _models:
        try:
            _models[label] = {m["name"] for m in _get(config.API_HOSTS[label], "/models", 5)["models"]}
        except (ServiceError, KeyError, TypeError):
            return None
    return _models[label]


def _fit(label: str, kind: str | None) -> int | None:
    """How well a host suits a call: None = can't (unreachable, or the model isn't installed); 1 = would rather not
    (it declared the kind in FF_AVOID, or the console's FF_HOST_AVOID says so); 2 = fine."""
    h = _health_of(label)
    if h is None:
        return None
    if kind == "flux2":
        models = _models_of(label, h)
        if models is not None and not any(m.startswith("flux2") for m in models):
            return None
    avoid = set(h.get("avoid") or ()) | set(config.HOST_AVOID.get(label, ()))
    return 1 if kind in avoid else 2


def _load(label: str) -> int:
    h = _health_of(label) or {}
    return _leases.get(label, 0) + (1 if h.get("busy") else 0) + int(h.get("queue_depth") or 0)


def _base_for(path: str, payload: dict | None) -> str:
    """The session's host, unless it can't or shouldn't take this kind of call: then the best other host (one that
    takes it without reservation, least loaded first). Works for any number of hosts."""
    label = host_label()
    kind = _call_kind(path, payload)
    if kind:
        here = _fit(label, kind)
        if here != 2:
            ranked = sorted(((-(f := _fit(o, kind) or 0), _load(o), i, o) for i, o in enumerate(config.API_HOSTS)
                             if o != label and _fit(o, kind)), key=lambda t: t[:3])
            if ranked and (here is None or -ranked[0][0] > here):
                label = ranked[0][3]
            elif here is None and kind == "flux2":
                raise ServiceError(503, "no reachable GPU service has FLUX.2 klein installed "
                                        "(download it there, or choose a Qwen-Image model)")
    used = getattr(_local, "used", None)
    if used is not None and label not in used:
        used.append(label)
    return config.API_HOSTS[label]


def _headers(extra: dict | None = None) -> dict:
    """FF_API_TOKEN goes to every GPU service; one without a token ignores it."""
    return {**(extra or {}), **({"Authorization": f"Bearer {config.API_TOKEN}"} if config.API_TOKEN else {})}


TOKEN_REJECTED = "rejected the token: set the same FF_API_TOKEN on the console and on the GPU service"


def _get(base: str, path: str, timeout: float) -> dict:
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, headers=_headers()), timeout=timeout) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        raise ServiceError(e.code, f"GPU service {base} {TOKEN_REJECTED}" if e.code == 401 else
                           f"GPU service {base}: HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        raise ServiceError(0, f"workstation unreachable ({base}): {e}") from None
    auth = out.get("auth") if path == "/health" and isinstance(out, dict) else None
    if auth and auth.get("required") and auth.get("ok") is not True:   # unusable: every real call would get a 401
        raise ServiceError(401, f"GPU service {base} {TOKEN_REJECTED}")
    return out


def _call(path: str, payload: dict | None = None, timeout: float = config.API_TIMEOUT_S) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    base = _base_for(path, payload)
    req = urllib.request.Request(base + path, data=data, headers=_headers({"Content-Type": "application/json"}))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise ServiceError(401, f"GPU service {base} {TOKEN_REJECTED}") from None
        try:
            body = json.load(e)
        except Exception:
            body = e.reason
        raise ServiceError(e.code, body.get("detail", body) if isinstance(body, dict) else body) from None
    except urllib.error.URLError as e:
        raise ServiceError(0, f"workstation unreachable ({base}): {e.reason}") from None
    except (TimeoutError, ConnectionError) as e:   # e.g. the reply was lost when the Tailscale link dropped
        raise ServiceError(0, f"no reply from the workstation within {timeout:.0f}s ({type(e).__name__})") from None


def health() -> dict:
    """Health of every workstation: {label: health dict, or {"error"}}."""
    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        label, base = item
        try:
            return label, _get(base, "/health", 10)
        except ServiceError as e:
            return label, {"error": str(e)}

    # all hosts at once: one unreachable host must not hold up the others
    with ThreadPoolExecutor(max_workers=min(16, max(1, len(config.API_HOSTS)))) as ex:
        out = dict(ex.map(one, config.API_HOSTS.items()))
    for label, h in out.items():
        _probe[label] = (time.time(), None if "error" in h else h)
    return out


def llm_chat(messages: list[dict], *, max_new_tokens: int = 2048, temperature: float = 0.0,
             thinking: bool = False) -> dict:
    """POST /llm/chat on the workstation's local LLM. Images: {"type": "image", "image_b64": ...}.
    A reply normally takes under 2 minutes (model load included). A lost reply (seen 2026-11-30: the workstation
    answered in 36 s, the Mac waited 15 min) is retried once after config.LLM_TIMEOUT_S."""
    payload = {"messages": messages, "max_new_tokens": max_new_tokens, "temperature": temperature, "thinking": thinking}
    try:
        return _call("/llm/chat", payload, timeout=config.LLM_TIMEOUT_S)
    except ServiceError as e:
        if e.status != 0:
            raise
        return _call("/llm/chat", payload, timeout=config.LLM_TIMEOUT_S)


def body_asset(kind: str, gender: str = "neutral") -> bytes:
    """GET /body/model (skinned SMPL-X glTF) or /body/meta (its joint/shape data, JSON) as raw bytes."""
    assert kind in ("model", "meta")
    url = f"{_url()}/body/{kind}?gender={urllib.parse.quote(gender)}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=_headers()), timeout=config.API_TIMEOUT_S) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise ServiceError(401, f"GPU service {_url()} {TOKEN_REJECTED}") from None
        try:
            detail = json.load(e).get("detail")
        except Exception:
            detail = e.reason
        raise ServiceError(e.code, detail) from None
    except urllib.error.URLError as e:
        raise ServiceError(0, f"workstation unreachable ({url}): {e.reason}") from None


def pose_extract(image: bytes) -> dict:
    """POST /pose/extract -> {pose, summary, skeleton_png (bytes), overlay_png (bytes)}."""
    r = _call("/pose/extract", {"image_b64": base64.b64encode(image).decode()})
    return {"pose": r["pose"], "summary": r["summary"], "seconds": r["seconds"],
            "skeleton_png": base64.b64decode(r["skeleton_png_b64"]),
            "overlay_png": base64.b64decode(r["overlay_png_b64"])}


def identity_analyze(image: bytes, select: str = "largest") -> dict:
    """POST /identity/analyze -> {face (bytes|None), figure (bytes|None), info, warnings}."""
    r = _call("/identity/analyze", {"image_b64": base64.b64encode(image).decode(), "select": select})
    dec = lambda k: base64.b64decode(r[k]) if r.get(k) else None
    return {"face": dec("face_png_b64"), "figure": dec("figure_png_b64"), "info": r["info"],
            "warnings": r["warnings"], "seconds": r["seconds"]}


def refine(image: bytes, identity: bytes | None, regions: list[str], style: str, seed: int,
           verify: bool = True, regions_hint: dict | None = None, model: str = "turbo") -> dict:
    """POST /refine -> {png (bytes), overlay_png (bytes), regions (refined), skipped (with reasons), meta}.
    verify: let the service's vision LLM skip faces/hands that are not actually visible.
    regions_hint: a 3D scene's skeleton + per-part visibility, used instead of the LLM where DWPose agrees."""
    payload = {"image_b64": base64.b64encode(image).decode(), "regions": regions, "style": style, "seed": seed,
               "verify": verify, "model": model}
    if regions_hint:
        payload["regions_hint"] = regions_hint
    if identity is not None:
        payload["identity_b64"] = base64.b64encode(identity).decode()
    r = _call("/refine", payload)
    return {"png": base64.b64decode(r["png_b64"]), "overlay_png": base64.b64decode(r["overlay_png_b64"]),
            "regions": r["regions"], "skipped": r.get("skipped", []), "meta": r["meta"]}


def inpaint(image: bytes, mask: bytes, instruction: str, *, identity: bytes | None = None, method: str = "edit",
            seed: int = 0, model: str = "turbo") -> dict:
    """POST /inpaint: change only the masked area (white = change). -> {png, overlay_png, meta}."""
    payload = {"image_b64": base64.b64encode(image).decode(), "mask_b64": base64.b64encode(mask).decode(),
               "instruction": instruction, "method": method, "seed": seed, "model": model}
    if identity is not None:
        payload["identity_b64"] = base64.b64encode(identity).decode()
    r = _call("/inpaint", payload)
    return {"png": base64.b64decode(r["png_b64"]), "overlay_png": base64.b64decode(r["overlay_png_b64"]), "meta": r["meta"]}


def matte(image: bytes, method: str = "birefnet", **opts) -> tuple[bytes, dict]:
    """POST /matte -> (RGBA png bytes, meta)."""
    r = _call("/matte", {"image_b64": base64.b64encode(image).decode(), "method": method, **opts})
    return base64.b64decode(r["png_b64"]), r["meta"]


def pose_render(pose: dict, width: int, height: int, background: bytes | None = None) -> bytes:
    payload = {"pose": pose, "width": width, "height": height}
    if background is not None:
        payload["background_b64"] = base64.b64encode(background).decode()
    return base64.b64decode(_call("/pose/render", payload)["png_b64"])


def generate(*, prompt: str, references: list[bytes] = (), control_image: bytes | None = None,
             extra_controls: list | None = None, init_image: bytes | None = None, **params) -> tuple[bytes, dict]:
    """POST /generate. `references` / `control_image` / `init_image` are raw image bytes; `extra_controls` is
    [(image bytes, scale, kind[, end fraction])] (e.g. a depth map next to the pose skeleton). `init_image` with
    `strength` < 1 is image-to-image. Returns (png_bytes, meta)."""
    payload = {"prompt": prompt, **{k: v for k, v in params.items() if v is not None}}
    if init_image is not None:
        payload["init_image"] = base64.b64encode(init_image).decode()
    if extra_controls:
        payload["extra_controls"] = [{"image_b64": base64.b64encode(c[0]).decode(), "scale": c[1], "kind": c[2],
                                      "end": c[3] if len(c) > 3 else 1.0} for c in extra_controls]
    if references:
        payload["references"] = [base64.b64encode(b).decode() for b in references]
    if control_image is not None:
        payload["control_image"] = base64.b64encode(control_image).decode()
    r = _call("/generate", payload)
    return base64.b64decode(r["image_png_b64"]), {"call_id": r["call_id"], **r["meta"]}
