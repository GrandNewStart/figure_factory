"""Command-line review loop (the stand-in for the review UI).

    vf new CATEGORY ["PROMPT"] [options]                   start a request: identity | pose | generate | refine | matte
    vf session CATEGORY ["PROMPT"] [...]                   start + review interactively until done
    vf session --resume [REQ]                              continue reviewing an existing request
    vf accept | reject | adjust "FEEDBACK" | redo [--req REQ]
    vf undo --to SEQ [--req REQ]
    vf revisit SEQ [--req REQ]           go back to an earlier attempt (it is under review again)
    vf status [REQ] · vf list · vf show [REQ] [SEQ]
    vf assets [identity|pose|image] · vf assets --delete KIND ID   the library
    options: --ref IMG (identity references; refine/matte input) · --identity ID · --pose ID (generate needs both;
             pose edits a saved pose) · --image KIND:ID[:ROLE] (refine/matte from the library)
    pose requests render in the review UI's page: keep it open.
REQ defaults to the most recent request. Images are opened in Preview unless --no-open.
Run with:  .venv/bin/python -m vf <command>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import textwrap

from . import client, config
from .orchestrator import Orchestrator, ReviewError
from .workspace import Request

OPEN = True


def _req(rid: str | None) -> Request:
    return Request(rid) if rid else Request.latest()


LABELS = {"character_description": "character", "identity_mode": "identity", "identity_prompt": "id prompt",
          "pose_description": "pose", "generation_prompt": "gen prompt", "identity_ref": "identity",
          "identity_upload": "upload"}


def _wrap(label: str, text: str, width: int = 100) -> str:
    label = LABELS.get(label.rstrip(":"), label.rstrip(":")) + ":"
    return textwrap.fill(text or "", width=width, initial_indent=f"  {label:<12}", subsequent_indent=" " * 14)


def show_entry(req: Request, e: dict, open_images: bool = True) -> None:
    head = f"#{e['seq']:04d} {e['step']}  (attempt {e['attempt']}"
    if e["derivation"] != "fresh":
        head += f", {e['derivation']} of #{e['parent_seq']:04d}"
    shown = e["review"]["decision"] + "ed" if e.get("review") and e["review"]["decision"] in ("accept", "reject") \
        else (e["review"]["decision"] if e.get("review") else e["status"])
    head += f")  [{'failed → ' if e['status'] == 'failed' and e.get('review') else ''}{shown}]"
    print("\n" + head)
    inp, out = e.get("inputs") or {}, e.get("outputs") or {}
    if e["error"]:
        print(_wrap("ERROR", e["error"]))
    if e["step"] == "plan" and out.get("data"):
        p = out["data"]
        for k in ("title", "style", "identity_mode", "character_description", "identity_prompt",
                  "pose_description", "generation_prompt", "notes"):
            if p.get(k):
                print(_wrap(k, str(p[k])))
    elif inp.get("prompt"):
        print(_wrap("prompt:", inp["prompt"]))
    if inp.get("feedback") or (e["derivation"] == "adjust"):
        rev = inp.get("agent_revision") or {}
        if rev.get("rationale"):
            print(_wrap("revision:", f"{rev['rationale']}  [{rev.get('engine')}]"))
    adv = e.get("advisory") or {}
    if adv.get("warning"):
        print(_wrap("WARNING:", adv["warning"]))
    if e["step"] == "pose" and "people_detected" in adv:
        d = (adv.get("skeleton") or [{}])[0]
        print(_wrap("skeleton:", f"{adv['people_detected']} person(s); body points {d.get('body_points')}/18, "
                                 f"hand points {d.get('hand_points')}/42"))
    if adv.get("pose_similarity") is not None:
        worst = f" (least matching: {', '.join(adv['least_matching'])})" if adv.get("least_matching") else ""
        print(_wrap("pose match:", f"{adv['pose_similarity']:.2f} over {adv['joints_compared']} joints{worst}"))
    if adv.get("note"):
        print(_wrap("note:", adv["note"]))
    if e["step"] == "identity" and inp.get("mode") == "reuse":
        print(_wrap("identity:", "reused from an earlier request (no generation)"))
    if e["step"] == "identity" and inp.get("mode") == "reference":
        print(_wrap("identity:", f"uploaded image, person: {inp.get('select')}, using: {inp.get('use')}"))
    params = inp.get("params") or {}
    meta = (e.get("service") or {}).get("meta") or {}
    if params:
        bits = [f"seed {params.get('seed')}", params.get("model", "")]
        if params.get("width"):
            bits.append(f"{params['width']}x{params['height']}")
        if meta.get("gpu_seconds") is not None:
            bits.append(f"gpu {meta['gpu_seconds']}s")
        if meta.get("vram_mode"):
            bits.append(f"vram {meta['vram_mode']} {meta.get('vram_peak_gb')}GB")
        if inp.get("references"):
            bits.append(f"{len(inp['references'])} ref(s)")
        print(_wrap("params:", " · ".join(str(b) for b in bits if b)))
    if e.get("agent"):
        a = e["agent"]
        print(_wrap("agent:", f"{a.get('engine')} {a.get('model', '')} {a.get('note', '')}".strip()))
    images = []
    for a in out.get("artifacts", []):
        path = req.path_of(a)
        print(_wrap(f"{a.get('role', a['kind'])}:", str(path)))
        if a["kind"] == "image" and a.get("role") not in ("pose_source", "control", "refine_overlay", "pose_check"):
            images.append(str(path))  # pose step: open the overlay only
    if e.get("review") and e["review"].get("feedback"):
        print(_wrap("feedback:", e["review"]["feedback"]))
    if open_images and OPEN and images:
        subprocess.run(["open", *images], check=False)


def show_status(req: Request) -> None:
    s = req.summary
    print(f"\nrequest {s['request_id']}  status: {s['status']}  "
          f"chain: {s['accepted_chain']}  gpu: {s['gpu_seconds_total']}s")
    if s["status"] == "completed":
        print(f"  final: {req.dir / s['final_file']}")
    if s["status"] == "awaiting_review":
        e = req.log(s["current_seq"])
        show_entry(req, e)
        acts = "accept | adjust \"…\" | reject | redo" if e["status"] != "failed" else "redo | adjust \"…\" | reject"
        print(f"\n  → awaiting your review: {acts}   (undo --to N to branch from an accepted step)")


def session(orc: Orchestrator, req: Request) -> None:
    while True:
        show_status(req)
        s = req.summary
        if s["status"] != "awaiting_review":
            return
        failed = req.log(s["current_seq"])["status"] == "failed"
        choice = input("\n[a]ccept  [j] adjust  [r]eject  [d] redo  [u]ndo  [q]uit > ").strip().lower()
        try:
            if choice == "a" and not failed:
                orc.decide(req, "accept")
            elif choice == "j":
                fb = input("feedback > ").strip()
                if fb:
                    orc.decide(req, "adjust", fb)
            elif choice == "r":
                if input("reject stops the whole request. sure? [y/N] ").strip().lower() == "y":
                    orc.decide(req, "reject")
            elif choice == "d":
                orc.redo(req)
            elif choice == "u":
                orc.undo(req, int(input(f"undo to accepted seq {s['accepted_chain']} > ")))
            elif choice == "q":
                print(f"left awaiting review. resume: python -m vf session --resume {req.id}")
                return
        except (ReviewError, ValueError) as e:
            print(f"  ! {e}")


def _main(argv: list[str] | None = None) -> None:
    global OPEN
    ap = argparse.ArgumentParser(prog="vf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-open", action="store_true", help="don't open images in Preview")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("new", "session"):
        p = sub.add_parser(name, help="a new request of one category (DOCUMENTATION §3.0)")
        p.add_argument("category", nargs="?", choices=tuple(config.CATEGORIES))
        p.add_argument("prompt", nargs="?", default="")
        p.add_argument("--ref", action="append", default=[], help="image from disk: identity reference (repeatable), "
                                                                  "or the refine / matte input")
        p.add_argument("--identity", dest="identity_asset", help="saved identity id (see `vf assets identity`)")
        p.add_argument("--pose", dest="pose_asset", help="saved 3D pose id (see `vf assets pose`)")
        p.add_argument("--image", help="library image for refine / matte: KIND:ID[:ROLE], e.g. image:<id> or "
                                       "identity:<id>:view_back")
        if name == "session":
            p.add_argument("--resume", nargs="?", const="", help="resume reviewing REQ (default: latest)")
    for name in ("accept", "reject", "redo"):
        sub.add_parser(name).add_argument("--req")
    p = sub.add_parser("adjust"); p.add_argument("feedback"); p.add_argument("--req")
    p = sub.add_parser("revisit"); p.add_argument("seq", type=int); p.add_argument("--req")
    p = sub.add_parser("undo"); p.add_argument("--to", type=int, required=True); p.add_argument("--req")
    p = sub.add_parser("status"); p.add_argument("req", nargs="?")
    p = sub.add_parser("show"); p.add_argument("req", nargs="?"); p.add_argument("seq", nargs="?", type=int)
    sub.add_parser("list")
    p = sub.add_parser("assets"); p.add_argument("kind", nargs="?", default="identity", choices=("identity", "pose", "image"))
    p.add_argument("--delete", nargs=2, metavar=("KIND", "ID"))
    sub.add_parser("health")
    a = ap.parse_args(argv)
    OPEN = not a.no_open
    orc = Orchestrator() if a.cmd not in ("status", "show", "list", "health", "assets") else None
    try:
        if a.cmd in ("new", "session"):
            if a.cmd == "session" and a.resume is not None:
                return session(orc, _req(a.resume or None))
            if not a.category:
                ap.error("a category is required: " + " / ".join(config.CATEGORIES))
            print(f"agent engine: {orc.agent.engine}")
            src = None
            if a.image:
                kind, _, rest = a.image.partition(":")
                iid, _, role = rest.partition(":")
                src = {"kind": kind, "id": iid, "role": role or "image"}
            req = orc.create_category(a.category, a.prompt, a.ref, a.identity_asset, a.pose_asset, src)
            print(f"created {a.category} request {req.id}")
            orc.begin(req)
            return session(orc, req) if a.cmd == "session" else show_status(req)
        if a.cmd == "assets":
            from .assets import Assets
            if a.delete:
                print(f"deleted {Assets().delete(*a.delete)} file(s)")
                return
            for r in Assets().list(a.kind):
                src = r.get("source") or {}
                print(f"{r['id']}  {r['created_at'][:16]}  {r.get('pose_kind') or '':6} {(r.get('label') or '')[:50]}"
                      f"  (from {src.get('request_id')} #{src.get('seq')})")
            return
        if a.cmd in ("accept", "reject"):
            req = _req(a.req); orc.decide(req, a.cmd); return show_status(req)
        if a.cmd == "adjust":
            req = _req(a.req); orc.decide(req, "adjust", a.feedback); return show_status(req)
        if a.cmd == "redo":
            req = _req(a.req); orc.redo(req); return show_status(req)
        if a.cmd == "revisit":
            req = _req(a.req); orc.revisit(req, a.seq); return show_status(req)
        if a.cmd == "undo":
            req = _req(a.req); orc.undo(req, a.to); return show_status(req)
        if a.cmd == "status":
            return show_status(_req(a.req))
        if a.cmd == "show":
            req = _req(a.req)
            if a.seq is None:
                for e in req.logs():
                    show_entry(req, e, open_images=False)
            else:
                show_entry(req, req.log(a.seq))
                print(json.dumps(req.log(a.seq), indent=2, ensure_ascii=False))
            return
        if a.cmd == "list":
            for rid in Request.list_ids():
                s = Request(rid).summary
                if s.get("category"):   # old multi-step requests are hidden, as in the console
                    print(f"{rid}  {s['category']:<9} {s['status']:<16} {s['prompt'][:60]}")
            return
        if a.cmd == "health":
            print(json.dumps(client.health(), indent=1))
    except (ReviewError, FileNotFoundError, client.ServiceError) as e:
        sys.exit(f"error: {e}")


def main(argv=None):
    with client.session():   # every workstation call of this command goes to one workstation
        return _main(argv)


if __name__ == "__main__":
    main()
