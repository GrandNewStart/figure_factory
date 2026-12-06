"""Smoke test for the /generate endpoint. Runs from any machine on the tailnet (stdlib only).

    python3 tools/smoke_generate.py [--url http://127.0.0.1:8000]  (default: $FF_API_URL) [--out workspace/_smoke]
"""
import argparse
import os
import base64
import json
import time
import urllib.request
from pathlib import Path


HEADERS = {"Content-Type": "application/json",   # FF_API_TOKEN: needed when the service sets one
           **({"Authorization": f"Bearer {os.environ['FF_API_TOKEN']}"} if os.environ.get("FF_API_TOKEN") else {})}


def call(url, path, payload=None, timeout=600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url + path, data=data, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("FF_API_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--out", default="workspace/_smoke")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print("health:", json.dumps(call(a.url, "/health"), indent=1))
    # prompt = ("Full-body photo of a young man with curly black hair, wearing a navy hoodie, grey cargo pants "
    #           "and white sneakers, standing with arms crossed, plain studio background")
    prompt = ("Full-body photo of a young anime girl with long black hair, wearing a see-through bikini set "
              "and bear-feet. Standing with arms crossed behind her back, plain studio background")
    cases = [
        ("t2i", {"prompt": prompt, "model": "turbo", "seed": 7}),
        ("t2i_rgba", {"prompt": prompt.replace(", plain studio background", ""), "model": "turbo", "seed": 7,
                      "rgba": True}),
    ]
    results = {}
    for name, payload in cases:
        t0 = time.time()
        r = call(a.url, "/generate", payload)
        p = out / f"{name}.png"
        p.write_bytes(base64.b64decode(r["image_png_b64"]))
        results[name] = r["meta"]
        print(f"{name}: {time.time() - t0:.1f}s round-trip -> {p}\n  meta: {json.dumps(r['meta'])}")

    # Edit with the first result as an identity reference: same person, new pose.
    ref = base64.b64encode((out / "t2i.png").read_bytes()).decode()
    t0 = time.time()
    r = call(a.url, "/generate", {
        # "prompt": "The same man from the reference image, now sitting cross-legged on the floor and waving "
        #           "with his right hand. Keep his face, hair and outfit identical.",
        "prompt": "The same girl from the reference image, now lying on the floor with legs wide open."
                          "Keep her face, hair and outfit identical.",
        "references": [ref], "model": "turbo", "seed": 7, "width": 1024, "height": 1024})
    (out / "edit_pose.png").write_bytes(base64.b64decode(r["image_png_b64"]))
    print(f"edit_pose: {time.time() - t0:.1f}s round-trip -> {out / 'edit_pose.png'}\n  meta: {json.dumps(r['meta'])}")
    print("models:", json.dumps(call(a.url, "/models"), indent=1))


if __name__ == "__main__":
    main()
