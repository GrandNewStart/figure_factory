"""Smoke test for the automatic VRAM policy of /generate (stdlib only).

Checks, through the REST API:
  1. 1 reference  @768  -> auto picks `standard` (KV cache on, fastest)
  2. 5 references @768  -> auto picks `no_kv_cache` (KV cache would not fit)
  3. 10 references @1536 -> refused with HTTP 413 and a suggested max ref_resolution
Every success reports estimated vs measured peak VRAM.

    python3 tools/smoke_vram.py [--url http://127.0.0.1:8000]  (default: $FF_API_URL) [--refs workspace/_smoke]
"""
import argparse
import os
import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


HEADERS = {"Content-Type": "application/json",   # FF_API_TOKEN: needed when the service sets one
           **({"Authorization": f"Bearer {os.environ['FF_API_TOKEN']}"} if os.environ.get("FF_API_TOKEN") else {})}


def post(url, payload, timeout=900):
    req = urllib.request.Request(url + "/generate", data=json.dumps(payload).encode(),
                                 headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("FF_API_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--refs", default="workspace/_smoke", help="folder with reference PNGs")
    a = ap.parse_args()
    imgs = sorted(p for p in Path(a.refs).glob("*.png") if "strip" not in p.name)
    assert imgs, f"no PNGs in {a.refs} (run tools/smoke_generate.py first)"
    refs = [base64.b64encode(p.read_bytes()).decode() for p in imgs]
    pick = lambda n: [refs[i % len(refs)] for i in range(n)]
    prompt = "The same person from the reference images, full body, waving, plain studio background"

    cases = [
        ("1 ref @768", {"references": pick(1), "ref_resolution": 768}, 200, "standard"),
        ("5 refs @768", {"references": pick(5), "ref_resolution": 768}, 200, "no_kv_cache"),
        ("10 refs @1536", {"references": pick(10), "ref_resolution": 1536}, 413, None),
    ]
    ok = True
    for name, extra, want_status, want_mode in cases:
        t0 = time.time()
        status, body = post(a.url, {"prompt": prompt, "model": "turbo", "seed": 3,
                                    "width": 1024, "height": 1024, **extra})
        dt = time.time() - t0
        if status == 200:
            m = body["meta"]
            line = (f"mode={m['vram_mode']} est={m['vram_estimate']['peak_gb']}GB "
                    f"measured={m['vram_peak_gb']}GB (enc/den/dec {m['vram_peak_encode_gb']}/"
                    f"{m['vram_peak_denoise_gb']}/{m['vram_peak_decode_gb']}) gpu={m['gpu_seconds']}s")
            passed = status == want_status and m["vram_mode"] == want_mode
        else:
            d = body.get("detail", body)
            line = f"HTTP {status}: {d.get('error') if isinstance(d, dict) else d}"
            passed = status == want_status
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name:14s} {dt:6.1f}s  {line}")
    print("ALL PASS" if ok else "SOME FAILED")


if __name__ == "__main__":
    main()
