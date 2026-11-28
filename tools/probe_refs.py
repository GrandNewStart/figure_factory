"""Measure VRAM / speed vs. reference count, reference resolution and VRAM mode, through the real
engine (services/stages/generate.py). Results feed the estimator coefficients in common/config.py.

Stop the API first (it holds the GPU):  systemctl --user stop vf-api
Run:  .venv/bin/python -m tools.probe_refs [--quick]
Out:  logs/probe_refs.jsonl (one line per run), logs/probe_refs/*.png
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402
from services.stages import generate as g  # noqa: E402

OUT = config.LOGS_DIR / "probe_refs"
JSONL = config.LOGS_DIR / "probe_refs.jsonl"
REF_DIR = config.LOGS_DIR / "probe"  # images produced by earlier probes / smoke tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small grid for a sanity check")
    ap.add_argument("--sizes", action="store_true", help="calibrate larger output sizes (0/1 refs)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    refs_all = [Image.open(p).convert("RGB") for p in sorted(REF_DIR.glob("*.png"))][:5]
    assert len(refs_all) >= 5, f"need 5 reference images in {REF_DIR}"

    grid = []
    if a.quick:
        grid = [(0, 768, "standard"), (1, 768, "standard"), (1, 768, "no_kv_cache")]
    else:
        grid.append((0, 768, "standard"))
        for n in (1, 3, 5):
            for res in (512, 768, 1024):
                for mode in ("standard", "no_kv_cache"):
                    grid.append((n, res, mode))
    if a.sizes:  # output-size calibration only
        grid = [(0, 768, "standard"), (1, 768, "standard")]
    out_sizes = [(1024, 1024)] if not a.sizes else [(1536, 1536), (2048, 2048), (1024, 1536)]

    engine = g._load("turbo")
    prompt = ("The same person from the reference images, full body, now jumping with both arms raised, "
              "plain light-grey studio background")
    with JSONL.open("a") as f:
        for out_wh in out_sizes:
            for n, res, mode in grid:
                rec = {"n_refs": n, "ref_res": res, "mode": mode, "out": out_wh, "ts": time.time()}
                plan = engine.plan(refs_all[:n], *out_wh, res, mode)
                rec["estimate"] = plan["estimates"][mode]
                try:
                    img, meta = engine.generate(prompt=prompt if n else "A person jumping with both arms raised, "
                                                "full body, plain light-grey studio background",
                                                negative_prompt=None, references=refs_all[:n], width=out_wh[0],
                                                height=out_wh[1], steps=8, seed=1, true_cfg_scale=1.0, rgba=False,
                                                ref_resolution=res, mode=mode)
                    img.save(OUT / f"n{n}_r{res}_{mode}_{out_wh[0]}.png")
                    rec.update(ok=True, meta={k: v for k, v in meta.items() if k != "prompt_sent"})
                except torch.OutOfMemoryError:
                    rec.update(ok=False, error="OOM")
                    torch.cuda.empty_cache()
                except Exception as e:
                    rec.update(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2000:])
                f.write(json.dumps(rec) + "\n")
                f.flush()
                m = rec.get("meta", {})
                print(f"n={n} res={res} mode={mode:18s} out={out_wh[0]} -> "
                      + (f"peak enc/den/dec {m['vram_peak_encode_gb']}/{m['vram_peak_denoise_gb']}/"
                         f"{m['vram_peak_decode_gb']} GB (est {rec['estimate']['peak_gb']}) "
                         f"t={m['gpu_seconds']}s [enc {m['encode_seconds']} den {m['denoise_seconds']} "
                         f"dec {m['decode_seconds']}]" if rec["ok"] else f"FAILED {rec['error']}"), flush=True)
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
