"""Run on the Colab VM: make a downsized local copy (short side 384) so 2-vCPU runtimes are not bottlenecked
by JPEG decoding. Keeps the same relative paths, so data/splits.csv stays valid.

    python scripts/resize_cache.py --src /content/data/30VNFoods --dst /content/data/30VNFoods_r384
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _one(args):
    src, dst, short = args
    if dst.exists():
        return 0
    try:
        img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        w, h = img.size
        s = short / min(w, h)
        if s < 1:
            img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst.with_suffix(dst.suffix if dst.suffix.lower() in {".jpg", ".jpeg"} else dst.suffix), quality=93)
        return 1
    except Exception as e:  # corrupt image: copy nothing, report
        print("skip", src, e, flush=True)
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/content/data/30VNFoods")
    ap.add_argument("--dst", default="/content/data/30VNFoods_r384")
    ap.add_argument("--short", type=int, default=384)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    jobs = [(p, dst / p.relative_to(src), a.short) for p in src.rglob("*") if p.suffix.lower() in EXTS]
    print(f"{len(jobs)} images -> {dst}", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        for i, r in enumerate(ex.map(_one, jobs, chunksize=64)):
            done += r
            if (i + 1) % 5000 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    print(f"resized {done} new images", flush=True)


if __name__ == "__main__":
    main()
