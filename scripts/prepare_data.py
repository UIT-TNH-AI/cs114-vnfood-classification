"""Run on the Colab VM: copy the dataset zip from Drive to local disk, unzip, and build/reuse splits.csv.

Drive layout (account tientv.63.work@gmail.com):
    MyDrive/CS114-VNFood/data/raw/30VNFoods.zip   <- raw dataset (uploaded once)
    MyDrive/CS114-VNFood/data/splits.csv          <- fixed train/val/test split (created once, then reused)
    MyDrive/CS114-VNFood/data/class_counts.csv
    MyDrive/CS114-VNFood/runs/<run_name>/         <- checkpoints, logs, metrics
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_index  # noqa: E402

DRIVE = Path(os.environ.get("VNFOOD_DRIVE", "/content/drive/MyDrive/CS114-VNFood"))
ZIP = DRIVE / "data/raw/30VNFoods.zip"
LOCAL = Path("/content/data/30VNFoods")
SPLITS = DRIVE / "data/splits.csv"


def main():
    if not ZIP.exists():
        sys.exit(f"Missing {ZIP}. Is Drive mounted (colab drivemount) and the zip uploaded?")
    if not (LOCAL.exists() and any(LOCAL.iterdir())):
        t0 = time.time()
        LOCAL.mkdir(parents=True, exist_ok=True)
        tmp = Path("/content/30VNFoods.zip")
        print(f"copying {ZIP} -> {tmp}", flush=True)
        shutil.copy(ZIP, tmp)
        print("unzipping...", flush=True)
        subprocess.run(["unzip", "-q", "-o", str(tmp), "-d", str(LOCAL)], check=True)
        tmp.unlink()
        print(f"data ready in {time.time() - t0:.0f}s", flush=True)
    else:
        print(f"{LOCAL} already present, skip copy")

    if SPLITS.exists():
        import pandas as pd

        df = pd.read_csv(SPLITS)
        missing = sum(not (LOCAL / p).exists() for p in df.path.head(200))
        print(f"reusing {SPLITS} ({len(df)} rows, {missing}/200 sampled paths missing)")
    else:
        df = build_index(LOCAL)
        df["path"] = df["path"].map(lambda p: os.path.relpath(p, LOCAL))
        SPLITS.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(SPLITS, index=False)
        counts = df.pivot_table(index="label", columns="split", values="path", aggfunc="count", fill_value=0)
        counts.to_csv(DRIVE / "data/class_counts.csv")
        print(f"wrote {SPLITS}")
    print(df.split.value_counts().to_dict(), "classes:", df.label.nunique())


if __name__ == "__main__":
    main()
