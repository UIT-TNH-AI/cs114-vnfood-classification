"""EDA + exact/near-duplicate & data-leakage audit for 30VNFoods.

Runs on the Colab VM against the unzipped dataset and splits.csv, writes:
  MyDrive/CS114-VNFood/eda/eda_summary.json       dataset stats, imbalance, leakage counts
  MyDrive/CS114-VNFood/eda/duplicates.csv         all exact (MD5) & near-duplicate (dHash <= 3) pairs
  MyDrive/CS114-VNFood/eda/class_distribution.png bar chart of class counts across splits
  MyDrive/CS114-VNFood/eda/image_sizes.png        image resolution & aspect-ratio distributions
  MyDrive/CS114-VNFood/data/splits_clean.csv      leak-free split (drops corrupt + train duplicates/leaks; test kept intact)

Usage:
  python scripts/eda_and_dedup.py --data-root /content/data/30VNFoods --splits /content/drive/MyDrive/CS114-VNFood/data/splits.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

DRIVE = Path(os.environ.get("VNFOOD_DRIVE", "/content/drive/MyDrive/CS114-VNFood"))


def _dhash64(img: Image.Image) -> int:
    """Compute a 64-bit horizontal difference hash (9x8 grayscale thumbnail)."""
    small = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    diff = small[:, 1:] > small[:, :-1]
    bits = diff.reshape(-1)
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def _inspect_one(args: tuple[int, str, str]) -> dict:
    idx, full_path, rel_path = args
    rec = {"idx": idx, "path": rel_path, "ok": False, "width": 0, "height": 0, "mode": "", "bytes": 0, "md5": "", "dhash": -1, "error": ""}
    try:
        raw = Path(full_path).read_bytes()
        rec["bytes"] = len(raw)
        rec["md5"] = hashlib.md5(raw).hexdigest()
        with Image.open(full_path) as im:
            rec["mode"] = im.mode
            im_t = ImageOps.exif_transpose(im)
            rec["width"], rec["height"] = im_t.size
            rec["dhash"] = _dhash64(im_t)
            rec["ok"] = True
    except Exception as e:
        rec["error"] = str(e)
    return rec


def _find_near_dups(hashes: list[int], max_hamming: int = 3) -> list[tuple[int, int, int]]:
    """Find all pairs (i < j) with Hamming distance <= max_hamming via 4-band 16-bit pigeonhole indexing."""
    assert 0 <= max_hamming <= 3, "4-band index guarantees 100% recall for max_hamming <= 3"
    buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(4)]
    shifts = (0, 16, 32, 48)
    for i, h in enumerate(hashes):
        if h < 0:
            continue
        hi = int(h)
        for b, sh in enumerate(shifts):
            buckets[b][(hi >> sh) & 0xFFFF].append(i)

    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[int, int, int]] = []
    for b in range(4):
        for idxs in buckets[b].values():
            if len(idxs) < 2:
                continue
            for p in range(len(idxs)):
                i = idxs[p]
                hi = int(hashes[i])
                for q in range(p + 1, len(idxs)):
                    j = idxs[q]
                    key = (i, j) if i < j else (j, i)
                    if key in seen:
                        continue
                    dist = (hi ^ int(hashes[j])).bit_count()
                    if dist <= max_hamming:
                        seen.add(key)
                        pairs.append((key[0], key[1], dist))
    return pairs


def _plot_eda(df: pd.DataFrame, eda_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Class distribution across splits
    counts = df.pivot_table(index="label", columns="split", values="path", aggfunc="count", fill_value=0)
    cols = [c for c in ("train", "val", "test") if c in counts.columns]
    counts = counts[cols].assign(total=lambda x: x.sum(1)).sort_values("total", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 9))
    left = np.zeros(len(counts))
    colors = {"train": "#2b6cb0", "val": "#ed8936", "test": "#38a169"}
    for c in cols:
        ax.barh(counts.index, counts[c], left=left, label=c, color=colors.get(c))
        left += counts[c].to_numpy()
    ax.set_xlabel("Số lượng ảnh")
    ax.set_title("Phân bố số ảnh theo 30 món ăn (30VNFoods)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(eda_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Image resolution & aspect ratio
    ok = df[df["ok"]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].scatter(ok["width"].clip(upper=2000), ok["height"].clip(upper=2000), s=2, alpha=0.25)
    ax[0].set_xlabel("Width (px, clipped at 2000)")
    ax[0].set_ylabel("Height (px, clipped at 2000)")
    ax[0].set_title("Phân bố kích thước ảnh gốc")
    ar = (ok["width"] / ok["height"].clip(lower=1)).clip(0.3, 3.0)
    ax[1].hist(ar, bins=40, color="#2b6cb0", alpha=0.85)
    ax[1].axvline(1.0, color="#e53e3e", linestyle="--", label="1:1")
    ax[1].set_xlabel("Tỉ lệ khung hình (W / H)")
    ax[1].set_ylabel("Số ảnh")
    ax[1].set_title("Phân bố tỉ lệ khung hình")
    ax[1].legend()
    plt.tight_layout()
    fig.savefig(eda_dir / "image_sizes.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/content/data/30VNFoods")
    ap.add_argument("--splits", default=f"{DRIVE}/data/splits.csv")
    ap.add_argument("--out-splits", default=f"{DRIVE}/data/splits_clean.csv")
    ap.add_argument("--eda-dir", default=f"{DRIVE}/eda")
    ap.add_argument("--max-hamming", type=int, default=3)
    args = ap.parse_args()

    eda_dir = Path(args.eda_dir)
    eda_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.splits)
    root = Path(args.data_root)
    jobs = [(i, str(root / p if not os.path.isabs(p) else p), p) for i, p in enumerate(df["path"])]

    print(f"Scanning {len(jobs)} images for EDA & duplicates...", flush=True)
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
        records = list(ex.map(_inspect_one, jobs, chunksize=64))
    meta = pd.DataFrame(records).set_index("idx")
    full = df.join(meta.drop(columns=["path"]))

    # Find exact MD5 duplicates & near-duplicate dHash pairs
    md5_groups = defaultdict(list)
    for idx, h in enumerate(full["md5"]):
        if h:
            md5_groups[h].append(idx)

    dup_rows = []
    exact_pairs: set[tuple[int, int]] = set()
    for h, idxs in md5_groups.items():
        if len(idxs) < 2:
            continue
        for p in range(len(idxs)):
            for q in range(p + 1, len(idxs)):
                i, j = idxs[p], idxs[q]
                exact_pairs.add((i, j))
                dup_rows.append({
                    "kind": "exact_md5", "hamming": 0,
                    "idx1": i, "split1": full.at[i, "split"], "label1": full.at[i, "label"], "path1": full.at[i, "path"],
                    "idx2": j, "split2": full.at[j, "split"], "label2": full.at[j, "label"], "path2": full.at[j, "path"],
                    "cross_split": full.at[i, "split"] != full.at[j, "split"],
                    "cross_label": full.at[i, "label"] != full.at[j, "label"],
                })

    near_pairs = _find_near_dups(full["dhash"].tolist(), max_hamming=args.max_hamming)
    for i, j, dist in near_pairs:
        if (i, j) in exact_pairs:
            continue
        dup_rows.append({
            "kind": "near_dhash", "hamming": dist,
            "idx1": i, "split1": full.at[i, "split"], "label1": full.at[i, "label"], "path1": full.at[i, "path"],
            "idx2": j, "split2": full.at[j, "split"], "label2": full.at[j, "label"], "path2": full.at[j, "path"],
            "cross_split": full.at[i, "split"] != full.at[j, "split"],
            "cross_label": full.at[i, "label"] != full.at[j, "label"],
        })

    dups = pd.DataFrame(dup_rows)
    dups.to_csv(eda_dir / "duplicates.csv", index=False)

    # Cleaning policy: keep test intact; drop corrupt images, train<->(val/test) leaks from train,
    # val<->test exact/near leaks from val, and intra-train exact duplicates (keep first).
    drop_idx: set[int] = set(full.index[~full["ok"]].tolist())
    leak_train_drop, leak_val_drop, intra_train_drop = 0, 0, 0
    for r in dup_rows:
        s1, s2 = r["split1"], r["split2"]
        i, j = r["idx1"], r["idx2"]
        if {s1, s2} == {"train", "test"} or {s1, s2} == {"train", "val"}:
            t_idx = i if s1 == "train" else j
            if t_idx not in drop_idx:
                drop_idx.add(t_idx)
                leak_train_drop += 1
        elif {s1, s2} == {"val", "test"}:
            v_idx = i if s1 == "val" else j
            if v_idx not in drop_idx:
                drop_idx.add(v_idx)
                leak_val_drop += 1
        elif s1 == "train" and s2 == "train":
            # Drop second copy for exact duplicates (or same-label near duplicates)
            if r["kind"] == "exact_md5" or not r["cross_label"]:
                if j not in drop_idx:
                    drop_idx.add(j)
                    intra_train_drop += 1

    clean_df = df.drop(index=sorted(drop_idx)).reset_index(drop=True)
    Path(args.out_splits).parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(args.out_splits, index=False)

    train_counts = df[df["split"] == "train"]["label"].value_counts()
    ok = full[full["ok"]]
    summary = {
        "total_images": int(len(df)),
        "corrupt_images": int((~full["ok"]).sum()),
        "classes": int(df["label"].nunique()),
        "original_splits": {k: int(v) for k, v in df["split"].value_counts().items()},
        "clean_splits": {k: int(v) for k, v in clean_df["split"].value_counts().items()},
        "imbalance": {
            "max_train_class": str(train_counts.index[0]), "max_train_count": int(train_counts.iloc[0]),
            "min_train_class": str(train_counts.index[-1]), "min_train_count": int(train_counts.iloc[-1]),
            "max_to_min_ratio": round(float(train_counts.iloc[0] / train_counts.iloc[-1]), 2),
        },
        "color_modes": {str(k): int(v) for k, v in ok["mode"].value_counts().items()},
        "resolution": {
            "width_median": int(ok["width"].median()), "height_median": int(ok["height"].median()),
            "width_min": int(ok["width"].min()), "width_max": int(ok["width"].max()),
            "height_min": int(ok["height"].min()), "height_max": int(ok["height"].max()),
        },
        "duplicates": {
            "exact_md5_pairs": int(len(exact_pairs)),
            "near_dhash_pairs": int(len(dup_rows) - len(exact_pairs)),
            "cross_split_pairs": int(sum(1 for r in dup_rows if r["cross_split"])),
            "cross_label_pairs": int(sum(1 for r in dup_rows if r["cross_label"])),
            "dropped_total": int(len(drop_idx)),
            "dropped_train_leak": int(leak_train_drop),
            "dropped_val_leak": int(leak_val_drop),
            "dropped_intra_train_dup": int(intra_train_drop),
        },
    }
    (eda_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    _plot_eda(full, eda_dir)
    print("EDA_SUMMARY", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
