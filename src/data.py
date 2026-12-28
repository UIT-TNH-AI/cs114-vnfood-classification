"""Dataset indexing, splits and transforms for 30VNFoods."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validate": "val", "validation": "val",
    "test": "test", "testing": "test",
}


def _find_split_dirs(root: Path) -> dict[str, Path]:
    """Find train/val/test folders (case-insensitive) anywhere up to 3 levels below root."""
    found: dict[str, Path] = {}
    for dirpath, dirnames, _ in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        if depth > 3:
            dirnames[:] = []
            continue
        for d in dirnames:
            key = SPLIT_ALIASES.get(d.lower())
            if key and key not in found:
                found[key] = Path(dirpath) / d
    return found


def _scan_class_folders(split_dir: Path) -> list[tuple[str, str]]:
    rows = []
    for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        for f in cls_dir.rglob("*"):
            if f.suffix.lower() in IMG_EXTS:
                rows.append((str(f), cls_dir.name))
    return rows


def build_index(root: str | Path, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42) -> pd.DataFrame:
    """Return DataFrame[path, label, split]. Uses the dataset's own split if present, else stratified split."""
    root = Path(root)
    split_dirs = _find_split_dirs(root)
    if "train" in split_dirs and "test" in split_dirs:
        frames = []
        for split, d in split_dirs.items():
            df = pd.DataFrame(_scan_class_folders(d), columns=["path", "label"])
            df["split"] = split
            frames.append(df)
        df = pd.concat(frames, ignore_index=True)
        if "val" not in split_dirs:  # carve val out of train
            df = _carve(df, "train", "val", val_frac, seed)
        return df

    # No split folders: assume root/<class>/* and split ourselves
    df = pd.DataFrame(_scan_class_folders(root), columns=["path", "label"])
    df["split"] = "train"
    df = _carve(df, "train", "test", test_frac, seed)
    df = _carve(df, "train", "val", val_frac / (1 - test_frac), seed)
    return df


def _carve(df: pd.DataFrame, src: str, dst: str, frac: float, seed: int) -> pd.DataFrame:
    from sklearn.model_selection import train_test_split

    pool = df[df.split == src]
    _, take = train_test_split(pool.index, test_size=frac, stratify=pool.label, random_state=seed)
    df.loc[take, "split"] = dst
    return df


class FoodDataset(Dataset):
    def __init__(self, df: pd.DataFrame, classes: list[str], transform=None):
        self.paths = df["path"].tolist()
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.targets = [self.class_to_idx[l] for l in df["label"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.targets[i]


_INTERP = {"bilinear": T.InterpolationMode.BILINEAR, "bicubic": T.InterpolationMode.BICUBIC}


def build_transforms(img_size: int, mean, std, interpolation: str = "bilinear", train: bool = True, aug: str = "trivial"):
    interp = _INTERP.get(interpolation, T.InterpolationMode.BILINEAR)
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    if not train:
        return T.Compose([T.Resize(int(img_size / 0.875), interpolation=interp), T.CenterCrop(img_size), *norm])
    ops = [T.RandomResizedCrop(img_size, scale=(0.5, 1.0), interpolation=interp), T.RandomHorizontalFlip()]
    if aug == "trivial":
        ops.append(T.TrivialAugmentWide(interpolation=interp))
    elif aug == "light":
        ops.append(T.ColorJitter(0.2, 0.2, 0.2))
    ops += norm
    if aug in ("trivial", "light"):
        ops.append(T.RandomErasing(p=0.25))
    return T.Compose(ops)
