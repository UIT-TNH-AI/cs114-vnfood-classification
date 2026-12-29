"""Inference and benchmarks for the three 30VNFoods checkpoints."""
from __future__ import annotations

import gc
import os
import sys
import time
import urllib.request
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CACHE_DIR = Path(os.environ.get("VNFOOD_CACHE_DIR", "/tmp/vnfood_models"))

MODELS = {
    "effnetv2s": {
        "short": "EfficientNetV2-S",
        "file": "effnetv2s.pt",
        "gdrive_id": "1qITXZkrfic2ftwpxVISfi93eD_WGXOeo",
        "type": "CNN học chuyển giao",
        "params": "20,2M",
        "img_size": 288,
        "test_acc": 0.9302,
        "top5_acc": 0.9855,
        "macro_f1": 0.9308,
    },
    "vit_b16": {
        "short": "ViT-B/16",
        "file": "vit_b16.pt",
        "gdrive_id": "1KpPaB1oKE9Yz7xmFDZKXUJkREuy1wQAc",
        "type": "Vision Transformer học chuyển giao",
        "params": "85,8M",
        "img_size": 224,
        "test_acc": 0.9214,
        "top5_acc": 0.9873,
        "macro_f1": 0.9218,
    },
    "cnn_scratch_long": {
        "short": "CNN tự thiết kế",
        "file": "cnn_scratch_long.pt",
        "gdrive_id": "1tmEf6Nywtw9ulLg_uBZm_zEyhv9m9ZyJ",
        "type": "CNN 5 khối train từ đầu",
        "params": "4,7M",
        "img_size": 224,
        "test_acc": 0.8567,
        "top5_acc": 0.9698,
        "macro_f1": 0.8538,
    },
}

VI_NAMES = {
    "Banh beo": "Bánh bèo", "Banh bot loc": "Bánh bột lọc", "Banh can": "Bánh căn",
    "Banh canh": "Bánh canh", "Banh chung": "Bánh chưng", "Banh cuon": "Bánh cuốn",
    "Banh duc": "Bánh đúc", "Banh gio": "Bánh giò", "Banh khot": "Bánh khọt",
    "Banh mi": "Bánh mì", "Banh pia": "Bánh pía", "Banh tet": "Bánh tét",
    "Banh trang nuong": "Bánh tráng nướng", "Banh xeo": "Bánh xèo", "Bun bo Hue": "Bún bò Huế",
    "Bun dau mam tom": "Bún đậu mắm tôm", "Bun mam": "Bún mắm", "Bun rieu": "Bún riêu",
    "Bun thit nuong": "Bún thịt nướng", "Ca kho to": "Cá kho tộ", "Canh chua": "Canh chua",
    "Cao lau": "Cao lầu", "Chao long": "Cháo lòng", "Com tam": "Cơm tấm",
    "Goi cuon": "Gỏi cuốn", "Hu tieu": "Hủ tiếu", "Mi quang": "Mì Quảng",
    "Nem chua": "Nem chua", "Pho": "Phở", "Xoi xeo": "Xôi xéo",
}

BENCHMARK_ROWS = [
    {"Mô hình": "EfficientNetV2-S (20 ep)", "Loại": "CNN học chuyển giao", "Tham số": "20,2M", "Test acc (%)": 93.02, "Top-5 (%)": 98.55, "Macro F1": 0.931},
    {"Mô hình": "EfficientNetV2-S (40 ep)", "Loại": "CNN học chuyển giao", "Tham số": "20,2M", "Test acc (%)": 92.88, "Top-5 (%)": 98.37, "Macro F1": 0.929},
    {"Mô hình": "ViT-B/16 (15 ep)", "Loại": "Vision Transformer", "Tham số": "85,8M", "Test acc (%)": 92.14, "Top-5 (%)": 98.73, "Macro F1": 0.922},
    {"Mô hình": "ViT-B/16 (30 ep)", "Loại": "Vision Transformer", "Tham số": "85,8M", "Test acc (%)": 91.65, "Top-5 (%)": 98.15, "Macro F1": 0.917},
    {"Mô hình": "CNN tự thiết kế (150 ep)", "Loại": "CNN train từ đầu", "Tham số": "4,7M", "Test acc (%)": 85.67, "Top-5 (%)": 96.98, "Macro F1": 0.854},
    {"Mô hình": "CNN tự thiết kế (60 ep)", "Loại": "CNN train từ đầu", "Tham số": "4,7M", "Test acc (%)": 83.15, "Top-5 (%)": 96.65, "Macro F1": 0.829},
]


def _setting(key: str, default: str) -> str:
    try:
        return str(st.secrets.get(key, os.environ.get(key, default)))
    except Exception:
        return os.environ.get(key, default)


def ensure_checkpoint(key: str) -> Path:
    """Return local cached path to fp16 checkpoint, downloading once from Google Drive (or custom base URL)."""
    info = MODELS[key]
    filename = info["file"]
    local_dir = _setting("MODEL_DIR", "")
    if local_dir:
        candidate = Path(local_dir) / filename
        if candidate.exists():
            return candidate

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = CACHE_DIR / filename
    if dst.exists() and dst.stat().st_size > 1_000_000:
        return dst

    custom_base = _setting("MODEL_BASE_URL", "").strip()
    if custom_base:
        url = f"{custom_base.rstrip('/')}/{filename}"
    else:
        url = f"https://drive.usercontent.google.com/download?id={info['gdrive_id']}&export=download&confirm=t"

    from uuid import uuid4
    tmp = dst.with_suffix(f".{uuid4().hex}.part")
    req = urllib.request.Request(url, headers={"User-Agent": "cs114-vnfood-streamlit/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    with open(tmp, "rb") as f:
        magic = f.read(4)
    if magic != b"PK\x03\x04":
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"File tải về cho {filename} không phải checkpoint PyTorch hợp lệ (có thể link bị giới hạn).")
    tmp.replace(dst)
    return dst


def _build_from_disk(key: str):
    import torch
    from src.data import build_transforms
    from src.models import build_model

    path = ensure_checkpoint(key)
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = build_model(ck["model"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    tf = build_transforms(
        ck["img_size"], ck["mean"], ck["std"], ck.get("interpolation", "bilinear"), train=False
    )
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    del ck
    return model, tf, meta


@st.cache_resource(max_entries=1, show_spinner="Đang tải mô hình...")
def load_cached_model(key: str):
    """Keep at most 1 model in RAM at a time."""
    return _build_from_disk(key)


def predict_image(model, tf, classes: list[str], img: Image.Image, tta: bool = False) -> tuple[list[tuple[str, float]], float]:
    import torch

    t0 = time.perf_counter()
    x = tf(img).unsqueeze(0)
    with torch.inference_mode():
        probs = model(x).softmax(1)[0]
        if tta:
            probs_flip = model(torch.flip(x, dims=[-1])).softmax(1)[0]
            probs = 0.5 * (probs + probs_flip)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    top = torch.topk(probs, 5)
    top5 = [(VI_NAMES.get(classes[i], classes[i]), float(v)) for i, v in zip(top.indices.tolist(), top.values.tolist())]
    return top5, elapsed_ms


def run_all_models(img: Image.Image, tta: bool = False) -> dict[str, dict]:
    """Run all 3 models sequentially and free RAM after each one."""
    load_cached_model.clear()
    gc.collect()
    results = {}
    progress = st.progress(0.0, text="Đang chạy lần lượt 3 mô hình...")
    keys = list(MODELS.keys())
    for idx, key in enumerate(keys):
        progress.progress(idx / len(keys), text=f"Đang chạy {MODELS[key]['short']} ({idx + 1}/{len(keys)})...")
        model, tf, meta = _build_from_disk(key)
        top5, ms = predict_image(model, tf, meta["classes"], img, tta=tta)
        results[key] = {"top5": top5, "ms": ms}
        del model, tf
        gc.collect()
    progress.empty()
    return results
