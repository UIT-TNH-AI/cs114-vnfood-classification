"""Streamlit demo: nhận diện món ăn Việt Nam từ ảnh (30VNFoods).

Model được tải từ Hugging Face Hub (không commit file nặng vào git):
    HF_REPO  (mặc định: xem DEFAULT_REPO)   HF_FILE (mặc định: model.pt)
Có thể đặt trong .streamlit/secrets.toml hoặc biến môi trường.
Chạy local: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_transforms  # noqa: E402
from src.models import build_model  # noqa: E402

DEFAULT_REPO = "UIT-TNH-AI/cs114-vnfood-model"

VI_NAMES = {
    "Banh beo": "Bánh bèo", "Banh bot loc": "Bánh bột lọc", "Banh can": "Bánh căn", "Banh canh": "Bánh canh",
    "Banh chung": "Bánh chưng", "Banh cuon": "Bánh cuốn", "Banh duc": "Bánh đúc", "Banh gio": "Bánh giò",
    "Banh khot": "Bánh khọt", "Banh mi": "Bánh mì", "Banh pia": "Bánh pía", "Banh tet": "Bánh tét",
    "Banh trang nuong": "Bánh tráng nướng", "Banh xeo": "Bánh xèo", "Bun bo Hue": "Bún bò Huế",
    "Bun dau mam tom": "Bún đậu mắm tôm", "Bun mam": "Bún mắm", "Bun rieu": "Bún riêu",
    "Bun thit nuong": "Bún thịt nướng", "Ca kho to": "Cá kho tộ", "Canh chua": "Canh chua", "Cao lau": "Cao lầu",
    "Chao long": "Cháo lòng", "Com tam": "Cơm tấm", "Goi cuon": "Gỏi cuốn", "Hu tieu": "Hủ tiếu",
    "Mi quang": "Mì Quảng", "Nem chua": "Nem chua", "Pho": "Phở", "Xoi xeo": "Xôi xéo",
}


def _setting(key: str, default: str) -> str:
    try:
        return st.secrets.get(key, os.environ.get(key, default))
    except Exception:
        return os.environ.get(key, default)


@st.cache_resource(show_spinner="Đang tải mô hình...")
def load_model():
    local = _setting("MODEL_PATH", "")
    if not local:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(_setting("HF_REPO", DEFAULT_REPO), _setting("HF_FILE", "model.pt"))
    ck = torch.load(local, map_location="cpu", weights_only=False)
    model = build_model(ck["model"], len(ck["classes"]), pretrained=False)
    model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    model.eval()
    tf = build_transforms(ck["img_size"], ck["mean"], ck["std"], ck.get("interpolation", "bilinear"), train=False)
    return model, tf, ck


st.set_page_config(page_title="Nhận diện món ăn Việt", page_icon="🍜", layout="centered")
st.title("🍜 Nhận diện món ăn Việt Nam")
st.caption("Đồ án CS114 Máy học, UIT – Nhóm 19 · 30 món · bộ dữ liệu 30VNFoods")

model, tf, ck = load_model()
st.sidebar.markdown(f"**Mô hình:** `{ck['model']}`")
if ck.get("val_acc"):
    st.sidebar.markdown(f"**Val accuracy:** {ck['val_acc']:.2%}")
st.sidebar.markdown("**Các món nhận diện được:**\n" + "\n".join(f"- {VI_NAMES.get(c, c)}" for c in ck["classes"]))

src = st.radio("Nguồn ảnh", ["Tải ảnh lên", "Chụp bằng camera"], horizontal=True)
file = st.file_uploader("Chọn ảnh món ăn", type=["jpg", "jpeg", "png", "webp"]) if src == "Tải ảnh lên" else st.camera_input("Chụp món ăn")

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, use_container_width=True)
    with torch.inference_mode():
        probs = model(tf(img).unsqueeze(0)).softmax(1)[0]
    top = torch.topk(probs, 5)
    names = [VI_NAMES.get(ck["classes"][i], ck["classes"][i]) for i in top.indices.tolist()]
    best, conf = names[0], top.values[0].item()
    if conf >= 0.5:
        st.success(f"**{best}** ({conf:.1%})")
    else:
        st.warning(f"Có thể là **{best}** ({conf:.1%}), mô hình chưa chắc chắn.")
    st.bar_chart(pd.DataFrame({"Xác suất": top.values.tolist()}, index=names), horizontal=True)
