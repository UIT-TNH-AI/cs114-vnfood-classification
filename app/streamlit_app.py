"""Streamlit demo: nhận diện món ăn Việt Nam từ ảnh (30VNFoods) với đầy đủ 3 mô hình.

Hỗ trợ chọn từng mô hình (EfficientNetV2-S, ViT-B/16, CNN tự thiết kế) hoặc so sánh cả 3
mô hình trên cùng một ảnh. Trọng số nhẹ (fp16) được tải tự động từ Google Drive công khai
(không commit file nặng vào git) và cache trên đĩa để tiết kiệm RAM trên Streamlit Cloud.

Chạy local: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import gc
import os
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_transforms  # noqa: E402
from src.models import build_model  # noqa: E402

CACHE_DIR = Path(os.environ.get("VNFOOD_CACHE_DIR", "/tmp/vnfood_models"))

MODELS = {
    "effnetv2s": {
        "label": "EfficientNetV2-S (Học chuyển giao CNN · 93,02%)",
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
        "label": "ViT-B/16 (Vision Transformer · 92,14%)",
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
        "label": "CNN tự thiết kế (Train từ đầu 150 ep · 85,67%)",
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

    tmp = dst.with_suffix(".pt.part")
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
    path = ensure_checkpoint(key)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["model"], len(ck["classes"]), pretrained=False)
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}
    model.load_state_dict(state)
    model.eval()
    tf = build_transforms(
        ck["img_size"], ck["mean"], ck["std"], ck.get("interpolation", "bilinear"), train=False
    )
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    del ck, state
    return model, tf, meta


@st.cache_resource(max_entries=1, show_spinner="Đang tải mô hình...")
def load_cached_model(key: str):
    """Keep at most 1 model in RAM at a time so Streamlit Community Cloud (1 GB RAM) never OOMs."""
    return _build_from_disk(key)


def predict_image(model, tf, classes: list[str], img: Image.Image, tta: bool = False) -> tuple[list[tuple[str, float]], float]:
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
        results[key] = {"top5": top5, "ms": ms, "meta": meta}
        del model, tf
        gc.collect()
    progress.empty()
    return results


st.set_page_config(page_title="Nhận diện món ăn Việt · CS114", page_icon="🍜", layout="wide")
st.title("🍜 Nhận diện 30 món ăn Việt Nam")
st.caption("Đồ án CS114 Máy học (UIT) · Nhóm 19 · Bộ dữ liệu 30VNFoods · So sánh CNN tự thiết kế, EfficientNetV2-S và ViT-B/16")

with st.sidebar:
    st.header("Cấu hình dự đoán")
    mode = st.radio(
        "Chế độ chạy",
        ["So sánh cả 3 mô hình", "Chọn 1 mô hình"],
        index=0,
        help="Chế độ so sánh chạy tuần tự cả 3 mô hình trên cùng 1 ảnh và tự giải phóng RAM sau mỗi mô hình.",
    )
    selected_key = "effnetv2s"
    if mode == "Chọn 1 mô hình":
        selected_key = st.selectbox(
            "Mô hình",
            options=list(MODELS.keys()),
            format_func=lambda k: MODELS[k]["label"],
        )
    use_tta = st.checkbox(
        "Bật TTA (ảnh gốc + lật ngang)",
        value=False,
        help="Trung bình dự đoán của ảnh gốc và ảnh lật ngang để ổn định hơn (tốn gấp đôi thời gian suy luận).",
    )
    st.divider()
    st.markdown("**Thông tin 3 mô hình trong demo:**")
    for info in MODELS.values():
        st.markdown(f"- **{info['short']}**: {info['test_acc']:.2%} test · {info['params']} · ảnh {info['img_size']}px")

tab_demo, tab_bench = st.tabs(["🍜 Nhận diện & So sánh", "📊 Kết quả thực nghiệm & 30 món"])

with tab_demo:
    col_in, col_out = st.columns([1, 1.4], gap="large")
    with col_in:
        src = st.radio("Nguồn ảnh", ["Tải ảnh lên", "Chụp bằng camera"], horizontal=True)
        uploaded = (
            st.file_uploader("Chọn ảnh món ăn Việt Nam", type=["jpg", "jpeg", "png", "webp"])
            if src == "Tải ảnh lên"
            else st.camera_input("Chụp ảnh món ăn")
        )
        img = None
        if uploaded is not None:
            img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
            st.image(img, caption=f"Ảnh đầu vào ({img.width}×{img.height}px)", use_container_width=True)
        else:
            st.info("Tải lên ảnh một trong 30 món ăn Việt (ví dụ: Phở, Bánh mì, Bún bò Huế, Cơm tấm, Bánh xèo...) để xem dự đoán.")

    with col_out:
        if img is not None:
            if mode == "Chọn 1 mô hình":
                try:
                    model, tf, meta = load_cached_model(selected_key)
                except Exception as e:
                    st.error(f"Không tải được mô hình `{selected_key}`: {e}")
                    st.stop()
                top5, ms = predict_image(model, tf, meta["classes"], img, tta=use_tta)
                best_name, best_conf = top5[0]
                info = MODELS[selected_key]

                m1, m2, m3 = st.columns(3)
                m1.metric("Dự đoán", best_name)
                m2.metric("Độ tự tin", f"{best_conf:.1%}")
                m3.metric("Thời gian (CPU)", f"{ms:.0f} ms")

                if best_conf >= 0.5:
                    st.success(f"**{info['short']}** dự đoán: **{best_name}** ({best_conf:.1%})")
                else:
                    st.warning(f"**{info['short']}** dự đoán: **{best_name}** ({best_conf:.1%}) — độ tự tin chưa cao.")

                st.subheader("Top 5 khả năng cao nhất")
                chart_df = pd.DataFrame(
                    {"Xác suất (%)": [round(p * 100, 2) for _, p in top5]},
                    index=[n for n, _ in top5],
                )
                st.bar_chart(chart_df, horizontal=True)
            else:
                try:
                    results = run_all_models(img, tta=use_tta)
                except Exception as e:
                    st.error(f"Lỗi khi tải hoặc chạy mô hình: {e}")
                    st.stop()

                top1_names = [results[k]["top5"][0][0] for k in MODELS]
                if len(set(top1_names)) == 1:
                    st.success(f"Cả 3 mô hình đều đồng thuận: **{top1_names[0]}**")
                else:
                    st.warning(
                        f"Các mô hình có khác biệt: EfficientNetV2-S chọn **{results['effnetv2s']['top5'][0][0]}**, "
                        f"ViT-B/16 chọn **{results['vit_b16']['top5'][0][0]}**, "
                        f"CNN tự thiết kế chọn **{results['cnn_scratch_long']['top5'][0][0]}**."
                    )

                summary_rows = []
                for k, info in MODELS.items():
                    best_name, best_conf = results[k]["top5"][0]
                    summary_rows.append({
                        "Mô hình": info["short"],
                        "Dự đoán Top-1": best_name,
                        "Độ tự tin": f"{best_conf:.1%}",
                        "Thời gian CPU": f"{results[k]['ms']:.0f} ms",
                        "Test acc (30VNFoods)": f"{info['test_acc']:.2%}",
                    })
                st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

                st.subheader("Chi tiết Top 5 của từng mô hình")
                cols = st.columns(3)
                for col, (k, info) in zip(cols, MODELS.items()):
                    with col:
                        st.markdown(f"**{info['short']}**")
                        top5 = results[k]["top5"]
                        df_k = pd.DataFrame(
                            {"%": [round(p * 100, 1) for _, p in top5]},
                            index=[n for n, _ in top5],
                        )
                        st.bar_chart(df_k, horizontal=True, height=220)

with tab_bench:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Mô hình tốt nhất", "EfficientNetV2-S")
    k2.metric("Test accuracy cao nhất", "93,02%")
    k3.metric("Top-5 cao nhất", "98,73%")
    k4.metric("Quy mô dữ liệu", "25.136 ảnh · 30 món")

    st.subheader("So sánh các lần huấn luyện trên 30VNFoods (tập test 5.040 ảnh)")
    bench_df = pd.DataFrame(BENCHMARK_ROWS)
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    st.bar_chart(bench_df.set_index("Mô hình")[["Test acc (%)", "Top-5 (%)"]], horizontal=True)

    st.markdown(
        """
**Nhận xét chính:**
- **Học chuyển giao vượt trội:** sau khi cả 3 mô hình hội tụ, EfficientNetV2-S (93,02%) cao hơn CNN tự thiết kế (85,67%) **7,35 điểm**.
- **Hiệu quả tham số:** EfficientNetV2-S (20,2M tham số) đạt điểm cao nhất dù nhỏ hơn ViT-B/16 (85,8M tham số) hơn 4 lần.
- **Lỗi nhầm lẫn điển hình:** các món nước có hình thức gần giống nhau (Bún riêu ↔ Bún bò Huế, Hủ tiếu ↔ Phở, Bánh canh ↔ Hủ tiếu) và cặp Bánh chưng ↔ Bánh tét khi cắt lát.
"""
    )

    with st.expander("Danh sách đầy đủ 30 món ăn hỗ trợ nhận diện"):
        dish_list = sorted(VI_NAMES.values())
        c1, c2, c3 = st.columns(3)
        for i, dish in enumerate(dish_list):
            [c1, c2, c3][i % 3].markdown(f"{i + 1}. {dish}")
