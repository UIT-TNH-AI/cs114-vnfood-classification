"""Vị Việt · run from the repository root: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import base64
import io
import logging
from html import escape
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from decision import MIN_GAP, MIN_SCORE, SINGLE_SCORE, UNKNOWN, decide
from inference import (BENCHMARK_ROWS, MODELS, VI_NAMES, load_cached_model,
                       predict_image, run_all_models)

ASSETS = Path(__file__).parent / "assets"


def uri(path, mime):
    encoded = base64.b64encode((ASSETS / path).read_bytes()).decode()
    return f"data:{mime};base64,{encoded}"


@st.cache_data(show_spinner=False)
def stylesheet(css: str):
    faces = []
    for file in sorted((ASSETS / "fonts").glob("*.woff2")):
        family, subset, _, style = file.stem.split("-")
        source = uri(file, "font/woff2")
        chars = ("unicode-range:U+0102-0103,U+0110-0111,U+0128-0129,U+0168-0169,"
                 "U+01A0-01A1,U+01AF-01B0,U+0300-0304,U+0306-0309,U+031B,U+0323,U+1EA0-1EF9;"
                 if subset == "vietnamese" else "")
        faces.append(f"@font-face{{font-family:{family};src:url({source}) format('woff2');"
                     f"font-display:swap;font-weight:400 800;font-style:{style};{chars}}}")
    return "<style>" + "".join(faces) + css + "</style>"


def pct(value, digits=1):
    if 0 < value < 0.0005 and digits == 1:
        return "&lt;0,1%"
    return f"{value:.{digits}%}".replace(".", ",")


def hero():
    st.html(f"""<section class="hero"><div>
      <div class="kicker">Nhận diện món Việt</div>
      <h1>Món này <em>tên gì?</em></h1>
      <p>Tải ảnh hoặc chụp món ăn để đối chiếu với <b>30 món Việt</b> bằng ba mô hình máy học.</p>
      </div><img src="{uri('pho.svg','image/svg+xml')}" alt="Minh họa tô phở, đũa và lát chanh"></section>""")


def source_panel():
    st.html('<div class="section-title"><span>01</span>Ảnh món ăn</div>')
    source = st.segmented_control("Nguồn ảnh", ["Tải ảnh", "Camera", "Ảnh mẫu"],
                                  default="Tải ảnh", key="source", label_visibility="collapsed",
                                  width="stretch") or "Tải ảnh"
    if source == "Camera":
        photo = st.camera_input("Chụp món ăn", label_visibility="collapsed")
    elif source == "Ảnh mẫu":
        photo = ASSETS / "banh-mi.jpg"
    else:
        photo = st.file_uploader("Chọn ảnh món ăn", type=["jpg", "jpeg", "png", "webp"],
                                 label_visibility="collapsed")
    if photo is None:
        return None
    try:
        if source != "Ảnh mẫu":
            photo = io.BytesIO(photo.getvalue())
        with Image.open(photo) as original:
            if original.width * original.height > 32_000_000:
                st.warning("Ảnh quá lớn. Hãy chọn ảnh dưới 32 megapixel.")
                return None
            img = ImageOps.exif_transpose(original).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.warning("Không đọc được ảnh. Hãy thử tệp JPG, PNG hoặc WebP khác.")
        return None
    if source != "Camera":
        preview = img.copy()
        preview.thumbnail((900, 600))
        st.image(preview, width="stretch")
    if source == "Ảnh mẫu":
        st.html('<div class="credit"><a href="https://commons.wikimedia.org/wiki/File:Bánh_mì_thịt_nướng.png">Ảnh: © N. Saum (Nsaum75)</a> · <a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a> · Bản thu nhỏ, chuyển JPEG</div>')
    return img


def settings():
    st.html('<div class="section-title"><span>02</span>Cách nhận diện</div>')
    opts = {"all": "So sánh cả 3 mô hình", **{k: v["short"] for k, v in MODELS.items()}}
    key = st.selectbox("Mô hình", list(opts), format_func=opts.get, label_visibility="collapsed")
    tta = st.toggle("Kiểm tra thêm ảnh lật ngang", help="TTA: lấy trung bình điểm trên ảnh gốc và ảnh lật. Thời gian suy luận sẽ lâu hơn.")
    if key == "all":
        tip = "Cần ít nhất hai mô hình cùng chọn một món và đủ điểm. Nếu không, kết quả là <b>Món khác / chưa xác định</b>."
    else:
        info = MODELS[key]
        tip = (f'{info["type"]} · {info["params"]} tham số · {info["img_size"]} px · '
               f'{pct(info["test_acc"], 2)} trên tập kiểm thử. Một mô hình có thể nhận nhầm món ngoài danh sách.')
    st.html(f'<div class="tip">{tip}</div>')
    return key, tta


def infer(img, key, tta):
    if key == "all":
        return run_all_models(img, tta)
    model, transform, meta = load_cached_model(key)
    top5, ms = predict_image(model, transform, meta["classes"], img, tta)
    return {key: {"top5": top5, "ms": ms}}


def show_results(results, output):
    decision = decide(results)
    note = decision.reason
    if not decision.dish:
        note += " Ảnh có thể nằm ngoài 30 món hoặc chưa rõ. Hãy thử chụp gần một món, đủ sáng."
    kind = "known" if decision.dish else "unknown"
    output.html(f'<section class="answer {kind}"><div class="kicker">Kết quả nhận diện</div>'
            f'<h2>{escape(decision.dish or UNKNOWN)}</h2><p>{note}</p></section>')
    cards = []
    for key, row in results.items():
        info = MODELS[key]
        bars = "".join(f'<div class="rank"><span>{escape(name)}</span><b>{pct(p)}</b>'
                       f'<i><u style="width:{100*p:.3f}%"></u></i></div>' for name, p in row["top5"])
        cards.append(f'<section class="model"><strong>{info["short"]}</strong>'
                     f'<div class="fine">CPU {row["ms"]:.0f} ms · Test {pct(info["test_acc"],2)}</div>{bars}</section>')
    st.html('<div class="fine">Top 5 trong 30 món chỉ để tham khảo. Điểm cao không đảm bảo ảnh thuộc danh sách.</div>'
            + '<div class="cards">' + ''.join(cards) + '</div>')


def demo():
    hero()
    with st.container(key="workspace"):
        left, right = st.columns([1.1, 1], gap="large")
        with left:
            img = source_panel()
        with right:
            key, tta = settings()
            output = st.empty()
            if img is None:
                st.button("Thử với ảnh mẫu", key="try", type="primary", width="stretch",
                          icon=":material/arrow_forward:", icon_position="right",
                          on_click=use_sample)
    if img is not None:
        try:
            with st.spinner("Đang đối chiếu ảnh…"):
                results = infer(img, key, tta)
        except Exception:
            logging.exception("VNFood inference failed")
            st.error("Chưa chạy được mô hình. Hãy thử lại hoặc chọn một mô hình khác. Đây không phải kết quả phân loại.")
            if st.button("Thử lại"):
                st.rerun()
        else:
            show_results(results, output)
    with st.expander("Khi nào ứng dụng trả về “Món khác”? "):
        st.write(f"Khi so sánh, ít nhất 2/3 mô hình phải chọn cùng một món với điểm mỗi mô hình từ {MIN_SCORE:.0%}. "
                 f"Khi chạy riêng, ngưỡng là {SINGLE_SCORE:.0%}. Ở cả hai chế độ, món đứng đầu phải hơn món thứ hai ít nhất {MIN_GAP*100:.0f} điểm phần trăm. "
                 "Đây là quy tắc thử nghiệm, không phải lớp thứ 31 đã được huấn luyện. Ứng dụng vẫn có thể nhầm món lạ hoặc bỏ sót món quen.")


def use_sample():
    st.session_state.source = "Ảnh mẫu"


def benchmarks():
    rows = []
    for row in BENCHMARK_ROWS:
        score, top = row["Test acc (%)"], row["Top-5 (%)"]
        rows.append(f'<tr><td>{row["Mô hình"]}<small>{row["Loại"]} · {row["Tham số"]}</small></td>'
                    f'<td>{pct(score/100,2)}<i><u style="width:{score}%"></u></i></td>'
                    f'<td>{pct(top/100,2)}<i><u style="width:{top}%"></u></i></td>'
                    f'<td>{str(row["Macro F1"]).replace(".", ",")}</td></tr>')
    st.html('''<section class="chapter"><div class="kicker">30VNFoods · 25.136 ảnh</div>
        <h2>Kết quả thực nghiệm</h2><p>Ba kiến trúc, hai lần huấn luyện. Cùng tập kiểm thử gồm 5.040 ảnh.</p>
        <div class="scroll"><table><thead><tr><th>Mô hình</th><th>Top 1</th><th>Top 5</th><th>Macro F1</th></tr></thead>
        <tbody>''' + ''.join(rows) + '''</tbody></table></div>
        <p>EfficientNetV2-S dẫn đầu Top 1 với <b>93,02%</b>, hơn CNN tự thiết kế 7,35 điểm phần trăm. ViT-B/16 dẫn đầu Top 5 với <b>98,73%</b>.</p>
        <p>Đây là kết quả phân loại 30 món, chưa đo khả năng phát hiện món lạ. Các cặp dễ nhầm gồm bún riêu và bún bò Huế, bánh chưng và bánh tét.</p></section>''')


def menu():
    dishes = ''.join(f'<li><span>{i:02}</span>{dish}</li>' for i, dish in enumerate(VI_NAMES.values(), 1))
    st.html(f'<section class="chapter"><div class="kicker">Danh mục nhận diện</div><h2>30 món Việt</h2>'
            f'<p>Mỗi ảnh nên có một món chính ở giữa khung hình.</p><ol class="dishes">{dishes}</ol></section>')


st.set_page_config(page_title="Vị Việt · Nhận diện món ăn", page_icon=":material/ramen_dining:", layout="wide")
st.html(stylesheet((ASSETS / "style.css").read_text()))
st.html(f'''<div class="brand"><img alt="" src="{uri('mark.svg', 'image/svg+xml')}">Vị Việt</div>''')
recognize, catalog, report = st.tabs(["Nhận diện", "30 món", "Thực nghiệm"])
with recognize:
    demo()
with catalog:
    menu()
with report:
    benchmarks()
st.html('<footer class="byline"><span>UIT &nbsp; / &nbsp; CS114 &nbsp; · &nbsp; Nhóm 19</span><span>30VNFoods</span></footer>')
