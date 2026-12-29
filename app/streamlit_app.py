"""30VNFoods · run from the repository root: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import base64
import io
import logging
from html import escape
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from decision import MIN_GAP, MIN_SCORE, SINGLE_SCORE, UNKNOWN, decide, vote_for
from inference import (BENCHMARK_ROWS, MODELS, VI_NAMES, load_cached_model,
                       predict_image, run_all_models)
from preprocess import apply_real_world_preprocess, image_diagnostics, model_input_crop

ASSETS = Path(__file__).parent / "assets"

PREPROC_METHODS = [
    (
        "Xoay hướng EXIF & chuẩn hóa RGB",
        "Ảnh chụp điện thoại bị xoay ngang/ngược hoặc ảnh PNG có kênh trong suốt",
        "Tự động xoay theo thẻ EXIF (ImageOps.exif_transpose) và ép về 3 kênh màu RGB",
        "Huấn luyện & Suy luận",
    ),
    (
        "Giới hạn kích thước & bộ nhớ đệm 384 px",
        "Ảnh điện thoại 12–48 MP gây nghẽn đọc đĩa khi huấn luyện hoặc lỗi bộ nhớ",
        "Chặn ảnh > 32 MP lúc suy luận; thu cạnh ngắn còn 384 px giữ nguyên tỉ lệ khi train (resize_cache.py)",
        "Huấn luyện & Suy luận",
    ),
    (
        "Cắt sát chủ thể (Center Crop 80%)",
        "Món ăn nằm giữa bàn ăn rối, nhiều bát đĩa, đũa hoặc nền thừa xung quanh",
        "Tùy chọn cắt giữ 80% vùng trung tâm trước khi cân bằng màu để nền bàn không làm lệch đặc trưng",
        "Suy luận (tùy chọn)",
    ),
    (
        "Cân bằng trắng (Gray-World)",
        "Ảnh chụp dưới đèn vàng quán ăn hoặc đèn huỳnh quang làm sai màu nước dùng, thịt, rau",
        "Chuẩn hóa hệ số 3 kênh R/G/B về mức xám trung bình, giới hạn hệ số [0,65; 1,45] tránh bệt màu",
        "Suy luận (tùy chọn)",
    ),
    (
        "Cân bằng tương phản (Auto-contrast)",
        "Ảnh thiếu sáng, chụp ngược sáng hoặc hơi đục mờ sương hơi nước nóng",
        "Giãn dải sáng với ngưỡng cắt 1% ở hai đầu biểu đồ mức sáng (ImageOps.autocontrast)",
        "Suy luận (tùy chọn)",
    ),
    (
        "Làm nét nhẹ (Unsharp Mask)",
        "Ảnh chụp cầm tay hơi rung hoặc nén mạnh qua ứng dụng nhắn tin",
        "Lọc làm nét nhẹ (radius=1.2, percent=90, threshold=3) giữ chi tiết sợi bún, rau, vỏ bánh",
        "Suy luận (tùy chọn)",
    ),
    (
        "Resize & CenterCrop đúng khung mô hình",
        "Mỗi kiến trúc yêu cầu độ phân giải đầu vào khác nhau",
        "Đưa cạnh ngắn về size / 0,875 rồi cắt vuông ở giữa: 288×288 (EfficientNetV2-S) hoặc 224×224 (ViT, CNN)",
        "Suy luận & Đánh giá",
    ),
    (
        "Chuẩn hóa pixel & Tăng cường dữ liệu",
        "Ảnh thực tế đa dạng góc chụp, ánh sáng, che khuất một phần",
        "Chuẩn hóa theo mean/std gốc từng backbone; train với RandomResizedCrop, Flip, TrivialAugmentWide, RandomErasing; suy luận hỗ trợ TTA lật ngang",
        "Huấn luyện & Suy luận",
    ),
    (
        "Lọc trùng lặp, lệch lớp & từ chối món lạ",
        "Trùng ảnh giữa các tập dữ liệu, chênh lệch số ảnh (310–1.071 ảnh/lớp) và ảnh ngoài 30 món",
        "Quét MD5/dHash (eda_and_dedup.py), trọng số lớp + Mixup/CutMix (augment.py), lọc đồng thuận 2/3 mô hình (decision.py)",
        "Pipeline nâng cao & Suy luận",
    ),
]


def uri(path: Path | str, mime: str) -> str:
    encoded = base64.b64encode((ASSETS / path).read_bytes()).decode()
    return f"data:{mime};base64,{encoded}"


@st.cache_data(show_spinner=False)
def stylesheet(css: str) -> str:
    faces = []
    for file in sorted((ASSETS / "fonts").glob("manrope-*.woff2")):
        family, subset, _, style = file.stem.split("-")
        source = uri(file, "font/woff2")
        chars = (
            "unicode-range:U+0102-0103,U+0110-0111,U+0128-0129,U+0168-0169,"
            "U+01A0-01A1,U+01AF-01B0,U+0300-0304,U+0306-0309,U+031B,U+0323,U+1EA0-1EF9;"
            if subset == "vietnamese"
            else ""
        )
        faces.append(
            f"@font-face{{font-family:{family};src:url({source}) format('woff2');"
            f"font-display:swap;font-weight:400 800;font-style:{style};{chars}}}"
        )
    return "<style>" + "".join(faces) + css + "</style>"


def pct(value: float, digits: int = 1) -> str:
    if 0 < value < 0.0005 and digits == 1:
        return "&lt;0,1%"
    return f"{value:.{digits}%}".replace(".", ",")


def use_sample() -> None:
    st.session_state.source = "Ảnh mẫu"


def input_panel():
    with st.container(key="input_panel"):
        st.html('<div class="panel-label">Ảnh đầu vào</div>')
        source = st.segmented_control(
            "Nguồn ảnh",
            ["Tải ảnh", "Camera", "Ảnh mẫu"],
            default="Tải ảnh",
            key="source",
            label_visibility="collapsed",
            width="stretch",
        ) or "Tải ảnh"

        if source == "Camera":
            photo = st.camera_input("Chụp món ăn", label_visibility="collapsed")
        elif source == "Ảnh mẫu":
            photo = ASSETS / "banh-mi.jpg"
        else:
            photo = st.file_uploader(
                "Chọn ảnh món ăn",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )

        raw_img = None
        if photo is not None:
            try:
                raw = photo if source == "Ảnh mẫu" else io.BytesIO(photo.getvalue())
                with Image.open(raw) as original:
                    if original.width * original.height > 32_000_000:
                        st.warning("Ảnh vượt quá 32 megapixel. Vui lòng chọn ảnh nhỏ hơn.")
                    else:
                        raw_img = ImageOps.exif_transpose(original).convert("RGB")
            except (OSError, ValueError, Image.DecompressionBombError):
                st.warning("Không đọc được tệp ảnh. Hãy thử tệp JPG, PNG hoặc WebP khác.")

        preview_slot = st.empty()
        meta_slot = st.empty()
        credit_slot = st.empty()

        with st.expander("Xử lý ảnh thực tế (tùy chọn)", expanded=False):
            tight_crop = st.checkbox("Cắt sát món ở giữa (80%)", key="pp_crop", help="Giảm nhiễu từ bàn ăn và vật thể xung quanh.")
            white_balance = st.checkbox("Cân bằng trắng (Gray-World)", key="pp_wb", help="Khử ám vàng/xanh do ánh đèn quán ăn.")
            contrast = st.checkbox("Cân bằng tương phản (Auto-contrast)", key="pp_contrast", help="Cải thiện ảnh chụp thiếu sáng hoặc ngược sáng.")
            sharpen = st.checkbox("Làm nét nhẹ (Unsharp Mask)", key="pp_sharpen", help="Giảm mờ nhẹ do rung tay khi chụp điện thoại.")

        processed_img = None
        applied_steps: list[str] = []
        if raw_img is not None:
            processed_img, applied_steps = apply_real_world_preprocess(
                raw_img,
                tight_crop=tight_crop,
                white_balance=white_balance,
                contrast=contrast,
                sharpen=sharpen,
            )
            diag = image_diagnostics(raw_img)
            if source != "Camera" or applied_steps:
                preview = processed_img.copy()
                preview.thumbnail((900, 600))
                preview_slot.image(preview, width="stretch")
            meta_line = (
                f"{diag['width']}×{diag['height']} px · Sáng {diag['brightness']:.0f}/255 · "
                f"Tương phản {diag['contrast']:.0f}"
            )
            if applied_steps:
                meta_line += " · Đã áp dụng: " + ", ".join(applied_steps)
            elif diag["hints"]:
                meta_line += " · Gợi ý: " + "; ".join(diag["hints"])
            meta_slot.html(f'<div class="img-meta">{escape(meta_line)}</div>')
            if source == "Ảnh mẫu":
                credit_slot.html(
                    '<div class="credit"><a href="https://commons.wikimedia.org/wiki/File:Bánh_mì_thịt_nướng.png">'
                    'Ảnh mẫu: © N. Saum (Nsaum75)</a> · '
                    '<a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a></div>'
                )

        st.html('<div class="panel-label" style="margin-top:8px">Cấu hình mô hình</div>')
        opts = {"all": "So sánh cả 3 mô hình", **{k: v["short"] for k, v in MODELS.items()}}
        key = st.selectbox("Mô hình", list(opts), format_func=opts.get, label_visibility="collapsed")
        tta = st.toggle(
            "Bật TTA (ảnh gốc + lật ngang)",
            help="Lấy trung bình xác suất trên ảnh gốc và ảnh lật ngang để dự đoán ổn định hơn.",
        )
        if key == "all":
            note = (
                f"Cần ít nhất 2/3 mô hình cùng chọn một món với độ tin cậy >= {MIN_SCORE:.0%} "
                f"và hơn hạng hai >= {MIN_GAP*100:.0f} điểm %; nếu không trả về {UNKNOWN}."
            )
        else:
            info = MODELS[key]
            note = (
                f'{info["type"]} · {info["params"]} tham số · {info["img_size"]} px · '
                f'Test {pct(info["test_acc"], 2)}. Chạy đơn yêu cầu >= {SINGLE_SCORE:.0%}.'
            )
        st.html(f'<div class="control-note">{note}</div>')
        return raw_img, processed_img, applied_steps, key, tta


def empty_panel() -> None:
    rows = "".join(
        f'<tr><td>{m["short"]}</td><td class="num">{m["params"]}</td>'
        f'<td class="num">{pct(m["test_acc"], 2)}</td><td class="num">{pct(m["top5_acc"], 2)}</td></tr>'
        for m in MODELS.values()
    )
    with st.container(key="empty_panel"):
        st.html(
            f'''<div class="empty-box">
            <h2>Chọn hoặc chụp ảnh một món ăn Việt</h2>
            <p>Hệ thống đối chiếu trên 30 lớp của bộ dữ liệu 30VNFoods. Khi độ tin cậy thấp hoặc các mô hình không đồng thuận, kết quả trả về <b>{UNKNOWN}</b> thay vì ép gán nhãn.</p>
            <table class="mini-table">
              <thead><tr><th>Mô hình</th><th class="num">Tham số</th><th class="num">Top-1</th><th class="num">Top-5</th></tr></thead>
              <tbody>{rows}</tbody>
            </table></div>'''
        )
        st.button("Thử với ảnh mẫu (Bánh mì)", key="try", type="primary", on_click=use_sample)


def infer(img: Image.Image, key: str, tta: bool) -> dict[str, dict]:
    if key == "all":
        return run_all_models(img, tta)
    model, transform, meta = load_cached_model(key)
    top5, ms = predict_image(model, transform, meta["classes"], img, tta)
    return {key: {"top5": top5, "ms": ms}}


def render_results(results: dict[str, dict], results_slot) -> None:
    decision = decide(results)
    single = len(results) == 1
    threshold = SINGLE_SCORE if single else MIN_SCORE
    total_ms = sum(r["ms"] for r in results.values())

    if decision.dish:
        badge = "Dự đoán đơn đạt ngưỡng" if single else f"Đồng thuận {decision.votes}/{decision.total} mô hình"
        kind = "known"
        detail = decision.reason
    else:
        badge = "Ngoài 30 món / chưa rõ"
        kind = "unknown"
        detail = decision.reason + " Ảnh có thể không nằm trong 30 món hoặc bị mờ, nhiều món chung khung hình."

    cards = []
    for key, row in results.items():
        info = MODELS[key]
        voted = vote_for(row, threshold)
        tag_cls = "vote-tag pass" if voted else "vote-tag"
        tag_txt = "Đạt ngưỡng" if voted else "Dưới ngưỡng"
        if single:
            body = "".join(
                f'<div class="{"rank top" + (" passed" if voted else "") if idx == 0 else "rank"}">'
                f'<span class="rank-name">{escape(name)}</span>'
                f'<span class="rank-val">{pct(p)}</span>'
                f'<div class="bar-track"><span class="bar-fill" style="width:{100*p:.3f}%"></span></div></div>'
                for idx, (name, p) in enumerate(row["top5"])
            )
        else:
            top_name, top_p = row["top5"][0]
            top_cls = "rank top passed" if voted else "rank top"
            runners = "".join(
                f'<div class="runner"><span>{escape(name)}</span><b>{pct(p)}</b></div>'
                for name, p in row["top5"][1:]
            )
            body = (
                f'<div class="{top_cls}"><span class="rank-name">{escape(top_name)}</span>'
                f'<span class="rank-val">{pct(top_p)}</span>'
                f'<div class="bar-track"><span class="bar-fill" style="width:{100*top_p:.3f}%"></span></div></div>'
                f'<div class="runner-grid">{runners}</div>'
            )
        cards.append(
            f'<section class="model-card"><div class="model-top"><div class="model-title">'
            f'<span class="model-name">{info["short"]}</span>'
            f'<span class="model-meta">{row["ms"]:.0f} ms · Test {pct(info["test_acc"], 2)}</span>'
            f'</div><span class="{tag_cls}">{tag_txt}</span></div>'
            + body
            + "</section>"
        )

    cards_cls = "cards single" if single else "cards multi"
    results_slot.html(
        f'<section class="verdict {kind}">'
        f'<div class="verdict-head"><span class="pill">{badge}</span>'
        f'<span class="latency">Tổng CPU {total_ms:.0f} ms</span></div>'
        f'<h2>{escape(decision.dish or UNKNOWN)}</h2>'
        f'<p>{detail}</p></section>'
        '<div class="section-head"><strong>Chi tiết theo mô hình</strong>'
        '<span>Top 5 trong 30 lớp (chỉ tham khảo khi ảnh ngoài danh sách)</span></div>'
        f'<div class="{cards_cls}">' + "".join(cards) + "</div>"
    )


def demo():
    left, right = st.columns([0.82, 1.58], gap="large")
    with left:
        raw_img, processed_img, applied_steps, key, tta = input_panel()
    with right:
        results_slot = st.empty()
        if processed_img is None:
            empty_panel()

    if processed_img is not None:
        try:
            with right:
                with st.spinner("Đang suy luận trên CPU…"):
                    results = infer(processed_img, key, tta)
        except Exception:
            logging.exception("VNFood inference failed")
            results_slot.error("Chưa chạy được mô hình. Vui lòng thử lại hoặc đổi mô hình khác (đây không phải kết quả phân loại).")
            with right:
                if st.button("Thử lại"):
                    st.rerun()
        else:
            render_results(results, results_slot)

    with right:
        with st.expander("Quy tắc xác định “Món khác / chưa xác định”"):
            st.write(
                f"- **So sánh 3 mô hình:** cần ít nhất 2/3 mô hình cùng chọn một món, mỗi mô hình đạt xác suất >= {MIN_SCORE:.0%} "
                f"và hơn món đứng thứ hai ít nhất {MIN_GAP*100:.0f} điểm phần trăm.\n"
                f"- **Chạy 1 mô hình:** yêu cầu xác suất >= {SINGLE_SCORE:.0%} và cùng khoảng cách tối thiểu {MIN_GAP*100:.0f} điểm phần trăm.\n"
                "- **Lưu ý:** đây là quy tắc lọc theo ngưỡng và đồng thuận, không phải lớp thứ 31 được huấn luyện riêng; "
                "mô hình vẫn có thể nhầm với món lạ rất giống món Việt hoặc từ chối ảnh mờ."
            )
    return raw_img, processed_img, applied_steps


def preprocessing_tab(raw_img: Image.Image | None, processed_img: Image.Image | None, applied_steps: list[str]) -> None:
    st.html(
        '<div class="page-head"><h2>Phương pháp xử lý ảnh thực tế</h2>'
        '<p>Quy trình làm sạch và chuẩn hóa ảnh chụp ngoài thực tế (đèn quán ăn, nền rối, ảnh mờ, xoay lệch) trước khi đưa vào 3 mô hình.</p></div>'
    )

    using_sample = raw_img is None
    if using_sample:
        with Image.open(ASSETS / "banh-mi.jpg") as sample_file:
            base = ImageOps.exif_transpose(sample_file).convert("RGB")
        demo_proc, demo_steps = apply_real_world_preprocess(
            base, tight_crop=True, white_balance=True, contrast=True, sharpen=True
        )
        step2_title = "2. Xử lý thực tế (minh họa đầy đủ)"
        step2_caption = ", ".join(demo_steps)
    else:
        base = raw_img
        if applied_steps:
            demo_proc = processed_img
            step2_title = "2. Sau xử lý ảnh thực tế"
            step2_caption = ", ".join(applied_steps)
        else:
            demo_proc, demo_steps = apply_real_world_preprocess(
                base, tight_crop=True, white_balance=True, contrast=True, sharpen=True
            )
            step2_title = "2. Minh họa xử lý thực tế (chưa bật)"
            step2_caption = "Bật trong tab Nhận diện để áp dụng: " + ", ".join(demo_steps)

    crop_288 = model_input_crop(demo_proc, 288)
    tta_flip = ImageOps.mirror(crop_288)
    diag = image_diagnostics(base)

    source_note = (
        "Đang minh họa trên ảnh mẫu Bánh mì (tải ảnh ở tab Nhận diện để xem trực tiếp trên ảnh của bạn)."
        if using_sample
        else f"Đang hiển thị trực tiếp ảnh bạn vừa tải ({diag['width']}×{diag['height']} px · sáng {diag['brightness']:.0f}/255 · tương phản {diag['contrast']:.0f})."
    )
    st.html(f'<div class="section-head"><strong>Minh họa trực quan 4 bước</strong><span>{escape(source_note)}</span></div>')

    with st.container(key="stages"):
        c1, c2, c3, c4 = st.columns(4, gap="medium")
        stages = [
            (c1, base, "1. Ảnh gốc (EXIF + RGB)", f"{diag['width']}×{diag['height']} px · sáng {diag['brightness']:.0f}/255"),
            (c2, demo_proc, step2_title, step2_caption),
            (c3, crop_288, "3. Đầu vào mô hình (288×288)", "Resize ngắn 329 px → CenterCrop 288 px"),
            (c4, tta_flip, "4. Ảnh lật ngang (TTA)", "Trung bình softmax ảnh gốc và ảnh lật"),
        ]
        for col, stage_img, title, caption in stages:
            with col:
                thumb = stage_img.copy()
                thumb.thumbnail((500, 500))
                st.image(thumb, width="stretch")
                st.html(f'<div class="stage-title">{escape(title)}</div><div class="stage-cap">{escape(caption)}</div>')

    rows = "".join(
        f'<tr><td><strong>{escape(method)}</strong></td>'
        f'<td>{escape(problem)}</td>'
        f'<td>{escape(technique)}</td>'
        f'<td class="stage-col">{escape(stage)}</td></tr>'
        for method, problem, technique, stage in PREPROC_METHODS
    )
    st.html(
        '<div class="section-head" style="margin-top:24px"><strong>Chi tiết kỹ thuật trong pipeline</strong>'
        '<span>Áp dụng thực tế trong mã nguồn src/data.py, scripts/resize_cache.py và app/preprocess.py</span></div>'
        '<div class="table-wrap"><table class="bench"><thead><tr>'
        '<th>Phương pháp</th><th>Vấn đề ảnh thực tế</th><th>Cách xử lý cụ thể</th><th>Giai đoạn</th>'
        '</tr></thead><tbody>' + rows + '</tbody></table></div>'
    )


def menu() -> None:
    st.html(
        '<div class="page-head"><h2>30 món trong bộ dữ liệu 30VNFoods</h2>'
        '<p>Ảnh chụp rõ một món chính ở giữa khung hình cho độ chính xác cao nhất.</p></div>'
    )
    query = st.text_input("Lọc tên món", key="dish_search", placeholder="Tìm nhanh tên món (ví dụ: Phở, Bánh, Bún...)", label_visibility="collapsed").strip().lower()
    items = [
        (i, dish)
        for i, dish in enumerate(VI_NAMES.values(), 1)
        if not query or query in dish.lower()
    ]
    if not items:
        st.caption("Không có món nào khớp từ khóa đang lọc.")
        return
    dishes = "".join(f"<li><span>{i:02}</span>{escape(dish)}</li>" for i, dish in items)
    st.html(f'<ol class="dishes">{dishes}</ol>')


def benchmarks() -> None:
    rows = []
    best_top1 = max(r["Test acc (%)"] for r in BENCHMARK_ROWS)
    best_top5 = max(r["Top-5 (%)"] for r in BENCHMARK_ROWS)
    for row in BENCHMARK_ROWS:
        score, top = row["Test acc (%)"], row["Top-5 (%)"]
        c1 = "num best" if score == best_top1 else "num"
        c5 = "num best" if top == best_top5 else "num"
        rows.append(
            f'<tr><td>{row["Mô hình"]}<small>{row["Loại"]} · {row["Tham số"]}</small></td>'
            f'<td class="{c1}">{pct(score/100,2)}<span class="cell-bar"><u style="width:{score}%"></u></span></td>'
            f'<td class="{c5}">{pct(top/100,2)}<span class="cell-bar"><u style="width:{top}%"></u></span></td>'
            f'<td class="num">{str(row["Macro F1"]).replace(".", ",")}</td></tr>'
        )
    st.html(
        '''<div class="page-head"><h2>Kết quả thực nghiệm</h2>
        <p>Đánh giá trên cùng tập kiểm thử cố định gồm 5.040 ảnh (trong tổng số 25.136 ảnh của 30VNFoods).</p></div>
        <div class="table-wrap"><table class="bench">
          <thead><tr><th>Mô hình</th><th>Top-1</th><th>Top-5</th><th>Macro F1</th></tr></thead>
          <tbody>''' + "".join(rows) + '''</tbody>
        </table></div>
        <div class="notes">
          <div class="note-card"><strong>Hiệu quả học chuyển giao</strong>
            EfficientNetV2-S dẫn đầu Top-1 ở mức 93,02% (hơn CNN tự thiết kế 7,35 điểm %), còn ViT-B/16 dẫn đầu Top-5 ở 98,73%. Kéo dài gấp đôi epoch chỉ cải thiện CNN train từ đầu (+2,52 điểm %).</div>
          <div class="note-card"><strong>Phạm vi đánh giá &amp; cặp hay nhầm</strong>
            Các chỉ số trên đo độ chính xác phân loại 30 lớp gốc, chưa đo khả năng phát hiện món ngoài danh sách. Các cặp nhầm nhiều nhất: bún riêu / bún bò Huế, bánh canh / hủ tiếu, bánh chưng / bánh tét.</div>
        </div>'''
    )


st.set_page_config(page_title="30VNFoods · Phân loại món ăn Việt", layout="wide")
st.html(stylesheet((ASSETS / "style.css").read_text()))
st.html('<header class="topbar"><span class="topbar-title">30VNFoods</span><span class="topbar-meta">Phân loại 30 món ăn Việt · CS114</span></header>')

recognize, preproc, catalog, report = st.tabs(["Nhận diện", "Xử lý ảnh", "30 món", "Thực nghiệm"])
with recognize:
    raw_img, processed_img, applied_steps = demo()
with preproc:
    preprocessing_tab(raw_img, processed_img, applied_steps)
with catalog:
    menu()
with report:
    benchmarks()

st.html('<footer class="footer"><span>UIT · CS114 Máy học · Nhóm 19</span><span>EfficientNetV2-S · ViT-B/16 · CNN tự thiết kế</span></footer>')
