# Kế hoạch đồ án – Nhóm 19 (hạn nộp 26/01/2027 23:59)

Ưu tiên: training trước, báo cáo và slide sau.

## Giai đoạn 1 – Hạ tầng (28/12 – 30/12)
- [x] Đăng ký nhóm + đề tài trong file đăng ký của lớp
- [x] Đưa 30VNFoods từ Kaggle lên Drive (`MyDrive/CS114-VNFood/data/raw/30VNFoods.zip`)
- [x] Khung code: data, 3 mô hình, train có resume, đánh giá
- [x] Repo GitHub trong org UIT-TNH-AI
- [ ] Thêm Như và Hiếu làm collaborator
- [x] Đăng nhập Colab CLI + mount Drive
- [x] Chuẩn bị data trên Colab: dùng split gốc của dataset (train 17.581 / val 2.515 / test 5.040, 30 lớp)
- [x] `smoke` cho cả 3 config

## Giai đoạn 2 – Training (31/12 – 10/01)
- [x] Train `cnn_scratch` → test 83,15% | `cnn_scratch_long` (150 ep) → test **85,67%**
- [x] Train `effnetv2s` → test **93,02%** | `effnetv2s_long` (40 ep) → test 92,88% (val 93,48%)
- [x] Train `vit_b16` → test **92,14%** | `vit_b16_long` (30 ep) → test 91,65% (chi tiết: docs/RESULTS.md)
- [x] Bổ sung code tiền xử lý nâng cao: `eda_and_dedup.py` (lọc trùng & rò rỉ), `class_weight`/`weighted_sampler`, Mixup/CutMix, TTA
- [ ] Chạy `./colab/vnfood.sh eda` và train bản `*_preproc` (nếu muốn đẩy vượt 93% và so sánh trước/sau tiền xử lý)

## Giai đoạn 3 – Phân tích (08/01 – 15/01)
- [ ] EDA: số ảnh mỗi lớp, mất cân bằng, kích thước ảnh, ảnh mẫu mỗi lớp
- [ ] Bảng so sánh 3 mô hình: accuracy, top-5, macro F1, số tham số, thời gian train
- [ ] Đường cong train/val: overfitting hay underfitting
- [ ] Confusion matrix + các cặp món hay nhầm (vd. phở / bún bò / hủ tiếu)
- [ ] Xem ảnh dự đoán sai: ảnh mờ, góc chụp, nhiều món trong 1 ảnh, nhãn sai
- [ ] Trả lời: mô hình nào tốt nhất, chênh bao nhiêu, vì sao

## Giai đoạn 3b – Demo Streamlit (12/01 – 18/01)
- [x] App `app/streamlit_app.py` đầy đủ 3 mô hình (chọn từng model hoặc so sánh cả 3, TTA, kết quả thực nghiệm)
- [x] Export 3 mô hình nhẹ (fp16): `effnetv2s`, `vit_b16`, `cnn_scratch_long`
- [x] Chia sẻ công khai trọng số nhẹ trên Google Drive (`CS114-VNFood/export/`, không commit file nặng vào git)
- [ ] Deploy Streamlit Community Cloud từ repo GitHub, main file `app/streamlit_app.py`
- [ ] Đưa link demo vào báo cáo và slide

## Giai đoạn 4 – Báo cáo & nộp (15/01 – 25/01)
- [ ] File Word theo khung của thầy (DOCS/)
- [ ] Slide trình bày
- [ ] Notebook/script sạch, README chạy lại được
- [ ] Nén `26410301-26410256-26410210.zip`, nộp e-learning trước 26/01/2027 23:59
