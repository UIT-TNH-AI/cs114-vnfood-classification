# Kết quả train lần 1 (28/12/2026, Colab T4)

Cùng split gốc của 30VNFoods (train 17.581 / val 2.515 / test 5.040, 30 lớp), cùng augmentation,
AdamW + cosine LR, label smoothing 0.1, mixed precision fp16. Đánh giá trên tập test bằng checkpoint có val accuracy tốt nhất.

| Mô hình | Ảnh vào | Tham số | Test acc | Top-5 | Macro F1 | Best val acc | Epoch tốt nhất | Thời gian train (T4) |
|---|---|---|---|---|---|---|---|---|
| EfficientNetV2-S (học chuyển giao) | 288 | 20,2M | **93,02%** | 98,55% | **0,931** | 92,88% | 18/20 | ~79 phút |
| ViT-B/16 (học chuyển giao) | 224 | 85,8M | 92,14% | **98,73%** | 0,922 | 92,52% | 12/15 | ~57 phút |
| CNN tự thiết kế (train từ đầu) | 224 | 4,7M | 83,15% | 96,65% | 0,829 | 83,66% | 54/60 | ~122 phút |

## Nhận xét nhanh
- Học chuyển giao hơn train từ đầu khoảng 9–10 điểm accuracy với cùng dữ liệu.
- EfficientNetV2-S tốt nhất dù ít tham số hơn ViT-B/16 khoảng 4 lần (ảnh vào lớn hơn: 288 so với 224).
- Top-5 của cả 3 đều trên 96%: lỗi chủ yếu là nhầm giữa các món giống nhau.
- Các cặp hay nhầm (EfficientNetV2-S): Bún riêu → Bún bò Huế (13), Hủ tiếu → Phở (12), Bún bò Huế → Phở (11),
  Bún bò Huế → Bún riêu (11), Bánh canh → Hủ tiếu (10), Bánh tét → Bánh chưng (9).

## File kết quả (Drive `MyDrive/CS114-VNFood/runs/<model>/`)
`test_metrics.json`, `test_classification_report.csv`, `test_confusion_matrix.png/.csv`, `test_top_confusions.csv`,
`test_predictions.csv` (từng ảnh, dùng cho phân tích lỗi), `history.csv`, `curves.png`, `best.pt`, `last.pt`.

---

# Kết quả train lần 2 – chạy dài đến khi hội tụ (28–29/12/2026, Colab T4)

Cùng dữ liệu và tiền xử lý như lần 1, kéo dài lịch cosine LR (40 / 30 / 150 epoch) với dừng sớm (`patience` 10 / 8 / 20).

| Mô hình | Epoch chạy | Test acc (Lần 1 → Lần 2) | Top-5 | Macro F1 | Best val acc | Epoch tốt nhất | Thời gian train (T4) |
|---|---|---|---|---|---|---|---|
| EfficientNetV2-S (`effnetv2s_long`) | 40/40 | 93,02% → **92,88%** | 98,37% | 0,929 | **93,48%** | 31/40 | ~162 phút |
| ViT-B/16 (`vit_b16_long`) | 30/30 | 92,14% → **91,65%** | 98,15% | 0,917 | 92,29% | 26/30 | ~120 phút |
| CNN tự thiết kế (`cnn_scratch_long`) | 150/150 | 83,15% → **85,67%** (+2,52%) | 96,98% | **0,854** | **86,56%** | 139/150 | ~318 phút |

## Nhận xét hội tụ (Lần 1 vs Lần 2)
- **CNN tự thiết kế tăng rõ (+2,52 điểm test, +2,90 điểm val):** ở 60 epoch mô hình vẫn chưa học hết; đến 150 epoch train acc lên 93,2%, val đạt đỉnh 86,56% ở epoch 139 rồi đi ngang quanh 86,2%–86,4%, xác nhận đã hội tụ hoàn toàn.
- **Hai mô hình học chuyển giao đã hội tụ ngay ở lần 1 (15–20 epoch):** kéo dài gấp đôi epoch giúp val của EfficientNet nhích nhẹ (+0,60%), nhưng điểm test không vượt 93,02%; ViT-B/16 thậm chí giảm nhẹ 0,5 điểm do số tham số lớn (85,8M) dễ quá khớp khi thiếu Mixup/CutMix.
- **Khoảng cách sau hội tụ:** học chuyển giao (93,02%) vẫn cao hơn CNN train từ đầu (85,67%) tới **7,35 điểm accuracy**, cho thấy giá trị rõ rệt của tiền huấn luyện trên tập dữ liệu cỡ trung bình (17.581 ảnh train).
