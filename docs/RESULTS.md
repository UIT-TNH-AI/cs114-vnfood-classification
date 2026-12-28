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
