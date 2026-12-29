# CS114 – Phân loại món ăn Việt Nam từ ảnh (30VNFoods)

Đồ án môn Máy học (CS114.G11.CN2.TTNT), Nhóm 19:
Trương Văn Tiến (26410301), Hoàng Thụy Quỳnh Như (26410256), Nguyễn Văn Hiếu (26410210).

## Mô hình so sánh

| # | Mô hình | Loại | Ảnh vào | Ghi chú |
|---|---|---|---|---|
| 1 | `simple_cnn` | CNN tự thiết kế, train từ đầu | 224 | 5 khối Conv-BN-ReLU, ~4.7M tham số |
| 2 | `tf_efficientnetv2_s.in21k_ft_in1k` | CNN học chuyển giao (timm) | 288 | ~20M tham số |
| 3 | `vit_base_patch16_224.augreg2_in21k_ft_in1k` | Vision Transformer học chuyển giao (timm) | 224 | ~86M tham số |

Cùng split, cùng augmentation (RandomResizedCrop, Flip, TrivialAugment, RandomErasing), AdamW + cosine LR + warmup,
label smoothing 0.1, mixed precision, early stopping theo val accuracy. Kết quả đánh giá trên tập test:
accuracy, top-5, macro/weighted F1, classification report, confusion matrix, các cặp lớp hay nhầm, dự đoán từng ảnh.

## Hạ tầng: không lưu data trên máy local

```
Kaggle (quandang/vietnamese-foods) ──stream──▶ Google Drive (tientv.63.work@gmail.com)
                                                   MyDrive/CS114-VNFood/
                                                     data/raw/30VNFoods.zip   (dataset gốc)
                                                     data/splits.csv          (split cố định, tạo 1 lần)
                                                     runs/<model>/            (checkpoint, log, metric, hình)
                                                     logs/
Colab VM (Colab CLI) ◀── drivemount ── copy zip vào /content, unzip, train, ghi kết quả thẳng lên Drive
Máy local: chỉ có code + Colab CLI
```

## Chạy training bằng Colab CLI

Cài một lần: `uv tool install google-colab-cli` (lần đầu chạy, CLI in ra link đăng nhập Google, dán mã xác thực vào).

```bash
./colab/vnfood.sh up L4            # tạo VM GPU, mount Drive, đẩy code, cài thư viện, chuẩn bị data
./colab/vnfood.sh smoke effnetv2s  # chạy thử 1 epoch trên ít ảnh
./colab/vnfood.sh train cnn_scratch
./colab/vnfood.sh train effnetv2s
./colab/vnfood.sh train vit_b16
./colab/vnfood.sh down             # tắt VM để không tốn compute unit
```

Bị ngắt kết nối giữa chừng: chạy lại đúng lệnh `train`, script tự resume từ `runs/<model>/last.pt`.
Sửa code local xong: `./colab/vnfood.sh sync`.

## Demo Streamlit (30VNFoods)

- Chọn **Ảnh mẫu** để thử ngay, hoặc dùng ảnh tải lên / camera. Nguồn ảnh và giấy phép: [app/assets/CREDITS.md](app/assets/CREDITS.md).
- **Phương pháp xử lý ảnh thực tế** (`app/preprocess.py` và tab **Xử lý ảnh**): tự động xoay EXIF & chuẩn hóa RGB, chẩn đoán độ sáng/tương phản/ám màu, tùy chọn cắt sát tâm 80%, cân bằng trắng Gray-World, cân bằng tương phản Auto-contrast và làm nét nhẹ Unsharp Mask trước khi đưa vào mô hình, kèm minh họa trực quan 4 bước.
- **Món khác / chưa xác định**: khi so sánh, cần ít nhất hai dự đoán cùng nhãn, mỗi dự đoán đạt từ 60% và hơn hạng hai ít nhất 25 điểm phần trăm. Chạy riêng yêu cầu từ 75% và cùng điều kiện về khoảng cách. Nếu không đạt, ứng dụng không chốt tên món. Top 5 chỉ là gợi ý trong 30 lớp đã học.
- Các ngưỡng này là quy tắc thử nghiệm, chưa hiệu chỉnh trên bộ món lạ. Chưa huấn luyện lớp thứ 31, nên vẫn có thể nhầm món lạ hoặc từ chối món quen. Các số liệu bên dưới đo phân loại 30 lớp gốc, không đo khả năng phát hiện món lạ.
- Kiểm tra quy tắc: `python -m unittest discover -s tests`.

Ứng dụng tại `app/streamlit_app.py` hỗ trợ tải ảnh / chụp camera, chọn từng mô hình hoặc **so sánh trực tiếp cả 3 mô hình** (EfficientNetV2-S 93,02%, ViT-B/16 92,14%, CNN tự thiết kế 85,67%) kèm tùy chọn TTA và tab kết quả thực nghiệm.

- Trọng số nhẹ (fp16) được lưu trên Google Drive (`CS114-VNFood/export/`, chia sẻ công khai chỉ xem) và tải tự động khi chạy app, không commit file nặng vào git.
- Chạy local: `pip install -r app/requirements.txt && streamlit run app/streamlit_app.py`
- Deploy trên [Streamlit Community Cloud](https://share.streamlit.io/): chọn repo `UIT-TNH-AI/cs114-vnfood-classification`, nhánh `main`, Main file path: `app/streamlit_app.py`.

## Cấu trúc

```
app/            demo Streamlit 3 mô hình (app/streamlit_app.py, app/requirements.txt)
.streamlit/     cấu hình giao diện và giới hạn tải ảnh
configs/        siêu tham số từng mô hình (YAML; bản *_long hội tụ, bản *_preproc bật tiền xử lý nâng cao)
src/data.py     index dataset, split, transforms
src/augment.py  xử lý lệch lớp (class weights / weighted sampler) và Mixup / CutMix
src/models.py   SimpleCNN + timm backbones
src/train.py    train / resume / đánh giá test (có tùy chọn TTA)
src/evaluate.py metric, confusion matrix, top confusions
scripts/prepare_data.py   chạy trên Colab: copy + unzip + tạo splits.csv
scripts/eda_and_dedup.py  EDA + quét ảnh trùng (MD5, dHash) + lọc rò rỉ dữ liệu -> splits_clean.csv
scripts/export_model.py   xuất checkpoint fp16 gọn nhẹ cho Streamlit
colab/vnfood.sh điều khiển Colab từ terminal (up, eda, smoke, train, down)
docs/           PLAN.md và RESULTS.md (kết quả 2 đợt train)
```
