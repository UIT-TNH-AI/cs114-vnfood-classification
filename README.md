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

## Cấu trúc

```
configs/        siêu tham số từng mô hình (YAML)
src/data.py     index dataset, split, transforms
src/models.py   SimpleCNN + timm backbones
src/train.py    train / resume / đánh giá test
src/evaluate.py metric, confusion matrix, top confusions
scripts/prepare_data.py   chạy trên Colab: copy + unzip + tạo splits.csv
colab/vnfood.sh điều khiển Colab từ terminal
docs/PLAN.md    kế hoạch và việc cần làm
```
