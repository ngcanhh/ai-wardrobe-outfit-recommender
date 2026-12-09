# Báo cáo computer vision — 09/12/2026

Model `vision-mobilenet-v3-small-v1` đã train thực trên ảnh RGB sản phẩm. Bài toán là **phân loại loại món đồ từ một ảnh**, không phải đánh giá độ hợp outfit.

## Nguồn và audit

- Nguồn gốc: [Fashion Product Images (Small), Param Aggarwal](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), version 1. API metadata Kaggle khai báo license MIT; bản kiểm tra được lưu tại `data/raw/fashion-product-images-small/original-license.json`.
- Mirror: [ashraq/fashion-product-images-small](https://huggingface.co/datasets/ashraq/fashion-product-images-small), revision `3859c76db2f6f3d3b9a3863345e3ccdbff75879d`, không yêu cầu tài khoản để tải trong phiên này.
- Hai shard Parquet tải thật: 136.091.680 và 135.404.761 byte; hash đầy đủ trong [report JSON](vision-report.json) và `source.json`. Không dùng metadata/ảnh khác phiên bản Polyvore để ghép vào đây.
- 44.072 hàng, ảnh nhúng cùng hàng với metadata ID; 33.858 hàng thuộc các nhóm chọn. Phần lớn trường image.path là null, vì vậy **không có kiểm tra filename↔ID độc lập**. Đã kiểm tra ID không trùng, giải mã ảnh và hash nội dung; không mặc định rằng mọi nhãn nguồn đã được người làm dự án xác nhận thủ công.
- Lấy mẫu seed 42, tối đa 400 ảnh mỗi lớp, bỏ trùng pixel RGB và perceptual hash bằng nhau trước khi tách tập. Loại 47 ảnh trùng trong phần duyệt để lấy mẫu. Không có ảnh hỏng hoặc mismatch đường dẫn được ghi nhận trong phần chọn. Ảnh gần giống nhưng hash khác có thể vẫn còn.

| Loại | Ảnh giữ lại |
| --- | ---: |
| Áo | 400 |
| Quần | 400 |
| Váy | 113 |
| Đầm | 400 |
| Giày | 400 |
| Áo khoác | 270 |
| Khác/phụ kiện | 400 |
| **Tổng** | **2.383** |

Chia stratified theo lớp: **train 1.429 / validation 477 / test 477**. Không trùng product ID, hash RGB hoặc perceptual hash bằng nhau giữa các tập. Chưa kiểm tra khả năng trùng với ImageNet dùng pretrain, chưa có tách riêng theo thương hiệu hoặc buổi chụp.

## Cách train

[MobileNetV3 Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) với trọng số ImageNet chính thức được đóng băng, bỏ classifier gốc và lấy embedding 576 chiều. Preprocessing train/inference dùng chung: giữ tỷ lệ ảnh bằng padding trắng 224×224, chuẩn hóa RGB theo ImageNet, L2-normalize vector.

Train logistic regression đa lớp, class_weight=balanced trên embedding ảnh. Không đưa tên sản phẩm, ID, giới tính, màu metadata hoặc tên split vào feature. Chọn C trong {0,1; 1; 10} theo macro F1 validation; chọn **C=10** trước khi chấm test. Đây là transfer learning ở đầu phân loại, **không fine-tune toàn bộ CNN**. Không dùng ảnh riêng của người dùng để train.

## Kết quả đã chạy

| Bộ phân loại | Accuracy test | Macro F1 test |
| --- | ---: | ---: |
| MobileNetV3 + head đã train | **0,932914** | **0,915016** |
| Baseline luôn chọn lớp phổ biến nhất | 0,167715 | 0,041036 |

| Lớp | Ảnh test | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Đầm | 80 | 0,9231 | 0,9000 | 0,9114 |
| Áo khoác | 54 | 0,9245 | 0,9074 | 0,9159 |
| Khác | 80 | 0,9753 | 0,9875 | 0,9814 |
| Quần | 80 | 0,9610 | 0,9250 | 0,9427 |
| Giày | 80 | 0,9877 | 1,0000 | 0,9938 |
| Váy | 23 | 0,7037 | 0,8261 | 0,7600 |
| Áo | 80 | 0,9000 | 0,9000 | 0,9000 |

Váy có ít ảnh và kết quả yếu hơn các nhóm khác. Chưa có confidence interval, nhiều seed, đánh giá thủ công có hệ thống hay tập ảnh điện thoại độc lập. Không dùng con số 93,29% để cam kết chất lượng trên ảnh tủ cá nhân hoặc nói model phối outfit đúng 93,29%.

## Tích hợp vào app

Tải ảnh → kiểm tra/chuẩn hóa ảnh → dự đoán loại + tách tiền cảnh lấy màu → người dùng sửa/xác nhận → lưu ảnh và cấp ID SQLite. Model không tự lưu dự đoán vào tủ. Nếu không có model, lỗi ảnh hoặc dự đoán lớp khác, vẫn có đường nhập tay. Các điểm đầu ra chưa hiệu chuẩn được ghi rõ.

Màu là bước riêng: [GrabCut của OpenCV](https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html) tách tiền cảnh trong khung tự khởi tạo, lấy thành phần liên thông lớn nhất, so màu trong không gian Lab với palette. Đây **không phải semantic segmentation quần áo**; có thể giữ cả da/người/nền. App cho xem vùng lấy màu, không dùng màu toàn nền nếu mask rỗng/quá nhỏ/quá lớn, và cho sửa màu thủ công. Chưa có metric màu/mask vì chưa có nhãn segmentation tương ứng.

Nhận diện loại/màu đã xác nhận giúp đưa đúng đồ vào bộ tạo outfit. Model phối đồ metadata Polyvore là bài toán riêng, chưa có model compatibility học từ ảnh outfit. Dataset ảnh sản phẩm này không mặc định có nhãn compatibility; không tạo kết quả training giả cho bài đó.

## Tái lập

```bash
source .venv/bin/activate
python -m scripts.train_vision --download --per-class 400
python -m unittest discover -v
```

`artifacts/vision-v1/` có backbone chính thức kiểm tra SHA256, trọng số head JSON, manifest ảnh/split/hash, embeddings, báo cáo, requirements-lock và 21 ảnh gallery giữ riêng. Runtime không tải mạng để nhận diện; nạp backbone với `weights_only=True`, head bằng JSON. Test artifact đã kiểm tra điểm accuracy test tái tạo đúng từ trọng số đã lưu và embedding cache.

Môi trường: Python 3.15.2, PyTorch 2.15.0, torchvision 0.29.2, NumPy 2.5.4, scikit-learn 1.9.1; training trên CPU, seed 42. Lần trích đặc trưng/train này khoảng 38 giây sau khi đã tải thư viện/dữ liệu; không tính thời gian tải và import lần đầu.
