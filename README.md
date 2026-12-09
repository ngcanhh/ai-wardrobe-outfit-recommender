# AI Wardrobe & Outfit Recommender

App Python + Streamlit + SQLite để quản lý **từng món bạn sở hữu**, nhận diện ảnh và gợi ý tối đa 3 outfit. Chạy cục bộ trên MacBook, ảnh cá nhân không gửi tới dịch vụ AI và không tự dùng để train.

Đã có **computer vision train từ ảnh sản phẩm thật**, thời tiết API cho **Hà Nội / Singapore / Stockholm**, ID quần áo tự động, quản lý ảnh, lịch sử mặc và phản hồi. Kiểu dáng và độ trang trọng đã bỏ khỏi giao diện và khỏi chấm/lọc outfit.

## Chạy trên MacBook

Môi trường đã kiểm tra: Apple Silicon, macOS 26.6, Python 3.15.2, PyTorch 2.15.0, torchvision 0.29.2, OpenCV 5.1.0.95. Các package CV trong requirements là phiên bản đã chạy trên máy này; Mac Intel/macOS cũ có thể cần bộ phiên bản khác.

```bash
git clone https://github.com/ngcanhh/ai-wardrobe-outfit-recommender.git
cd ai-wardrobe-outfit-recommender
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.download_models
python -m streamlit run app.py
```

Nếu `.venv` đã có và thư viện đã cài, chỉ cần activate rồi chạy lệnh Streamlit cuối. Mở [app local](http://127.0.0.1:8501). Dừng bằng `Ctrl+C`. Nếu cổng bận, thêm `--server.port 8502` và mở [cổng 8502](http://127.0.0.1:8502).

Đầu phân loại đã train và báo cáo được lưu trong `artifacts/`. Lần clone đầu, lệnh `python -m scripts.download_models` tải backbone MobileNetV3 chính thức khoảng 10 MB và kiểm tra SHA256; **không train lại và không tải dataset**. Backbone tải về và embedding cache không được lưu trong Git. Sau bước này, nhận diện ảnh và gợi ý chạy offline; cài thư viện, tải trọng số và thời tiết API cần Internet. Không cần API key cho cách dùng cá nhân phi thương mại hiện tại của Open-Meteo.

## Dùng app

### Thêm quần áo và ảnh

1. Chọn **Tủ cá nhân → Tủ đồ → Thêm món**.
2. Tải ảnh JPEG/PNG/WebP một món, tối đa 8 MB / 25 triệu pixel. Chụp đủ sáng, một món trên nền đơn giản sẽ dễ nhận diện hơn ảnh nhiều món/người/nền phức tạp.
3. App đề xuất **loại đồ và màu**, điền tên gợi ý. Xem vùng tiền cảnh dùng lấy màu nếu cần; bạn sửa lại trước khi lưu.
4. Nhấn **Thêm vào tủ**. ID được tạo khi lưu: `A0001` áo, `Q0001` quần, `V0001` váy, `D0001` đầm, `G0001` giày, `K0001` áo khoác.

ID giữ nguyên khi sửa, không tái sử dụng sau khi xóa và được cấp trong giao dịch SQLite để tránh hai lần lưu trùng số. Các ID cũ như `A01` vẫn đọc được; không đổi ID hoặc xóa lịch sử cũ.

Không có ảnh vẫn thêm bằng tay được. Thông tin chính là tên, loại, màu, trạng thái, phong cách. Màu phụ, họa tiết, ghi chú và nhãn phù hợp thời tiết nằm trong **Thuộc tính bổ sung**. Không còn nhập kiểu dáng hoặc độ trang trọng. Hai trường legacy vẫn đọc trong dữ liệu cũ để tương thích, nhưng không dùng để chấm/lọc.

Ảnh được kiểm tra nội dung bằng Pillow, sửa hướng EXIF, thu nhỏ tối đa 1600 px, chuẩn hóa JPEG và bỏ metadata. Chỉ lưu ảnh sau khi xác nhận thuộc tính. Khi xóa/gỡ ảnh, file cũ vẫn được giữ để lịch sử còn hiển thị; chưa có công cụ dọn ảnh không còn sử dụng.

### Phối đồ với thời tiết API

Tại **Phối đồ**, chọn **Hà Nội**, **Singapore** hoặc **Stockholm**. App tự gọi Open-Meteo và áp dụng nhãn thời tiết vào yêu cầu, không cần tìm thành phố hoặc tự bấm lấy dữ liệu lần đầu. Không dùng GPS hay dịch vụ xác định IP nữa.

Hiển thị nhiệt độ, cảm nhận, hiện tượng và thời điểm dữ liệu theo múi giờ thành phố. Giữ kết quả riêng cho từng thành phố tối đa 30 phút; đổi thành phố không dùng nhầm dữ liệu cũ. Có nút cập nhật và tùy chọn nhập tay khi API lỗi. Dữ liệu mô hình cũ hơn 3 giờ bị từ chối; lỗi không được thay bằng dữ liệu giả.

Quy đổi do app thiết kế: cảm nhận dưới 20 °C → Lạnh; từ 28 °C → Nóng; còn lại → Mát. Có giáng thủy/mã mưa ưu tiên Mưa; mã tuyết → Lạnh. Nhãn đơn chưa mô tả đồng thời lạnh + mưa. Trời lạnh mặc định cho phép thêm áo khoác, bạn vẫn có thể đổi lựa chọn.

Nguồn [Open-Meteo](https://open-meteo.com/en/docs): `current` là ước tính mô hình hiện tại, không phải dự báo cả ngày hay đo trực tiếp tại nhà bạn. Chỉ gửi tọa độ của ba thành phố đã định sẵn. Xem [điều khoản API](https://open-meteo.com/en/terms), đặc biệt khi chuyển sang dùng thương mại.

Chọn hoàn cảnh, phong cách hoặc món bắt buộc rồi nhấn **Tìm outfit cho tôi**. Chỉ đồ sạch/khả dụng trong tủ được dùng. Cấu trúc hiện hỗ trợ áo + quần/váy + giày hoặc đầm + giày, thêm tối đa một áo khoác. Thiếu món hoặc yêu cầu mâu thuẫn sẽ được giải thích.

### Thử AI và dữ liệu thật

Mở **Thử AI → Nhận diện ảnh thật** để tải ảnh thử hoặc chọn ảnh từ gallery test giữ riêng. Ảnh test công khai được ghi rõ nguồn và không được tự thêm vào tủ cá nhân. Mục **Kết quả train/test ảnh thật** có metric, phân bố lớp, confusion matrix và các giới hạn.

Tab **Đánh giá phối đồ** giữ báo cáo model metadata Polyvore, các mẫu test và chấm thử outfit trong tủ. Có thể đổi ML/baseline ở thanh bên. Lưu phản hồi/ngày mặc từ gợi ý; chỉ bản ghi có ngày mặc mới ảnh hưởng hạn chế lặp. Lịch sử giữ bản chụp tên, ảnh, thuộc tính và nguồn thời tiết tại lúc lưu.

**Demo giả lập** dùng database riêng, không trộn với tủ thật hoặc dùng làm dữ liệu training. Dữ liệu demo chỉ nạp một lần; xóa món demo không khiến nó tự xuất hiện lại.

## Computer vision đã train

Nguồn ảnh: [Fashion Product Images (Small), Param Aggarwal](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), mirror [ashraq trên Hugging Face](https://huggingface.co/datasets/ashraq/fashion-product-images-small), revision `3859c76db2f6f3d3b9a3863345e3ccdbff75879d`. Kaggle API khai báo license **MIT**, bản gốc version 1. Đã kiểm tra license và lưu metadata nguồn; không trộn các bản Polyvore vào tập ảnh này.

Đã tải 44.072 hàng với ảnh RGB nhúng trong Parquet. Chọn nhóm áo, quần, váy, đầm, giày, áo khoác và một lớp khác/phụ kiện để giảm việc ép mọi ảnh thành quần áo. Sau lấy mẫu và bỏ trùng còn **2.383 ảnh thật**:

| Tập | Số ảnh |
| --- | ---: |
| Train | 1.429 |
| Validation | 477 |
| Test giữ riêng | 477 |

Backbone **MobileNetV3 Small pretrained ImageNet** được đóng băng, trích vector ảnh 576 chiều. Đầu phân loại logistic regression được train có giám sát bằng ảnh thật; C được chọn trên validation, sau đó mới đánh giá test. Đây là transfer learning ở đầu phân loại, không phải fine-tune toàn bộ CNN.

| Bộ phân loại | Accuracy test | Macro F1 test |
| --- | ---: | ---: |
| MobileNetV3 + đầu đã train | 0,9329 | 0,9150 |
| Baseline lớp phổ biến nhất | 0,1677 | 0,0410 |

Không trùng product ID, hash pixel RGB hay perceptual hash bằng nhau giữa ba tập. Ảnh nằm cùng hàng với metadata ID trong Parquet; phần lớn không có tên file riêng nên không tuyên bố đã xác minh một phép join filename độc lập. Near-duplicate có hash khác vẫn có thể còn. Chưa kiểm tra trùng với tập ImageNet pretraining, chưa đánh giá có hệ thống trên ảnh tủ cá nhân.

Đây là **accuracy nhận diện loại món**, không phải độ đúng của outfit hoặc xác suất mặc đẹp. Ảnh nguồn nhỏ, thường 60×80, nền studio; kết quả trên ảnh điện thoại có thể thấp hơn. Màu được lấy từ tiền cảnh GrabCut và palette, không phải nhãn màu do CNN được train; nếu tách vùng không đạt, app yêu cầu chọn màu tay. Vùng tiền cảnh có thể chứa người/nền nên luôn cho sửa.

Xem [báo cáo CV](docs/VISION_REPORT.md), [metric JSON](docs/vision-report.json) và artifact `artifacts/vision-v1/`. Điểm model hiển thị chưa hiệu chuẩn; lớp “khác” không bảo đảm phát hiện mọi loại ảnh ngoài phân phối.

## Train lại bằng CPU

```bash
source .venv/bin/activate
python -m scripts.train_vision --download --per-class 400
```

Lần đầu tải hai shard khoảng 272 MB và trọng số MobileNet chính thức khoảng 10 MB. Kiểm tra nguồn/license, hash file, lỗi ảnh và trùng ảnh trước khi tách tập. Tập nhỏ được lấy mẫu bằng seed 42; váy và áo khoác có ít ảnh hơn các nhóm còn lại. Nếu đã có dữ liệu và backbone, bỏ `--download` để chạy offline.

Output gồm model head JSON, backbone được kiểm tra checksum (nạp bằng `weights_only=True`), manifest từng ảnh/split/hash, vector ảnh, report và một gallery test nhỏ. Không nạp pickle bất kỳ từ Internet. Model thiếu/lỗi → báo rõ và vẫn cho nhập thuộc tính tay; không giả lập dự đoán.

Model phối đồ metadata đã có từ giai đoạn trước, train từ 11.645 outfit xthan Polyvore. Tái lập riêng bằng:

```bash
python -m scripts.train_metadata --download
```

Nó học tên/loại món, chưa được train bằng nhãn compatibility ảnh thật. AUC cũ trên 3.144 mẫu gốc/thay một món là 0,5514 (baseline màu 0,5108), cải thiện nhẹ. Xem [báo cáo metadata](docs/TRAINING_REPORT.md). Fashion Product Images không có nhãn outfit, nên không dùng nó để tạo kết quả compatibility giả. Không coi các mẫu thay món là chắc chắn phối xấu.

## Điểm gợi ý và giới hạn

Baseline v2: màu 25, phong cách 25, hoàn cảnh theo phong cách 25, thời tiết 15, họa tiết 10. Nếu ưu tiên trung tính: màu 20 + trung tính 5. Không dùng hai thuộc tính đã bỏ. Khi chọn ML metadata: tối đa 60 điểm learned + 40 điểm baseline rồi trừ lịch sử/đa dạng. Context v2 được ghi trong tên engine để phân biệt với lịch sử cũ.

Trùng outfit gần đây trừ 20, tỷ lệ món đã mặc trừ tối đa 10; có tùy chọn loại hẳn outfit đã mặc. Chọn tối đa 3 outfit bằng giảm trùng bộ đồ chính, phạt đa dạng tối đa 15. Chỉ đổi áo khoác không tính là outfit mới. Điểm có thể âm, chưa hiệu chuẩn và không đo vẻ đẹp khách quan.

Tìm kiếm giới hạn 50.000 tổ hợp đầu theo ID và báo khi chạm giới hạn. Nhãn thời tiết cho món do người dùng chọn, trống nghĩa chưa biết. Lọc cứng thời tiết cũng loại món chưa có nhãn. CV không đo chính xác độ ấm hay chống nước từ ảnh.

Chưa có AI agent, chatbot, ảnh đa món/segmentation ngữ nghĩa chuyên biệt hoặc model compatibility học từ ảnh outfit. Thêm quần áo mới không cần train lại model hoặc LLM. Phản hồi chỉ được lưu, chưa tự cập nhật trọng số.

## Kiểm thử và dữ liệu cục bộ

```bash
python -m unittest discover -v
```

Kiểm thử dùng DB/thư mục tạm, API mock; có kiểm tra ảnh thật từ tập test, nạp model offline, phân chia hash, tách màu tránh nền, luồng thêm ảnh → sửa thuộc tính → ID tự động → lưu, cấp ID đồng thời, ba thành phố, lỗi API, đồ đang giặt, thiếu món, mâu thuẫn và lịch sử. Chạy `scripts.download_models` trước để kiểm tra model ảnh. Kiểm thử tái tạo accuracy từ embedding cache chỉ chạy sau khi train lại và tạo cache; clone mới sẽ skip riêng kiểm thử đó. Cảnh báo `missing ScriptRunContext` từ Streamlit AppTest không phải lỗi test.

- `data/wardrobe.sqlite3`, `data/demo.sqlite3`: tủ và lịch sử.
- `data/uploads/`: ảnh riêng. `data/raw/`: dataset công khai, tách riêng.
- `artifacts/vision-v1/`: model ảnh và báo cáo; `artifacts/polyvore-metadata-v1/`: model phối đồ metadata.
- `wardrobe/`: storage, models, generation, scoring, recommender, weather, vision và UI hỗ trợ.
- `scripts/`: hai pipeline training tái lập.

Sao lưu bằng cách dừng app rồi copy toàn bộ `data/` (kể cả `-wal`/`-shm` nếu có) và `artifacts/`. Không chỉ copy SQLite trong lúc app đang ghi. `.gitignore` loại `.venv` và dữ liệu cá nhân khỏi Git.

Có thể đổi `WARDROBE_DATA_DIR`, `WARDROBE_MODEL_DIR`, `WARDROBE_VISION_DIR`, `WARDROBE_TIMEZONE`. Mặc định ngày theo `Asia/Ho_Chi_Minh`. App bind `127.0.0.1`, dành cho một người trên máy; chưa có đăng nhập, đồng bộ hoặc phân quyền nhiều người.
