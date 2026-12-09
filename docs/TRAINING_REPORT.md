# Báo cáo model metadata đầu tiên

Đã chạy training thực ngày 18/11/2026. Model: `polyvore-metadata-v1-c1-seed42`. Đây là thực nghiệm ban đầu, chưa phải hệ thống nhận diện ảnh hay model phối đồ đã đạt chất lượng cao.

## Nguồn và kiểm tra

- Repository tác giả: https://github.com/xthan/polyvore-dataset
- Commit: `ba8aa71b6589e8920d172a8b5df84746be724d00`.
- SHA256 archive: `37c36efc67cabdaa58f2d73cbc1c5143d87f9918ff3d4da20e271e40c89e902b`.
- Archive tải thật: 8.412.072 byte, chỉ chứa 3 split metadata JSON, câu hỏi compatibility và FITB. Đọc các member được chỉ định, không extract đường dẫn tar tùy ý.
- `set_id + items[].index` ánh xạ tới item; lấy `tid` từ URL ảnh làm item ID. Tên/loại dùng làm feature, ID chỉ phục vụ kiểm tra tách tập và chống trùng.
- Kiểm tra loại đồ theo bảng `category_id.txt`; loại phụ kiện/nhóm app chưa hỗ trợ. Bỏ outfit không đúng cấu trúc, metadata tên/ID thiếu, tổ hợp trùng. Các bộ đếm đầy đủ nằm trong [JSON report](training-report.json).
- Nhóm item được hỗ trợ không trùng ID giữa ba split: train/valid, train/test, valid/test đều bằng 0. Không kiểm tra được trùng ảnh khác ID vì không có ảnh.
- Repo có Apache-2.0 LICENSE; không coi đó là quyền mặc định với mọi ảnh. Không tải hay phân phối mirror ảnh không chính thức. Thực nghiệm này dùng metadata công khai cục bộ cho mục đích học tập.

| Split | Outfit nguồn | Outfit hợp lệ đã giữ | Mẫu gốc + thay một món |
| --- | ---: | ---: | ---: |
| Train | 17.316 | 11.645 | 23.290 |
| Validation | 1.497 | 761 | 1.522 |
| Test | 3.076 | 1.572 | 3.144 |

## Cách học

Logistic regression học feature tương tác giữa các cặp tên/loại món và màu nhận ra trong tên. FeatureHasher 65.536 chiều; không sử dụng item/outfit ID, giá, lượt thích, tên outfit hoặc split label. Khi dùng với tủ cá nhân, màu và họa tiết nhập tay bổ sung cho tên món. Tên tiếng Việt được chuẩn hóa một phần bằng từ điển nhỏ; vẫn có lệch phân phối so với tên sản phẩm tiếng Anh trong Polyvore.

Mỗi outfit gốc được thay đúng một món bằng một món khác cùng loại, lấy từ pool trong cùng split. Loại các mẫu giữ nguyên, trùng outfit gốc đã biết hoặc lặp mẫu đối chiếu. **Mẫu thay món là nhãn đối chiếu có nhiễu**, không phải bằng chứng tổ hợp đó mặc xấu. Không học từ tủ hoặc ảnh riêng của người dùng.

Seed = 42. C thử trên validation: 1 → AUC 0,556658; 10 → 0,546531; 100 → 0,535512. Chọn C=1 trước khi đánh giá test. Python 3.15.2, NumPy 2.5.4, scikit-learn 1.9.1; chi tiết môi trường bổ sung nằm cạnh artifact.

## Kết quả thật

| Tập đánh giá | Số mẫu | AUC model | AUC baseline màu |
| --- | ---: | ---: | ---: |
| Validation gốc/thay một món | 1.522 | 0,556658 | 0,504699 |
| Test gốc/thay một món | 3.144 | 0,551372 | 0,510752 |
| Compatibility chính thức, tập con đúng cấu trúc app | 38 | 0,701538 | 0,506154 |

Baseline offline tính trung bình hợp màu từ các từ màu thực sự có trong tên; thiếu màu dùng giá trị trung tính 0,5. Cả hai hệ thống đánh giá cùng mẫu. Không bịa thuộc tính phong cách/thời tiết để áp dụng baseline UI đầy đủ; vì thế baseline offline khác baseline trong app.

Tập compatibility gốc có 7.076 câu, giữ 38 (25 nhãn 1, 13 nhãn 0): 6.978 câu có món chưa hỗ trợ/thiếu metadata, 59 không đúng cấu trúc app, 1 trùng. **Không bỏ phụ kiện khỏi một câu hỏi test rồi giữ nhãn không tương thích**, vì phụ kiện bị bỏ có thể chính là món làm thay đổi nhãn. Do tập con quá nhỏ, 0,70 không đại diện cho toàn bộ benchmark hay chất lượng thực tế.

FITB gốc có 3.076 câu nhưng không câu nào giữ được đầy đủ câu hỏi và mọi đáp án dưới bộ lọc hiện tại. Accuracy là `null`: chưa đánh giá được, không tạo điểm giả hoặc tự gọi bài thay thế là benchmark gốc.

## Cách hiểu và giới hạn

Kết quả chính 0,5514 chỉ cao hơn 0,5 và baseline màu một chút. Chưa có khoảng tin cậy, nhiều seed hoặc đánh giá thủ công có hệ thống; không kết luận model đủ tốt cho stylist cá nhân. Các món trong outfit gốc chỉ là tín hiệu tương thích yếu, dữ liệu thời trang cũ và có thiên lệch. Không có ảnh nên không xác minh được nội dung ảnh–metadata, không có đặc trưng dáng/vải/hình ảnh. Tên và nhãn thủ công của tủ cá nhân có thể rất khác dữ liệu sản phẩm.

Trong app, phần learned được đổi từ margin sang thang tối đa 60 điểm rồi cộng tối đa 40 điểm baseline; sau đó áp dụng lịch sử/đa dạng. AUC trên là của classifier metadata riêng, **chưa đánh giá công thức ghép 60/40 của app**. Điểm không phải xác suất mặc đẹp, không phải kết quả hiệu chuẩn. Người dùng có thể đổi về baseline, kiểm tra trực tiếp outfit và lưu phản hồi.

## Tái lập và thử

```bash
source .venv/bin/activate
python -m scripts.train_metadata --download
python -m unittest discover -v
python -m streamlit run app.py
```

Model, metric và mẫu test nằm trong `artifacts/polyvore-metadata-v1/`; app nạp trọng số số học JSON, không nạp pickle từ Internet. Trong app chọn **Thử model ML** để xem mẫu thật hoặc chấm các món trong tủ. Trang **Phối đồ** dùng model để xếp hạng nếu đã chọn ML, vẫn loại đồ không khả dụng và giữ món bắt buộc.
