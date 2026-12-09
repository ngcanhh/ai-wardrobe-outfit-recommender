# Lộ trình ML và agent

**Cập nhật 09/12/2026:** đã bổ sung nhận diện loại quần áo từ ảnh thật, dùng MobileNetV3 frozen + đầu phân loại được train. Xem [báo cáo CV](VISION_REPORT.md). Fashion Product Images dùng cho nhận diện loại đồ, không có nhãn outfit compatibility. Phần đánh giá ảnh khác với model metadata bên dưới; nhận diện ảnh đã triển khai, agent và compatibility học từ ảnh outfit vẫn chưa có.

**Cập nhật 18/11/2026:** đã tải metadata xthan Polyvore tại commit cố định, audit item ID/split, train logistic regression và tích hợp artifact vào app. Xem [báo cáo thực nghiệm](TRAINING_REPORT.md) và [JSON metric](training-report.json). Chưa có ảnh gốc hoặc image embeddings. Các mục dưới giữ phần khảo sát ngày 14/11 và thiết kế cho model ảnh/agent tiếp theo; không phải tuyên bố đã triển khai tất cả.

## 1. Chọn nguồn dữ liệu

| Nguồn | Vai trò và cấu trúc đã thấy trong tài liệu | Quyền sử dụng / khả năng tải / điều chưa xác minh |
| --- | --- | --- |
| [mvasil/fashion-compatibility](https://github.com/mvasil/fashion-compatibility) | Ưu tiên compatibility/FITB. Repo chứa implementation nghiên cứu, có liên kết dataset. | License code BSD-3-Clause không tự cấp quyền cho mọi ảnh. Repo dùng PyTorch cũ; không chạy nguyên môi trường cũ trong app. |
| [Dataset do tác giả dẫn trên Hugging Face](https://huggingface.co/datasets/mvasil/polyvore-outfits/tree/main) | Listing có `disjoint`, `nondisjoint`, `polyvore_item_metadata.json`; mirror hiện tại có thể khác đóng gói archive cũ. | Trang khai báo CC-BY-4.0 và gated: phải đăng nhập/chấp nhận điều kiện, chia sẻ thông tin tài khoản. Chưa truy cập nội dung file, tải ảnh hoặc xác nhận đầy đủ quyền ảnh; chưa hoàn thành audit. |
| [xthan/polyvore-dataset](https://github.com/xthan/polyvore-dataset) | Một phiên bản Polyvore khác: `{train,valid,test}_no_dup.json`, `set_id`, `items[].index`; câu hỏi dùng `SetID_ItemIndex`. | Repo Apache-2.0; quyền ảnh cần kiểm tra riêng. README báo URL ảnh cũ đã mất, dẫn mirror Kaggle không chính thức. Không giả định tải được chỉ vì có metadata; không trộn ID với mvasil. |
| [DeepFashion Attribute Prediction](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html) | Phân loại/nhận diện thuộc tính: category, attribute, bounding box, phân chia dữ liệu. Không mặc định có nhãn outfit compatibility. | [Điều khoản DeepFashion](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html) giới hạn nghiên cứu phi thương mại và phân phối lại. Trang benchmark nói bản Attribute Prediction không cần mật khẩu giải nén; chưa tải và kiểm tra ảnh. |
| [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) | Ứng viên khảo sát cho thuộc tính sản phẩm, không coi là nhãn phối đồ. | Trang không trả nội dung đọc được trong phiên khảo sát này; **chưa xác minh** license, schema cụ thể, số lượng file hay yêu cầu tài khoản. Cần xem trực tiếp Data/License, tải metadata mẫu và đối chiếu ảnh trước khi dùng. |

Model metadata hiện chọn **xthan Polyvore** vì metadata tải được trực tiếp, không trộn với mvasil. Với model ảnh tiếp theo vẫn ưu tiên khảo sát mvasil disjoint sau khi mở được quyền truy cập và xác minh ảnh thực tế; không dùng ID xthan để lấp ảnh thiếu từ mvasil.

## 2. Audit trước khi train

Định dạng legacy trong [loader chính thức của mvasil](https://raw.githubusercontent.com/mvasil/fashion-compatibility/master/polyvore_outfits.py) ánh xạ `(set_id, index)` trong câu hỏi sang `item_id`, rồi tra metadata theo `item_id` và thuộc tính `semantic_category`. Có `train.json`, `valid.json`, `test.json`, câu hỏi `compatibility_<split>.txt` và `fill_in_blank_<split>.json`. **Cần đối chiếu lại trên bản tải thực tế**; không giả định mirror hiện tại giữ nguyên layout legacy.

Đầu ra audit dự kiến là manifest JSON/CSV và báo cáo, bao gồm:

1. Nguồn, phiên bản/commit, split, ngày tải, điều khoản đã đọc và quyền truy cập ảnh. Không đưa dataset hoặc ảnh không được phép phân phối vào Git.
2. ID luôn là chuỗi; giữ namespace dataset/version. Ghi ánh xạ chính xác từ câu hỏi → set/index → item ID → metadata → file ảnh. Không ghép bằng vị trí dòng hoặc tự đoán tên file.
3. Kiểm tra ID trùng, tham chiếu mồ côi, thiếu ảnh, ảnh hỏng, category lạ, nhãn compatibility ngoài schema. Báo số lượng và tỷ lệ lỗi; không âm thầm bỏ mẫu.
4. Kiểm tra giao nhau item ID giữa train/valid/test và trùng nội dung ảnh bằng hash. Với split gọi là disjoint, xác minh thực sự không giao nhau; ảnh trùng khác ID cũng có thể gây leakage.
5. Lấy mẫu ảnh–metadata để xem thủ công: đúng món, đúng category, ảnh collage/background/phụ kiện. Lưu danh sách mẫu và quyết định xử lý.
6. Khóa manifest và checksums trước khi chạy thực nghiệm. Chọn subset khi cần theo seed và chỉ số rõ ràng; báo độ bao phủ để tránh đánh giá trên tập thuận lợi mà không nói.

## 3. Pipeline nhỏ, phù hợp MacBook

- Bắt đầu với subset đã audit; ảnh resize. Dùng backbone pretrained gọn như MobileNet hoặc ResNet18, đóng băng để trích embedding bằng CPU/MPS nếu phiên bản thư viện hỗ trợ. Chỉ cài PyTorch/torchvision ở Giai đoạn 2, sau khi kiểm tra Python và wheel phù hợp. Có thể dùng môi trường ML Python riêng với bản ổn định được các thư viện hỗ trợ.
- Trích màu từ vùng quần áo sau segmentation/crop/bounding box được kiểm tra. Crop vẫn có thể chứa nền; nếu mask kém phải đánh dấu độ tin cậy và bỏ đặc trưng màu khi cần. Không lấy màu trung bình toàn ảnh làm màu quần áo.
- Cache đặc trưng theo checksum ảnh + phiên bản backbone/preprocessing; món mới chỉ cần tính một embedding và thuộc tính, không train lại toàn bộ model.
- Model đầu tiên: pair features có xét loại đồ + gộp các cặp bằng mean/min, rồi logistic regression hoặc MLP nhỏ để chấm compatibility. Tách model compatibility chung khỏi bộ ưu tiên cá nhân; phản hồi một người dùng không phải nguồn học phối đồ duy nhất.
- Outfit có sẵn là tín hiệu tương thích yếu, không phải chân lý về thẩm mỹ. Có thể thay một món **cùng loại** để tạo mẫu đối chiếu; kiểm tra không tái tạo outfit có sẵn và ghi rõ nhãn tổng hợp có nhiễu. Không gọi mọi tổ hợp ngẫu nhiên là chắc chắn không hợp. Sampling chỉ dùng thông tin train.

Artifact cần lưu: weights, feature schema, mapping category, preprocessing/backbone version, hash manifest, seed, config, môi trường thư viện và metric trên validation. Chỉ nhận artifact tin cậy do dự án tạo; không tải và giải tuần tự hóa pickle/checkpoint không rõ nguồn.

## 4. So sánh công bằng với baseline

- Giữ riêng train/validation/test; tune hyperparameter trên validation, đóng băng lựa chọn trước khi chạy test. Ưu tiên báo cáo disjoint để kiểm tra món chưa gặp, và xác minh không dùng outfit/item test khi train hoặc tạo negative train.
- Cả model và baseline phải chạy trên **cùng manifest đánh giá**, cùng nhãn, cùng câu hỏi và cách xử lý thiếu đặc trưng. Chỉ số compatibility: ROC-AUC, có thể thêm PR-AUC khi nhãn lệch. FITB: accuracy chọn đáp án có điểm cao nhất trong cùng câu hỏi, xử lý hòa điểm được mô tả trước.
- Dataset thường thiếu phong cách, độ trang trọng và thời tiết như app. Không tự bịa thuộc tính để chạy baseline đầy đủ. Tạo baseline offline từ đặc trưng thực sự có, ví dụ semantic category + màu được audit, ghi rõ khác với baseline UI. Nếu phải giới hạn subset category phù hợp app, áp dụng cho cả hai và báo tỷ lệ giữ lại.
- Lưu seed cho split/subset/sampling/training; chạy nhiều seed khi có thể, báo trung bình/độ biến thiên. Xem thêm bootstrap theo outfit/query khi phù hợp, không coi các cặp trong cùng outfit là mẫu độc lập.
- Xem thủ công mẫu thắng/thua của cả hai bên, đặc biệt các negative tổng hợp có thể vẫn phối được. Báo giới hạn domain, thời điểm thời trang, nhãn yếu, phân phối người dùng và ảnh studio so với ảnh tủ cá nhân.
- Không coi AUC cao là model hiểu gu của mọi người; không biến logit hoặc raw score thành phần trăm ‘mặc đẹp’. Không lấy số trong paper làm số đạt được của dự án.

## 5. Tích hợp và agent

Thêm `TrainedScorer` triển khai cùng protocol với `BaselineScorer`. Kiểm tra feature schema và artifact trước khi tải. UI chỉ ghi **model đã train + phiên bản** khi load thành công; nếu fallback, phải ghi rõ baseline và nguyên nhân. Vẫn áp dụng lọc cứng và bộ tạo outfit trước scoring, nên model không thể gợi ý đồ không có hoặc đang giặt.

Sau khi baseline và ML đã có đánh giá thật, thêm agent với các tool giới hạn: đọc tủ, đọc lịch sử, chuẩn hóa Request, gọi recommender. Ví dụ “phối cho tôi đồ đi học với áo A01” → `occasion=school`, `required_id=A01`. Agent hỏi lại khi tham chiếu món mơ hồ hoặc yêu cầu mâu thuẫn, không tự tạo ID để trả lời. Những thay đổi tủ/lịch sử do agent phải được thiết kế thành thao tác rõ ràng cho người dùng.

Nhận diện ảnh trả thuộc tính dự đoán và mức độ tin cậy nếu được hiệu chuẩn; cho người dùng sửa trước khi lưu. Tủ được truy xuất từ SQLite tại lúc gọi tool; **không fine-tune LLM để ghi nhớ đồ cá nhân**. Việc thêm áo mới không yêu cầu train lại LLM hoặc compatibility model.
