"""Photo upload/review and real held-out CV samples, all processed locally."""
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import streamlit as st

from wardrobe.catalog import CATEGORIES, COLORS
from wardrobe.images import normalize_image
from wardrobe.vision import VisionModel, VisionPrediction

LABELS = {**CATEGORIES, "other": "Khác / không phải quần áo hỗ trợ"}


@st.cache_resource(show_spinner=False)
def _load(directory: str, modified: int, backbone_modified: int):
    return VisionModel(Path(directory))


def available_vision(directory: Path):
    try:
        path = directory / "model.json"
        backbone = directory / "backbone.pth"
        if not path.is_file() or not backbone.is_file():
            return None, "Chưa có model ảnh. Bạn vẫn có thể thêm ảnh và chọn thuộc tính bằng tay."
        import cv2  # validate optional native runtime before claiming photo support
        return _load(str(directory), path.stat().st_mtime_ns, backbone.stat().st_mtime_ns), None
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
        return None, f"Chưa nạp được nhận diện ảnh: {error}. Có thể nhập thuộc tính bằng tay."


@st.cache_data(show_spinner=False, max_entries=16)
def analyse_photo(raw: bytes, model_fingerprint: str, _model) -> VisionPrediction:
    return _model.predict(Image.open(BytesIO(raw)).convert("RGB"))


def show_prediction(prediction: VisionPrediction, detailed=False):
    st.success(f"Loại đề xuất: {LABELS[prediction.category]}"
               + (f" · Màu đề xuất: {COLORS[prediction.primary_color]}" if prediction.primary_color else ""))
    if prediction.warning:
        st.warning(prediction.warning)
    st.caption("Đây là dự đoán để bạn kiểm tra, không tự lưu. Model được train bằng ảnh sản phẩm thật; ảnh nền phức tạp hoặc nhiều món có thể nhận sai.")
    with st.expander("Kiểm tra vùng lấy màu và các dự đoán khác", expanded=detailed):
        if prediction.mask_preview:
            st.image(prediction.mask_preview, caption="Vùng tiền cảnh dùng để lấy màu. Nếu còn mặt/người/nền, hãy sửa màu bằng tay.", width=240)
        st.table([{"Loại": LABELS[label], "Điểm model (chưa hiệu chuẩn)": round(value, 3)} for label, value in prediction.alternatives])
        st.caption("Điểm phân loại loại đồ, không phải xác suất mặc đẹp. Tách tiền cảnh GrabCut là thuật toán riêng, không phải model hiểu từng vùng quần áo.")


def vision_test_page(model, directory: Path):
    st.subheader("Nhận diện ảnh quần áo")
    if model is None:
        st.info("Chưa có model ảnh được nạp. Xem hướng dẫn train trong README.")
        return
    st.caption("Ảnh được xử lý trên máy. Chụp một món, trải phẳng hoặc treo, nền đơn giản và đủ sáng để có kết quả tốt hơn.")
    uploaded = st.file_uploader("Thử ảnh của bạn", type=["jpg", "jpeg", "png", "webp"], key="vision-test-upload")
    if uploaded:
        try:
            raw = normalize_image(uploaded.getvalue())
            st.image(raw, width=240)
            with st.spinner("Đang nhận diện ảnh…"):
                prediction = analyse_photo(raw, model.fingerprint, model)
            show_prediction(prediction, detailed=True)
        except (ValueError, RuntimeError, OSError) as error:
            st.error(f"Chưa phân tích được ảnh: {error}")
    try:
        report = json.loads((directory / "report.json").read_text())
    except (OSError, ValueError):
        st.info("Chưa đọc được báo cáo đánh giá ảnh; không hiển thị metric ước đoán.")
        return
    with st.expander("Kết quả train/test ảnh thật"):
        st.write(f"{report['audit']['retained']:,} ảnh sản phẩm thật, chia train/validation/test theo ID và hash ảnh, seed 42.")
        st.table([{"Bộ nhận diện": "MobileNetV3 + đầu phân loại đã train", "Accuracy test": round(report["test_accuracy"], 4), "Macro F1 test": round(report["test_macro_f1"], 4)},
                  {"Bộ nhận diện": "Baseline chọn lớp phổ biến nhất", "Accuracy test": round(report["majority_baseline_accuracy"], 4), "Macro F1 test": round(report["majority_baseline_macro_f1"], 4)}])
        st.caption("Đánh giá nhận diện loại đồ trên ảnh studio nhỏ. Không phải điểm compatibility outfit; chưa đo chất lượng trên ảnh tủ cá nhân có nền phức tạp.")
        st.json(report)
    try:
        gallery = json.loads((directory / "test-gallery.json").read_text())
    except (OSError, ValueError):
        st.info("Chưa có gallery ảnh test được nạp.")
        return
    if gallery:
        st.subheader("Ảnh thật từ tập test giữ riêng")
        index = st.selectbox("Chọn ảnh test", range(len(gallery)), format_func=lambda i: f"{LABELS[gallery[i]['label']]} · {gallery[i]['id']}")
        sample = gallery[index]
        raw = (directory / sample["filename"]).read_bytes()
        st.image(raw, width=200, caption=f"Nhãn nguồn: {LABELS[sample['label']]} · ID {sample['id']} · không thuộc tủ cá nhân")
        show_prediction(analyse_photo(raw, model.fingerprint, model))
    st.caption("Ảnh train/test: Fashion Product Images (Small), Param Aggarwal; mirror ashraq trên Hugging Face. License nguồn khai báo MIT. Không dùng ảnh riêng của bạn để train.")
