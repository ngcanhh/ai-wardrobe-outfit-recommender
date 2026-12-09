"""Model selection and a small, transparent playground for the user."""
import json
from pathlib import Path

import streamlit as st

from wardrobe.models import Request, valid_structure
from wardrobe.scoring import BaselineScorer
from wardrobe.trained import TrainedScorer


@st.cache_resource(show_spinner=False)
def load_model(path: str, modified_ns: int) -> TrainedScorer:
    return TrainedScorer(Path(path))


def available_model(directory: Path):
    path = directory / "model.json"
    if not path.is_file():
        return None, "Chưa có model artifact. Chạy pipeline training trước khi chọn ML."
    try:
        return load_model(str(path), path.stat().st_mtime_ns), None
    except (OSError, ValueError, KeyError, ImportError) as error:
        return None, f"Không nạp được model; đang dùng baseline. Chi tiết: {error}"


def model_test_page(repo, directory: Path, model, render_item, show_title=True):
    if show_title:
        st.title("Thử model ML")
    if model is None:
        st.info("Chưa có model nạp thành công. Xem hướng dẫn training trong README.")
        return
    st.success(f"Model đã train thật: {model.name}")
    st.caption("Bộ xếp hạng outfit này học tên và loại món đồ trong Polyvore. Nhận diện ảnh là model CV riêng ở tab Nhận diện ảnh thật; không dùng accuracy nhận diện để đánh giá độ hợp outfit.")
    report_path = directory / "report.json"
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError):
        st.warning("Không đọc được báo cáo đánh giá; không hiển thị metric ước đoán.")
        report = None
    if report:
        metadata = report["metadata"]
        st.write(f"Đã train trên **{metadata['train_positive_outfits']:,} outfit gốc**, tổng **{metadata['train_examples']:,} mẫu** gồm các mẫu thay một món cùng loại. Validation/test giữ riêng, không trùng item ID theo kiểm tra metadata.")
        official = report["official_compatibility_subset"]
        fitb = report["official_fitb_subset"]
        rows = []
        contrastive = report["contrastive_evaluation"]["test"]
        if contrastive["n"] and contrastive["model_auc"] is not None:
            rows.append({"Bài đánh giá": "AUC · outfit gốc / thay một món · test giữ riêng",
                         "Số câu": contrastive["n"], "Model": round(contrastive["model_auc"], 4), "Baseline màu": round(contrastive["baseline_color_auc"], 4)})
        if official["n"] and official["model_auc"] is not None:
            rows.append({"Bài đánh giá": "Compatibility AUC · tập con benchmark chính thức",
                         "Số câu": official["n"], "Model": round(official["model_auc"], 4), "Baseline màu": round(official["baseline_color_auc"], 4)})
        if fitb["retained"]:
            rows.append({"Bài đánh giá": "Chọn món còn thiếu · accuracy · tập con chính thức",
                         "Số câu": fitb["retained"], "Model": round(fitb["model_accuracy"], 4), "Baseline màu": round(fitb["baseline_color_accuracy"], 4)})
        if rows:
            st.table(rows)
        if not fitb["retained"]:
            st.info("Chưa có điểm chọn món còn thiếu (FITB): không câu hỏi nào giữ đủ mọi lựa chọn sau bộ lọc loại đồ hiện tại. Không tạo số accuracy thay thế.")
        st.caption("Chỉ giữ câu hỏi mà mọi món thuộc loại app hỗ trợ và tạo outfit hợp lệ; không bỏ phụ kiện khỏi câu hỏi rồi giữ nhãn cũ. Đây là kết quả tập con, không phải điểm toàn bộ Polyvore. Baseline offline chỉ dùng màu thật sự xuất hiện trong tên món, khác baseline UI đầy đủ.")
        if official["n"] < 100:
            st.caption(f"Tập con chính thức chỉ có {official['n']} câu, quá nhỏ để kết luận mạnh. Hãy ưu tiên xem cả kết quả test gốc/thay một món và kiểm tra outfit thực tế.")
        st.warning("Nhãn incompatibility có thể chứa tổ hợp vẫn phối được. Metric không chứng minh model biết gu cá nhân hoặc đánh giá khách quan ‘mặc đẹp’. Điểm trong app còn kết hợp quy tắc hoàn cảnh/thời tiết.")
        with st.expander("Xem audit, cấu hình và kết quả đầy đủ"):
            st.json(report)
    st.subheader("Thử với đồ trong tủ của bạn")
    items = repo.list_items()
    if not items:
        st.info("Mở Tủ đồ → Thêm món để tải ảnh và nhập thuộc tính, hoặc chuyển sang Demo giả lập.")
    else:
        by_id = {item.id: item for item in items}
        with st.form("test-my-outfit"):
            ids = st.multiselect("Các món muốn kiểm tra", list(by_id), format_func=lambda key: f"{key} · {by_id[key].name}")
            if st.form_submit_button("So sánh model với baseline"):
                outfit = tuple(by_id[key] for key in ids)
                if not valid_structure(outfit):
                    st.error("Chọn áo + quần/váy + giày, hoặc đầm + giày; có thể thêm một áo khoác.")
                elif any(item.status != "clean" for item in outfit):
                    st.error("Có món đang giặt/không khả dụng. Chỉ kiểm tra outfit đang có thể mặc.")
                else:
                    for column, item in zip(st.columns(len(outfit)), outfit):
                        with column:
                            render_item(item, compact=True)
                    request = Request()
                    learned = model.score(outfit, request)
                    baseline = BaselineScorer().score(outfit, request)
                    st.table([{"Bộ chấm": model.name, "Điểm ưu tiên": round(learned.total, 1)},
                              {"Bộ chấm": "Baseline quy tắc", "Điểm ưu tiên": round(baseline.total, 1)}])
                    st.caption("Hai thang điểm chưa hiệu chuẩn để so độ đẹp với nhau. Đây là kiểm tra từng outfit, chưa trừ lặp lịch sử/đa dạng và chưa áp dụng thời tiết. Hãy dùng trang Phối đồ để thử xếp hạng thật.")
    examples_path = directory / "examples.json"
    if examples_path.is_file():
        st.subheader("Xem mẫu test từ dữ liệu thật")
        examples = json.loads(examples_path.read_text())
        if examples:
            index = st.selectbox("Mẫu test giữ riêng", range(len(examples)), format_func=lambda index: f"Mẫu {index + 1}")
            sample = examples[index]
            st.table([{"Loại": item["category"], "Tên từ Polyvore": item["name"]} for item in sample["items"]])
            st.write("Nhãn nguồn: " + ("outfit tương thích theo dataset" if sample["source_label"] else "outfit đối chiếu không tương thích theo dataset (nhãn có nhiễu)"))
            st.caption(f"Margin model: {sample['model_margin']:.3f} · baseline màu: {sample['baseline_color_score']:.3f}. Đây là metadata thật; nguồn này không kèm ảnh tải được.")
