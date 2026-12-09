"""Run with: python -m streamlit run app.py"""
from collections import Counter
from hashlib import sha256
import html
import json
import os
from pathlib import Path
from uuid import uuid4

import streamlit as st

from wardrobe.catalog import CATEGORIES, COLORS, COLOR_HEX, OCCASIONS, PATTERNS, STATUSES, STYLES, WEATHERS
from wardrobe.clock import today
from wardrobe.demo import demo_items
from wardrobe.images import normalize_image, save_image
from wardrobe.models import Item, Request
from wardrobe.ml_ui import available_model, model_test_page
from wardrobe.recommender import recommend
from wardrobe.scoring import BaselineScorer
from wardrobe.storage import Repository
from wardrobe.weather import CurrentWeather
from wardrobe.weather_ui import weather_caption, weather_panel
from wardrobe.vision_ui import analyse_photo, available_vision, show_prediction, vision_test_page

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("WARDROBE_DATA_DIR", ROOT / "data"))
UPLOADS = DATA / "uploads"
MODEL_DIR = Path(os.environ.get("WARDROBE_MODEL_DIR", ROOT / "artifacts/polyvore-metadata-v1"))
VISION_DIR = Path(os.environ.get("WARDROBE_VISION_DIR", ROOT / "artifacts/vision-v1"))
FEEDBACK = {None: "Chưa đánh giá", 1: "Thích", 0: "Bình thường", -1: "Không thích"}

st.set_page_config(page_title="AI Wardrobe · Tủ đồ của bạn", page_icon="👕", layout="wide")
st.markdown("""<style>
    .block-container {max-width: 1240px; padding-top: 4.8rem;}
    h1, h2, h3 {letter-spacing: -.035em;}
    [data-testid="stMetric"] {background: #EFEEE8; border-radius: 12px; padding: 14px 18px;}
    .wardrobe-cover {height: 138px; border-radius: 10px; display: flex; align-items: center;
        justify-content: center; font-size: 42px; border: 1px solid #20342a12; margin-bottom: 12px;}
    .eyebrow {font-size: 12px; letter-spacing: .15em; color: #57735F; font-weight: 600;}
</style>""", unsafe_allow_html=True)


def flash(message: str):
    st.session_state["flash"] = message
    st.rerun()


def option(label, values, current=None, **kwargs):
    keys = list(values)
    return st.selectbox(label, keys, index=keys.index(current) if current in keys else 0,
                        format_func=lambda key: values[key], **kwargs)


def show_item(item: Item, compact=False):
    if item.image_name and (UPLOADS / item.image_name).is_file():
        st.image(str(UPLOADS / item.image_name), width="stretch")
    else:
        icons = {"top": "👕", "pants": "👖", "skirt": "▱", "dress": "👗", "shoes": "👟", "jacket": "🧥"}
        # Only trusted catalog colors and symbols are interpolated here.
        st.markdown(f'<div class="wardrobe-cover" style="background:{COLOR_HEX[item.primary_color]}25">{icons[item.category]}</div>', unsafe_allow_html=True)
        st.caption("Chưa có ảnh · biểu tượng minh họa")
    st.markdown(f"**{html.escape(item.id)} · {html.escape(item.name)}**")
    st.caption(f"{CATEGORIES[item.category]} · {COLORS[item.primary_color]}"
               + (f" / {COLORS[item.secondary_color]}" if item.secondary_color else ""))
    if not compact:
        st.caption(PATTERNS[item.pattern])
        st.caption(" · ".join(STYLES[value] for value in item.styles))
        st.caption(STATUSES[item.status])


def wardrobe_fingerprint(repo: Repository) -> str:
    value = {"items": [item.to_dict() for item in repo.list_items()],
             "history": [{"ids": wear.item_ids, "date": str(wear.worn_on)} for wear in repo.wear_history()],
             "today": str(today())}
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def item_form(repo: Repository, existing: Item | None = None, vision_model=None):
    generation = st.session_state.get("new-item-generation", 0)
    identity = existing.id if existing else f"new-{generation}"
    photo = st.file_uploader("Ảnh quần áo · tối đa 8 MB", type=["jpg", "jpeg", "png", "webp"], key=f"photo-{identity}")
    prediction = None
    raw = None
    if photo:
        try:
            raw = normalize_image(photo.getvalue())
            st.image(raw, width=240, caption="Ảnh sẽ được lưu trên máy")
            if vision_model:
                with st.spinner("Đang nhận diện loại đồ và tìm màu trên vùng tiền cảnh…"):
                    prediction = analyse_photo(raw, vision_model.fingerprint, vision_model)
                show_prediction(prediction)
            else:
                st.info("Chưa có nhận diện ảnh; bạn vẫn có thể chọn loại và màu bằng tay.")
        except (ValueError, RuntimeError, OSError) as error:
            st.error(f"Chưa đọc được ảnh: {error}")
            return
    elif existing and existing.image_name and (UPLOADS / existing.image_name).is_file():
        st.image(str(UPLOADS / existing.image_name), width=180, caption="Ảnh hiện tại")
    suggested_category = prediction.category if prediction and prediction.category in CATEGORIES else None
    suggested_color = prediction.primary_color if prediction else None
    category_default = suggested_category if raw else existing.category if existing else None
    color_default = suggested_color if raw else existing.primary_color if existing else None
    name_default = existing.name if existing else (f"{CATEGORIES[suggested_category]} {COLORS.get(suggested_color, '')}".strip() if suggested_category else "")
    # New photo → new widget namespace; previous manual corrections remain stable
    # on ordinary reruns, and a different photo receives fresh suggestions.
    revision = sha256(raw).hexdigest()[:12] if raw else sha256(json.dumps(existing.to_dict(), sort_keys=True).encode()).hexdigest()[:12] if existing else "empty"
    with st.form(f"item-{identity}-{revision}"):
        st.text_input("Mã quần áo", value=existing.id if existing else "Tự tạo khi lưu: A / Q / V / D / G / K", disabled=True)
        name = st.text_input("Tên món đồ", value=name_default, max_chars=120)
        left, right = st.columns(2)
        with left:
            category = option("Loại đồ", {None: "Chọn loại đồ", **CATEGORIES}, category_default)
            primary = option("Màu chính", {None: "Chọn màu chính", **COLORS}, color_default)
        with right:
            status = option("Trạng thái", STATUSES, existing.status if existing else "clean")
            styles = st.multiselect("Phong cách", list(STYLES), default=list(existing.styles) if existing else ["casual"], format_func=STYLES.get)
        with st.expander("Thuộc tính bổ sung"):
            secondary_default = prediction.secondary_color if raw and prediction else existing.secondary_color if existing and not raw else None
            secondary = option("Màu phụ", {None: "Không có", **COLORS}, secondary_default)
            pattern = option("Họa tiết", PATTERNS, existing.pattern if existing else "solid")
            weather = st.multiselect("Thời tiết phù hợp", list(WEATHERS), default=list(existing.weather) if existing else [], format_func=WEATHERS.get, help="Để trống nếu chưa biết. Model ảnh không đo được độ ấm hay khả năng chống nước.")
            notes = st.text_area("Ghi chú", value=existing.notes if existing else "", max_chars=2000)
            remove_photo = st.checkbox("Gỡ ảnh hiện tại", disabled=not existing or not existing.image_name)
        if st.form_submit_button("Lưu thay đổi" if existing else "Thêm vào tủ", type="primary"):
            try:
                if category is None or primary is None:
                    raise ValueError("Hãy kiểm tra và chọn loại đồ, màu chính trước khi lưu.")
                vision = existing.vision if existing and not raw and not remove_photo else None
                if prediction:
                    vision = {"model_id": prediction.model_id, "category": prediction.category,
                              "suggestions": list(prediction.alternatives), "primary_color": prediction.primary_color,
                              "foreground_fraction": prediction.foreground_fraction}
                attributes = dict(name=name.strip(), category=category, primary_color=primary, secondary_color=secondary,
                                  pattern=pattern, styles=tuple(styles), weather=tuple(weather), status=status,
                                  notes=notes.strip(), image_name=None if remove_photo else existing.image_name if existing else None, vision=vision)
                # Validate first; only then persist photo and generate an ID.
                Item.from_dict({**attributes, "id": existing.id if existing else "VALIDATE"})
                if raw:
                    attributes["image_name"] = save_image(photo.getvalue(), UPLOADS)
                if existing:
                    item = Item.from_dict({**attributes, "id": existing.id})
                    repo.update_item(item)
                else:
                    item = repo.add_item_auto(attributes)
                    st.session_state["new-item-generation"] = generation + 1
                flash(f"Đã lưu {item.id} · {item.name}.")
            except ValueError as error:
                st.error(str(error))


def wardrobe_page(repo: Repository, vision_model=None):
    st.title("Tủ đồ của bạn")
    st.write("Thêm ảnh quần áo thật của bạn, nhập thuộc tính và theo dõi món nào đang có thể mặc.")
    st.caption("Tải ảnh một món để AI đề xuất loại đồ và màu. Bạn kiểm tra trước khi lưu; mã quần áo được tạo tự động. Ảnh cá nhân không gửi lên API và không dùng để train.")
    items = repo.list_items()
    browse, add, edit = st.tabs(["Bộ sưu tập", "Thêm món", "Sửa / xóa"])
    with browse:
        a, b, c = st.columns(3)
        category = option("Lọc loại đồ", {None: "Tất cả loại đồ", **CATEGORIES}, key="browse-category")
        with a:
            search = st.text_input("Tìm tên hoặc ID", key="browse-search")
        with b:
            status = option("Lọc trạng thái", {None: "Tất cả trạng thái", **STATUSES}, key="browse-status")
        with c:
            st.caption(f"{len(items)} món trong tủ · {sum(item.status == 'clean' for item in items)} món có thể mặc")
        visible = [item for item in items if (not category or item.category == category)
                   and (not status or item.status == status)
                   and (not search or search.casefold() in f"{item.id} {item.name}".casefold())]
        only_photos = st.checkbox("Chỉ xem món có ảnh thật")
        if only_photos:
            visible = [item for item in visible if item.image_name and (UPLOADS / item.image_name).is_file()]
        if not visible:
            st.info("Chưa có món phù hợp. Thêm đồ tại tab ‘Thêm món’, hoặc mở Demo giả lập trong thanh bên.")
        counts = Counter(item_id for wear in repo.wear_history() for item_id in wear.item_ids)
        for offset in range(0, len(visible), 3):
            for column, item in zip(st.columns(3), visible[offset:offset + 3]):
                with column, st.container(border=True):
                    show_item(item)
                    st.caption(f"Đã mặc {counts[item.id]} lần")
    with add:
        item_form(repo, vision_model=vision_model)
    with edit:
        if items:
            chosen = st.selectbox("Chọn món cần sửa", items, format_func=lambda item: f"{item.id} · {item.name}", key="edit-item")
            item_form(repo, chosen, vision_model)
            with st.expander("Xóa món khỏi tủ"):
                st.caption("Lịch sử cũ vẫn giữ tên, thuộc tính và ảnh tại thời điểm lưu. File ảnh được giữ để lịch sử còn hiển thị.")
                confirmed = st.checkbox(f"Xóa {chosen.id} khỏi tủ", key=f"delete-confirm-{chosen.id}")
                if st.button("Xóa món", disabled=not confirmed, key=f"delete-{chosen.id}"):
                    repo.delete_item(chosen.id)
                    flash(f"Đã xóa {chosen.id}.")
        else:
            st.info("Thêm ít nhất một món để chỉnh sửa.")


def request_form(items: list[Item], result_key: str, use_api: bool = False,
                 reading: CurrentWeather | None = None) -> Request | None:
    labels = {item.id: f"{item.id} · {item.name} ({STATUSES[item.status]})" for item in items}
    with st.form("recommend-request"):
        a, b, c = st.columns(3)
        with a:
            occasion = option("Bạn mặc đi đâu?", OCCASIONS, "school")
            if use_api:
                weather = reading.tag if reading else None
                st.text_input("Thời tiết từ API", value=WEATHERS.get(weather, "Chưa có dữ liệu"), disabled=True)
            else:
                weather = option("Thời tiết nhập tay", {None: "Chưa xác định", **WEATHERS})
            style = option("Phong cách mong muốn", {None: "Linh hoạt", **STYLES})
        with b:
            required = option("Món bắt buộc", {None: "Không bắt buộc", **labels})
            silhouette = option("Cấu trúc outfit", {"any": "Linh hoạt", "separates": "Áo + quần/váy + giày", "dress": "Đầm + giày"})
            layer = option("Áo khoác", {"none": "Không dùng", "optional": "Có thể thêm", "required": "Bắt buộc có"}, "optional" if weather == "cold" else "none")
        with c:
            neutrals = st.checkbox("Ưu tiên màu trung tính", help="Sở thích mềm; không loại bỏ các màu khác.")
            avoid = st.checkbox("Không lặp outfit gần đây", help="Loại outfit trùng toàn bộ ID. Nếu tắt, chỉ giảm điểm.")
            days = st.number_input("Khoảng lịch sử (ngày)", min_value=1, max_value=90, value=7)
        with st.expander("Điều kiện bắt buộc bổ sung"):
            excluded = st.multiselect("Không dùng các món này", list(labels), format_func=labels.get)
            strict_weather = st.checkbox("Chỉ dùng món có nhãn khớp thời tiết", help="Món chưa có nhãn cũng bị loại. Cần chọn thời tiết ở trên.")
        submitted = st.form_submit_button("Tìm outfit cho tôi →", type="primary")
        if submitted:
            try:
                if use_api and (reading is None or not reading.is_fresh()):
                    raise ValueError("Chưa có thời tiết API hợp lệ. Hãy lấy/cập nhật thời tiết hoặc chuyển sang Nhập tay.")
                return Request(occasion=occasion, weather=weather, desired_style=style, required_id=required,
                               excluded_ids=tuple(excluded), silhouette=silhouette, layer_mode=layer,
                               prefer_neutrals=neutrals, avoid_recent=avoid, recent_days=int(days),
                               strict_weather=strict_weather,
                               weather_context=reading.context() if use_api and reading else None)
            except ValueError as error:
                st.session_state.pop(result_key, None)
                st.error(str(error))
    return None


def recommend_page(repo: Repository, mode: str, scorer):
    st.markdown('<div class="eyebrow">PHỐI ĐỒ TỪ TỦ CỦA BẠN</div>', unsafe_allow_html=True)
    st.title("Hôm nay, mặc gì?")
    st.write("Khám phá cách phối từ tủ đồ của bạn — với lý do rõ ràng cho từng gợi ý.")
    st.button("＋ Thêm quần áo và ảnh vào tủ", on_click=lambda: st.session_state.update(page="Tủ đồ"))
    st.caption("Gợi ý bằng ML metadata · thử nghiệm" if scorer.name.startswith("polyvore") else "Gợi ý bằng quy tắc")
    items = repo.list_items()
    a, b, c = st.columns(3)
    a.metric("Món trong tủ", len(items))
    b.metric("Sẵn sàng để mặc", sum(item.status == "clean" for item in items))
    c.metric("Lần mặc đã lưu", len(repo.wear_history()))
    st.subheader("Một chút về ngày của bạn")
    if not items:
        st.info("Tủ còn trống. Chọn ‘Tủ đồ’ để thêm áo + quần/váy + giày hoặc đầm + giày. Có thể chuyển sang Demo giả lập để thử ngay.")
    key = f"result-{mode}"
    use_api, reading = weather_panel(key)
    request = request_form(items, key, use_api, reading)
    if request:
        result = recommend(items, request, repo.wear_history(), scorer=scorer, today=today())
        st.session_state[key] = {"result": result, "request": request,
                                 "fingerprint": wardrobe_fingerprint(repo), "token": uuid4().hex, "engine": scorer.name}
    saved = st.session_state.get(key)
    if not saved:
        return
    if saved.get("engine", "baseline-rules-v1") != scorer.name:
        st.info("Bạn đã đổi bộ gợi ý. Hãy tạo lại outfit để so sánh kết quả.")
        return
    saved_weather_context = getattr(saved["request"], "weather_context", None)
    if (use_api != bool(saved_weather_context)
            or use_api and (reading is None or reading.context() != saved_weather_context)):
        st.info("Nguồn hoặc dữ liệu thời tiết đã thay đổi. Hãy lấy thời tiết hợp lệ và tạo lại gợi ý trước khi lưu.")
        return
    stale = saved["fingerprint"] != wardrobe_fingerprint(repo)
    if stale:
        st.warning("Tủ đồ hoặc lịch sử mặc đã thay đổi. Hãy bấm ‘Tìm outfit cho tôi’ để cập nhật gợi ý trước khi lưu.")
        return
    result = saved["result"]
    for message in result.messages:
        st.info(message)
    if not result.outfits:
        return
    st.subheader("Gợi ý dành cho bạn")
    request = saved["request"]
    st.caption(f"{OCCASIONS[request.occasion]} · {WEATHERS.get(request.weather, 'Chưa chọn thời tiết')} · Đã xét {result.candidate_count} tổ hợp · {request.recent_days} ngày lịch sử")
    if saved_weather_context:
        st.caption(weather_caption(saved_weather_context))
    st.caption("Điểm ưu tiên từ bộ đang chọn, sau phạt lặp và đa dạng; có thể âm. Chưa hiệu chuẩn, không phải xác suất hay thước đo khách quan về mặc đẹp.")
    for rank, outfit in enumerate(result.outfits, 1):
        with st.container(border=True):
            st.subheader(f"{rank:02d} · Outfit {' + '.join(item.id for item in outfit.items)}")
            st.markdown(f"**Điểm ưu tiên: {outfit.score:.1f}** · `{outfit.engine}`")
            for column, item in zip(st.columns(len(outfit.items)), outfit.items):
                with column:
                    show_item(item, compact=True)
            for reason in outfit.reasons:
                st.write("• " + reason)
            with st.expander("Xem thành phần điểm"):
                st.table([{"Thành phần": label, "Điểm": round(value, 2)} for label, value in outfit.components.items()])
            token = f"{saved['token']}-{rank}"
            if st.session_state.get(f"logged-{token}"):
                st.success("Đã lưu. Bạn có thể sửa phản hồi hoặc ngày mặc tại Lịch sử.")
                continue
            with st.form(f"feedback-{token}"):
                a, b, c = st.columns(3)
                with a:
                    feedback = option("Cảm nhận của bạn", FEEDBACK)
                with b:
                    worn = st.checkbox("Tôi đã mặc outfit này")
                with c:
                    worn_on = st.date_input("Ngày mặc (nếu đã mặc)", value=today(), max_value=today())
                note = st.text_input("Ghi chú phản hồi", max_chars=2000)
                if st.form_submit_button("Lưu phản hồi / lần mặc"):
                    try:
                        repo.save_log(outfit, request, feedback, note, worn_on if worn else None, token)
                        st.session_state[f"logged-{token}"] = True
                        # A wear changes ranking; invalidate results on the following rerun.
                        flash("Đã lưu lịch sử. Tạo gợi ý mới để tính cả lần mặc vừa lưu." if worn else "Đã lưu phản hồi; phản hồi chưa tự huấn luyện model.")
                    except ValueError as error:
                        st.error(str(error))


def history_page(repo: Repository):
    st.title("Những lần đã mặc & phản hồi")
    st.write("Chỉ các bản ghi có ngày mặc mới ảnh hưởng đến việc hạn chế lặp. Phản hồi được lưu để dùng cho cá nhân hóa ở giai đoạn sau.")
    logs = repo.list_logs()
    if not logs:
        st.info("Chưa có lịch sử. Lưu một lần mặc hoặc cảm nhận từ trang Phối đồ.")
    for entry in logs:
        names = " + ".join(item.id for item in entry["items"])
        label = f"{entry['worn_on'] or 'Chưa mặc'} · {names} · {FEEDBACK[entry['feedback']]}"
        with st.expander(label):
            st.caption(f"{entry['engine']} · điểm lúc gợi ý {entry['score']:.1f} · {OCCASIONS[entry['request']['occasion']]}")
            if context := entry["request"].get("weather_context"):
                st.caption(weather_caption(context))
            st.caption("Thuộc tính và ảnh bên dưới là bản chụp tại thời điểm lưu; món có thể đã được sửa/xóa khỏi tủ.")
            for column, item in zip(st.columns(len(entry["items"])), entry["items"]):
                with column:
                    show_item(item, compact=True)
            with st.form(f"history-{entry['id']}"):
                feedback = option("Phản hồi", FEEDBACK, entry["feedback"])
                worn = st.checkbox("Đã mặc", value=entry["worn_on"] is not None)
                worn_on = st.date_input("Ngày mặc", value=entry["worn_on"] or today(), max_value=today())
                note = st.text_area("Ghi chú", value=entry["note"], max_chars=2000)
                if st.form_submit_button("Cập nhật lịch sử"):
                    try:
                        repo.update_log(entry["id"], feedback, note, worn_on if worn else None)
                        flash("Đã cập nhật lịch sử.")
                    except ValueError as error:
                        st.error(str(error))
            confirmed = st.checkbox("Xác nhận xóa bản ghi này", key=f"log-confirm-{entry['id']}")
            if st.button("Xóa bản ghi", key=f"log-delete-{entry['id']}", disabled=not confirmed):
                repo.delete_log(entry["id"])
                flash("Đã xóa bản ghi lịch sử.")


def about_page(scorer):
    st.title("Cách hệ thống gợi ý")
    st.info(f"Bộ gợi ý đang dùng: {scorer.name}. Có thể đổi giữa model đã train và baseline trong thanh bên.")
    st.markdown("""
1. **Lọc điều kiện bắt buộc:** chỉ lấy đồ sạch, trong tủ; giữ món bắt buộc, bỏ món loại trừ. Bạn có thể bật thêm lọc cứng theo thời tiết.
2. **Tạo outfit hợp lệ:** áo + quần/váy + giày, hoặc đầm + giày. Có thể thêm tối đa một áo khoác theo lựa chọn.
3. **Chấm điểm baseline:** màu sắc (25), phong cách (25), hoàn cảnh theo phong cách (25), thời tiết (15), họa tiết (10). Nếu ưu tiên trung tính: màu sắc 20 + trung tính 5. Không dùng kiểu dáng hoặc độ trang trọng.
4. **Hạn chế lặp:** trừ 20 điểm nếu trùng toàn bộ ID trong khoảng ngày chọn; trừ thêm tối đa 10 theo tỷ lệ món đã mặc gần đây. Có thể bật loại hẳn outfit đã mặc.
5. **Đa dạng:** chọn lần lượt tối đa 3 outfit, giảm tối đa 15 điểm theo mức trùng bộ đồ chính với gợi ý trước. Chỉ thay áo khoác không được tính là outfit mới.

Các trọng số là giả định thiết kế, chưa đo được ‘mặc đẹp’. Model ảnh đề xuất loại đồ; GrabCut tách tiền cảnh để đề xuất màu. Bạn xác nhận/sửa thuộc tính trước khi lưu. Nhãn phù hợp thời tiết của từng món vẫn do bạn chọn vì ảnh không cho biết chính xác độ ấm/chống nước.

**Hai bài học máy riêng:** MobileNetV3 pretrained + đầu phân loại được train từ ảnh thật dùng nhận diện loại đồ. Model metadata Polyvore học phối đồ từ tên/loại, ghép 60 điểm learned + 40 điểm baseline rồi trừ lặp/đa dạng. Fashion Product Images không có nhãn phối outfit, nên không gọi accuracy nhận diện là chất lượng phối đồ. Trang Thử AI có ảnh test giữ riêng và báo cáo thật cho từng bài toán. Agent chưa triển khai; không train lại LLM để nhớ tủ.
""")
    st.caption("Ảnh tải lên chỉ được lưu cục bộ, chưa gửi đến dịch vụ AI. App hiện dành cho một người dùng trên máy cá nhân.")


def main():
    model, model_error = available_model(MODEL_DIR)
    vision_model, vision_error = available_vision(VISION_DIR)
    with st.sidebar:
        st.markdown("## 👕 AI Wardrobe")
        st.caption("Mặc từ những gì bạn có.")
        mode = st.radio("Nguồn dữ liệu", ["personal", "demo"], format_func=lambda value: {"personal": "Tủ cá nhân", "demo": "Demo giả lập"}[value], key="mode")
        choices = ["model", "baseline"] if model else ["baseline"]
        chosen_engine = st.selectbox("Bộ gợi ý", choices, format_func=lambda value: {"model": "ML đã train · thử nghiệm", "baseline": "Baseline quy tắc"}[value], key="scorer-mode")
        st.divider()
        scorer = model if chosen_engine == "model" and model else BaselineScorer()
        st.caption(f"Đang dùng: {scorer.name}")
        st.caption("Nhận diện ảnh: đã sẵn sàng trên máy" if vision_model else vision_error)
        if model_error:
            st.caption(model_error)
        st.caption("Dữ liệu và ảnh lưu trong thư mục data/ trên máy.")
    page = st.radio("Không gian của bạn", ["Phối đồ", "Tủ đồ", "Thử model ML", "Lịch sử", "Cách hoạt động"], format_func=lambda value: "Thử AI" if value == "Thử model ML" else value, horizontal=True, key="page")
    repo = Repository(DATA / ("demo.sqlite3" if mode == "demo" else "wardrobe.sqlite3"))
    if mode == "demo":
        repo.seed_demo(demo_items())
        st.warning("DEMO GIẢ LẬP · 12 món mẫu nhập thủ công, không phải tủ thật hay dữ liệu training. Chỉnh sửa tại đây chỉ ảnh hưởng demo.")
    if message := st.session_state.pop("flash", None):
        st.success(message)
    if page == "Phối đồ":
        recommend_page(repo, mode, scorer)
    elif page == "Tủ đồ":
        wardrobe_page(repo, vision_model)
    elif page == "Lịch sử":
        history_page(repo)
    elif page == "Thử model ML":
        st.title("Thử AI")
        images_tab, outfits_tab = st.tabs(["Nhận diện ảnh thật", "Đánh giá phối đồ"])
        with images_tab:
            vision_test_page(vision_model, VISION_DIR)
        with outfits_tab:
            model_test_page(repo, MODEL_DIR, model, show_item, show_title=False)
    else:
        about_page(scorer)


if __name__ == "__main__":
    main()
