"""Stable internal values; Vietnamese labels belong at the UI boundary."""

CATEGORIES = {"top": "Áo", "pants": "Quần", "skirt": "Váy", "dress": "Đầm", "shoes": "Giày", "jacket": "Áo khoác"}
COLORS = {
    "white": "Trắng", "black": "Đen", "gray": "Xám", "beige": "Be",
    "brown": "Nâu", "navy": "Xanh navy", "blue": "Xanh dương", "green": "Xanh lá",
    "red": "Đỏ", "pink": "Hồng", "yellow": "Vàng", "orange": "Cam", "purple": "Tím",
}
COLOR_HEX = dict(zip(COLORS, ("#F4F1E8", "#282A2C", "#94999A", "#D5C2A4", "#8F654A", "#283F60", "#6899C4", "#6A8B67", "#C35E56", "#DCA0AF", "#E2C66A", "#D99158", "#9474AD")))
STYLES = {"casual": "Thường ngày", "minimal": "Tối giản", "smart": "Thanh lịch", "sporty": "Thể thao", "romantic": "Nhẹ nhàng", "street": "Đường phố"}
PATTERNS = {"solid": "Trơn", "stripe": "Kẻ sọc", "check": "Kẻ ô", "floral": "Hoa", "graphic": "Hình in", "other": "Khác"}
FITS = {"regular": "Vừa vặn", "slim": "Ôm", "relaxed": "Rộng vừa", "oversized": "Oversize"}
WEATHERS = {"hot": "Nóng", "mild": "Mát", "cold": "Lạnh", "rain": "Mưa"}
STATUSES = {"clean": "Sạch · có thể mặc", "laundry": "Đang giặt", "unavailable": "Không khả dụng"}
OCCASIONS = {"daily": "Hằng ngày", "school": "Đi học", "office": "Đi làm", "party": "Dự tiệc", "exercise": "Vận động nhẹ"}
# Formality is an editable manual label, not a learned fact.
OCCASION_TARGET = {"daily": 1, "school": 2, "office": 3, "party": 4, "exercise": 1}
OCCASION_STYLES = {"daily": {"casual", "minimal", "street"}, "school": {"casual", "minimal", "smart"}, "office": {"smart", "minimal"}, "party": {"smart", "romantic"}, "exercise": {"sporty"}}
NEUTRALS = {"white", "black", "gray", "beige", "brown", "navy"}
