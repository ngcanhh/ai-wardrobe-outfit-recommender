"""Hard constraints and candidate construction, independent of any scorer."""
from itertools import product
from collections.abc import Iterator

from wardrobe.models import Item, Request


def filter_items(items: list[Item], request: Request) -> tuple[list[Item], list[str]]:
    by_id = {item.id: item for item in items}
    if len(by_id) != len(items):
        return [], ["Tủ đồ có ID trùng; cần sửa dữ liệu trước khi gợi ý."]
    if request.required_id and request.required_id not in by_id:
        return [], [f"Không tìm thấy món bắt buộc {request.required_id} trong tủ."]
    if request.required_id in request.excluded_ids:
        return [], ["Yêu cầu mâu thuẫn: món bắt buộc cũng nằm trong danh sách loại trừ."]
    available = [item for item in items if item.status == "clean" and item.id not in request.excluded_ids]
    if request.strict_weather:
        available = [item for item in available if request.weather in item.weather]
    if request.required_id:
        required = by_id[request.required_id]
        if required not in available:
            return [], [f"Món bắt buộc {required.id} đang giặt/không khả dụng hoặc không đạt điều kiện bắt buộc về thời tiết."]
        if required.category == "jacket" and request.layer_mode == "none":
            return [], ["Yêu cầu mâu thuẫn: bắt buộc áo khoác nhưng đang chọn không dùng áo khoác."]
        if (required.category == "dress" and request.silhouette == "separates"
                or required.category in {"top", "pants", "skirt"} and request.silhouette == "dress"):
            return [], ["Yêu cầu mâu thuẫn: món bắt buộc không thuộc cấu trúc outfit đã chọn."]
    return sorted(available, key=lambda item: item.id), []


def generate_candidates(items: list[Item], request: Request) -> Iterator[tuple[Item, ...]]:
    groups = {category: [item for item in items if item.category == category]
              for category in ("top", "pants", "skirt", "dress", "shoes", "jacket")}
    # Push the anchor constraint into the product, avoiding needless combinations.
    anchor = next((item for item in items if item.id == request.required_id), None)
    if anchor:
        groups[anchor.category] = [anchor]
        if anchor.category in {"pants", "skirt"}:
            groups["skirt" if anchor.category == "pants" else "pants"] = []
    layers = [()] if request.layer_mode == "none" else [(jacket,) for jacket in groups["jacket"]]
    if request.layer_mode == "optional" and not (anchor and anchor.category == "jacket"):
        layers.insert(0, ())
    bases = []
    if request.silhouette != "dress" and not (anchor and anchor.category == "dress"):
        bases.append(product(groups["top"], groups["pants"] + groups["skirt"], groups["shoes"]))
    if request.silhouette != "separates" and not (anchor and anchor.category in {"top", "pants", "skirt"}):
        bases.append(product(groups["dress"], groups["shoes"]))
    for base_group in bases:
        for base in base_group:
            for layer in layers:
                yield base + layer


def explain_missing(items: list[Item], request: Request) -> str:
    categories = {item.category for item in items}
    messages = []
    if "shoes" not in categories:
        messages.append("thiếu giày")
    if request.silhouette == "dress":
        if "dress" not in categories:
            messages.append("thiếu đầm")
    elif request.silhouette == "separates":
        if "top" not in categories:
            messages.append("thiếu áo")
        if not categories & {"pants", "skirt"}:
            messages.append("thiếu quần/váy")
    elif not ("dress" in categories or "top" in categories and categories & {"pants", "skirt"}):
        messages.append("cần đầm hoặc đủ áo + quần/váy")
    if request.layer_mode == "required" and "jacket" not in categories:
        messages.append("thiếu áo khoác")
    return "Không tạo được outfit hợp lệ sau lọc: " + (", ".join(messages) or "không có tổ hợp chứa món bắt buộc") + ". Hãy kiểm tra tủ và điều kiện đã chọn; hệ thống không thêm món ngoài tủ."
