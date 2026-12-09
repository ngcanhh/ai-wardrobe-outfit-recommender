from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date

from wardrobe.catalog import CATEGORIES, COLORS, FITS, OCCASIONS, PATTERNS, STATUSES, STYLES, WEATHERS


@dataclass(frozen=True)
class Item:
    id: str
    name: str
    category: str
    primary_color: str
    secondary_color: str | None = None
    pattern: str = "solid"
    fit: str = "regular"  # legacy storage only; not used by current UI/scoring
    styles: tuple[str, ...] = ("casual",)
    formality: int = 1  # legacy storage only; not used by current UI/scoring
    weather: tuple[str, ...] = ()
    status: str = "clean"
    image_name: str | None = None
    notes: str = ""
    vision: dict | None = field(default=None, hash=False)

    def __post_init__(self):
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9_-]{0,31}", self.id):
            raise ValueError("ID phải gồm 1–32 ký tự A–Z, 0–9, dấu _ hoặc -; bắt đầu bằng chữ/số.")
        if not self.name.strip() or len(self.name) > 120:
            raise ValueError("Tên phải có 1–120 ký tự.")
        for value, choices, label in ((self.category, CATEGORIES, "Loại đồ"), (self.primary_color, COLORS, "Màu"), (self.pattern, PATTERNS, "Họa tiết"), (self.fit, FITS, "Kiểu dáng"), (self.status, STATUSES, "Trạng thái")):
            if value not in choices:
                raise ValueError(f"{label} không hợp lệ.")
        if self.secondary_color is not None and self.secondary_color not in COLORS:
            raise ValueError("Màu phụ không hợp lệ.")
        if not self.styles or not set(self.styles) <= STYLES.keys():
            raise ValueError("Cần chọn ít nhất một phong cách hợp lệ.")
        if not set(self.weather) <= WEATHERS.keys():
            raise ValueError("Thời tiết không hợp lệ.")
        if type(self.formality) is not int or not 1 <= self.formality <= 5:
            raise ValueError("Độ trang trọng phải từ 1 đến 5.")
        if self.image_name and not re.fullmatch(r"[0-9a-f]{64}\.jpg", self.image_name):
            raise ValueError("Tên ảnh lưu trữ không hợp lệ.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Item:
        data = dict(data)
        data["styles"] = tuple(data.get("styles", ("casual",)))
        data["weather"] = tuple(data.get("weather", ()))
        return cls(**data)


@dataclass(frozen=True)
class Request:
    occasion: str = "daily"
    weather: str | None = None
    desired_style: str | None = None
    required_id: str | None = None
    excluded_ids: tuple[str, ...] = ()
    silhouette: str = "any"  # any | separates | dress
    layer_mode: str = "none"  # none | optional | required
    strict_weather: bool = False
    strict_formality: bool = False  # legacy compatibility, ignored by v2 filtering
    prefer_neutrals: bool = False
    avoid_recent: bool = False
    recent_days: int = 7
    limit: int = 3
    weather_context: dict | None = None  # API snapshot, persisted with the request

    def __post_init__(self):
        if self.occasion not in OCCASIONS or self.weather is not None and self.weather not in WEATHERS:
            raise ValueError("Hoàn cảnh hoặc thời tiết không hợp lệ.")
        if self.desired_style is not None and self.desired_style not in STYLES:
            raise ValueError("Phong cách không hợp lệ.")
        if self.silhouette not in {"any", "separates", "dress"} or self.layer_mode not in {"none", "optional", "required"}:
            raise ValueError("Cấu trúc outfit không hợp lệ.")
        if not 1 <= self.limit <= 3 or not 1 <= self.recent_days <= 90:
            raise ValueError("Chọn 1–3 outfit và khoảng lịch sử 1–90 ngày.")
        if self.strict_weather and self.weather is None:
            raise ValueError("Cần chọn thời tiết trước khi bật lọc thời tiết bắt buộc.")


@dataclass(frozen=True)
class Wear:
    item_ids: tuple[str, ...]
    worn_on: date


@dataclass(frozen=True)
class Score:
    total: float
    components: dict[str, float]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Recommendation:
    items: tuple[Item, ...]
    score: float
    components: dict[str, float]
    reasons: tuple[str, ...]
    engine: str

    @property
    def signature(self) -> tuple[str, ...]:
        return tuple(sorted(item.id for item in self.items))


@dataclass
class Result:
    outfits: list[Recommendation] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    candidate_count: int = 0


def valid_structure(items: tuple[Item, ...]) -> bool:
    categories = sorted(item.category for item in items if item.category != "jacket")
    return (categories in (["dress", "shoes"], ["pants", "shoes", "top"], ["shoes", "skirt", "top"])
            and sum(item.category == "jacket" for item in items) <= 1
            and len({item.id for item in items}) == len(items))
