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
            raise ValueError("IDs must contain 1–32 characters: A–Z, 0–9, _ or -, starting with a letter or number.")
        if not self.name.strip() or len(self.name) > 120:
            raise ValueError("Item names must contain 1–120 characters.")
        for value, choices, label in ((self.category, CATEGORIES, "Category"), (self.primary_color, COLORS, "Color"), (self.pattern, PATTERNS, "Pattern"), (self.fit, FITS, "Fit"), (self.status, STATUSES, "Status")):
            if value not in choices:
                raise ValueError(f"Invalid {label.lower()}.")
        if self.secondary_color is not None and self.secondary_color not in COLORS:
            raise ValueError("Invalid secondary color.")
        if not self.styles or not set(self.styles) <= STYLES.keys():
            raise ValueError("Select at least one valid style.")
        if not set(self.weather) <= WEATHERS.keys():
            raise ValueError("Invalid weather tag.")
        if type(self.formality) is not int or not 1 <= self.formality <= 5:
            raise ValueError("Legacy formality must be between 1 and 5.")
        if self.image_name and not re.fullmatch(r"[0-9a-f]{64}\.jpg", self.image_name):
            raise ValueError("Invalid stored image filename.")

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
            raise ValueError("Invalid occasion or weather.")
        if self.desired_style is not None and self.desired_style not in STYLES:
            raise ValueError("Invalid style.")
        if self.silhouette not in {"any", "separates", "dress"} or self.layer_mode not in {"none", "optional", "required"}:
            raise ValueError("Invalid outfit structure.")
        if not 1 <= self.limit <= 3 or not 1 <= self.recent_days <= 90:
            raise ValueError("Choose 1–3 outfits and a history window of 1–90 days.")
        if self.strict_weather and self.weather is None:
            raise ValueError("Select weather before requiring matching weather tags.")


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
