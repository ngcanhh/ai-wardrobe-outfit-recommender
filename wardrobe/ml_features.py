"""Shared features for real Polyvore metadata and manually labelled wardrobes.

No item IDs, source outfit IDs, prices, likes or split labels enter the model.
There is no image encoder in this version.
"""
from dataclasses import dataclass
from itertools import combinations, product
import re
import unicodedata

from wardrobe.models import Item
from wardrobe.scoring import color_pair

FEATURE_VERSION = "metadata-pairs-v1"
HASH_DIM = 65536
CATEGORY_IDS = {
    **dict.fromkeys([3, 4, 5, 6, 4516], "dress"),
    **dict.fromkeys([7, 8, 9, 10], "skirt"),
    **dict.fromkeys([11, 15, 17, 19, 21, 104, 4495, 4496, 252, 309, 272, 273, 275, 286, 342, 343, 4497, 4498, 4454, 341], "top"),
    **dict.fromkeys([27, 28, 29, 237, 238, 239, 240, 241, 253, 255, 278, 279, 280, 287, 288, 310, 332, 4452, 4458, 4459], "pants"),
    **dict.fromkeys([41, 42, 43, 46, 47, 48, 49, 50, 261, 262, 263, 264, 265, 266, 267, 268, 291, 292, 293, 294, 295, 296, 297, 298, 4464, 4465, 4522], "shoes"),
    **dict.fromkeys([18, 23, 24, 25, 26, 236, 256, 276, 277, 289, 4455, 4456, 4457], "jacket"),
}
COLORS = {"white", "black", "gray", "beige", "brown", "navy", "blue", "green", "red", "pink", "yellow", "orange", "purple"}
STOP = {"a", "an", "and", "the", "for", "with", "of", "in", "on", "by", "women", "womens", "woman", "men", "mens", "new", "shop", "sale", "size"}
ALIASES = {"grey": "gray", "ivory": "white", "cream": "beige", "tan": "beige", "camel": "brown", "khaki": "beige", "burgundy": "red", "denim": "jeans", "striped": "stripe", "floral": "flower", "florals": "flower", "checked": "check", "leather": "leather", "sneakers": "sneaker", "boots": "boot", "heels": "heel", "sandals": "sandal", "trousers": "pants"}
VIETNAMESE = {"trang": "white", "den": "black", "xam": "gray", "nau": "brown", "hong": "pink", "vang": "yellow", "tim": "purple", "ao": "top", "quan": "pants", "vay": "skirt", "giay": "shoes", "thun": "tee", "so": "shirt", "jean": "jeans", "hoa": "flower", "soc": "stripe"}


@dataclass(frozen=True)
class Garment:
    uid: str
    category: str
    tokens: tuple[str, ...]
    colors: tuple[str, ...]
    name: str


def words(text: str) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKD", text.lower().replace("đ", "d"))
    text = "".join(character for character in text if not unicodedata.combining(character))
    tokens = [ALIASES.get(token, VIETNAMESE.get(token, token)) for token in re.findall(r"[a-z]{2,}", text)]
    return tuple(sorted(set(token for token in tokens if token not in STOP))[:16])


def from_item(item: Item) -> Garment:
    # Explicit manual attributes are reliable inputs; weather/formality are kept
    # in the rule context rather than invented as labels for the public data.
    tokens = set(words(item.name)) | {item.primary_color, item.pattern}
    if item.secondary_color:
        tokens.add(item.secondary_color)
    return Garment(item.id, item.category, tuple(sorted(tokens)),
                   tuple(sorted({item.primary_color} | ({item.secondary_color} if item.secondary_color else set()))), item.name)


def valid_garments(items: tuple[Garment, ...]) -> bool:
    core = sorted(item.category for item in items if item.category != "jacket")
    return (core in (["dress", "shoes"], ["pants", "shoes", "top"], ["shoes", "skirt", "top"])
            and sum(item.category == "jacket" for item in items) <= 1
            and len({item.uid for item in items}) == len(items))


def feature_dict(items: tuple[Garment, ...]) -> dict[str, float]:
    values = {}
    pairs = list(combinations(sorted(items, key=lambda item: item.category), 2))
    for a, b in pairs:
        prefix = a.category + "/" + b.category
        # Interactions learn what descriptions co-occur; category-preserving
        # corruption means merely recognizing outfit structure is insufficient.
        weight = 1 / max(1, len(a.tokens) * len(b.tokens))
        for left, right in product(a.tokens, b.tokens):
            key = f"pair:{prefix}:{left}|{right}"
            values[key] = values.get(key, 0) + weight
        for left, right in product(a.colors, b.colors):
            key = f"color:{prefix}:{left}|{right}"
            values[key] = values.get(key, 0) + 1 / max(1, len(a.colors) * len(b.colors))
    return values


def color_baseline(items: tuple[Garment, ...]) -> float:
    """Offline baseline uses only colors actually found in the same metadata."""
    scores = [color_pair(left, right) for a, b in combinations(items, 2) for left, right in product(a.colors, b.colors)]
    return sum(scores) / len(scores) if scores else 0.5
