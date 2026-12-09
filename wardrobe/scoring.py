"""Transparent, deliberately modest heuristics. No model has been trained."""
from itertools import combinations
from statistics import mean
from typing import Protocol

from wardrobe.catalog import NEUTRALS, OCCASIONS, OCCASION_STYLES, STYLES, WEATHERS
from wardrobe.models import Item, Request, Score


class Scorer(Protocol):
    name: str

    def score(self, items: tuple[Item, ...], request: Request) -> Score: ...


def color_pair(a: str, b: str) -> float:
    if a in NEUTRALS or b in NEUTRALS:
        return 1.0
    if a == b:
        return 0.85
    wheel = ("red", "orange", "yellow", "green", "blue", "purple", "pink")
    distance = abs(wheel.index(a) - wheel.index(b))
    distance = min(distance, len(wheel) - distance)
    return {1: 0.85, 2: 0.6, 3: 0.75}[distance]


class BaselineScorer:
    name = "baseline-rules-v2"

    def score(self, items: tuple[Item, ...], request: Request) -> Score:
        colors = [[item.primary_color] + ([item.secondary_color] if item.secondary_color else []) for item in items]
        color = mean(mean(color_pair(a, b) for a in left for b in right) for left, right in combinations(colors, 2))
        coherence = mean(1.0 if set(a.styles) & set(b.styles) else 0.35 for a, b in combinations(items, 2))
        style = (coherence + mean(1.0 if request.desired_style in item.styles else 0.25 for item in items)) / 2 if request.desired_style else coherence
        occasion = mean(1.0 if set(item.styles) & OCCASION_STYLES[request.occasion] else 0.35 for item in items)
        weather = mean(1.0 if request.weather in item.weather else 0.55 if not item.weather else 0.15 for item in items) if request.weather else 0.7
        pattern = max(0.25, 1 - 0.3 * max(0, sum(item.pattern != "solid" for item in items) - 1))
        neutral = mean(item.primary_color in NEUTRALS and (not item.secondary_color or item.secondary_color in NEUTRALS) for item in items)
        components = {"Màu sắc": color * (20 if request.prefer_neutrals else 25),
                      "Phong cách": style * 25, "Hoàn cảnh": occasion * 25,
                      "Thời tiết": weather * 15, "Họa tiết": pattern * 10}
        if request.prefer_neutrals:
            components["Ưu tiên trung tính"] = neutral * 5
        reasons = [f"Màu sắc theo quy tắc: {'dễ kết hợp' if color >= 0.8 else 'có độ tương phản; nên tự xem lại'}.",
                   f"Phong cách {'có nhiều điểm chung' if coherence >= 0.7 else 'pha trộn'}; mức phù hợp {OCCASIONS[request.occasion].lower()} theo nhãn thủ công: {'cao' if occasion >= 0.75 else 'vừa/thấp'}."]
        if request.desired_style:
            count = sum(request.desired_style in item.styles for item in items)
            reasons.append(f"{count}/{len(items)} món có phong cách {STYLES[request.desired_style].lower()}.")
        if request.weather:
            matched = sum(request.weather in item.weather for item in items)
            unknown = sum(not item.weather for item in items)
            reasons.append(f"{matched}/{len(items)} món được gắn nhãn phù hợp trời {WEATHERS[request.weather].lower()}; {unknown} món chưa có nhãn thời tiết.")
        if pattern < 1:
            reasons.append("Nhiều món có họa tiết; baseline giảm nhẹ điểm để ưu tiên tổ hợp đơn giản.")
        if request.prefer_neutrals:
            reasons.append("Ưu tiên màu trung tính là sở thích mềm, không loại bỏ đồ màu khác.")
        return Score(round(sum(components.values()), 2), components, tuple(reasons))
