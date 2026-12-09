"""Entirely fictional manual examples; never training or evaluation data."""
from wardrobe.models import Item


def demo_items() -> list[Item]:
    return [
        Item("A01", "Áo thun trắng", "top", "white", styles=("casual", "minimal"), weather=("hot", "mild")),
        Item("A02", "Sơ mi xanh nhạt", "top", "blue", styles=("smart", "minimal"), formality=3, weather=("hot", "mild")),
        Item("A03", "Áo sọc đang giặt", "top", "navy", "white", "stripe", styles=("casual",), weather=("mild",), status="laundry"),
        Item("Q01", "Quần jeans xanh", "pants", "blue", styles=("casual", "street"), formality=2, weather=("mild", "cold")),
        Item("Q02", "Quần âu be", "pants", "beige", styles=("smart", "minimal"), formality=3, weather=("hot", "mild")),
        Item("V01", "Chân váy đen", "skirt", "black", styles=("smart", "romantic"), formality=3, weather=("hot", "mild")),
        Item("D01", "Đầm hoa hồng", "dress", "pink", "green", "floral", styles=("romantic",), formality=3, weather=("hot", "mild")),
        Item("D02", "Đầm đen dự tiệc", "dress", "black", fit="slim", styles=("smart", "minimal"), formality=4, weather=("mild",)),
        Item("G01", "Sneaker trắng", "shoes", "white", styles=("casual", "sporty", "minimal"), weather=("hot", "mild")),
        Item("G02", "Giày da đen", "shoes", "black", styles=("smart", "minimal"), formality=4, weather=("mild", "cold")),
        Item("K01", "Áo khoác nâu", "jacket", "brown", fit="relaxed", styles=("casual", "minimal"), formality=2, weather=("cold", "mild")),
        Item("G03", "Giày thể thao không khả dụng", "shoes", "gray", styles=("sporty",), status="unavailable"),
    ]
