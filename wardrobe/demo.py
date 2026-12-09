"""Entirely fictional manual examples; never training or evaluation data."""
from wardrobe.models import Item


def demo_items() -> list[Item]:
    return [
        Item("A01", "White T-shirt", "top", "white", styles=("casual", "minimal"), weather=("hot", "mild")),
        Item("A02", "Light blue shirt", "top", "blue", styles=("smart", "minimal"), formality=3, weather=("hot", "mild")),
        Item("A03", "Striped shirt in laundry", "top", "navy", "white", "stripe", styles=("casual",), weather=("mild",), status="laundry"),
        Item("Q01", "Blue jeans", "pants", "blue", styles=("casual", "street"), formality=2, weather=("mild", "cold")),
        Item("Q02", "Beige trousers", "pants", "beige", styles=("smart", "minimal"), formality=3, weather=("hot", "mild")),
        Item("V01", "Black skirt", "skirt", "black", styles=("smart", "romantic"), formality=3, weather=("hot", "mild")),
        Item("D01", "Pink floral dress", "dress", "pink", "green", "floral", styles=("romantic",), formality=3, weather=("hot", "mild")),
        Item("D02", "Black party dress", "dress", "black", fit="slim", styles=("smart", "minimal"), formality=4, weather=("mild",)),
        Item("G01", "White sneakers", "shoes", "white", styles=("casual", "sporty", "minimal"), weather=("hot", "mild")),
        Item("G02", "Black leather shoes", "shoes", "black", styles=("smart", "minimal"), formality=4, weather=("mild", "cold")),
        Item("K01", "Brown jacket", "jacket", "brown", fit="relaxed", styles=("casual", "minimal"), formality=2, weather=("cold", "mild")),
        Item("G03", "Unavailable athletic shoes", "shoes", "gray", styles=("sporty",), status="unavailable"),
    ]
