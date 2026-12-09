"""Stable internal values with English display labels."""

CATEGORIES = {"top": "Top", "pants": "Pants", "skirt": "Skirt", "dress": "Dress", "shoes": "Shoes", "jacket": "Jacket"}
COLORS = {
    "white": "White", "black": "Black", "gray": "Gray", "beige": "Beige",
    "brown": "Brown", "navy": "Navy", "blue": "Blue", "green": "Green",
    "red": "Red", "pink": "Pink", "yellow": "Yellow", "orange": "Orange", "purple": "Purple",
}
COLOR_HEX = dict(zip(COLORS, ("#F4F1E8", "#282A2C", "#94999A", "#D5C2A4", "#8F654A", "#283F60", "#6899C4", "#6A8B67", "#C35E56", "#DCA0AF", "#E2C66A", "#D99158", "#9474AD")))
STYLES = {"casual": "Casual", "minimal": "Minimal", "smart": "Smart", "sporty": "Sporty", "romantic": "Romantic", "street": "Streetwear"}
PATTERNS = {"solid": "Solid", "stripe": "Striped", "check": "Checked", "floral": "Floral", "graphic": "Graphic", "other": "Other"}
FITS = {"regular": "Regular", "slim": "Slim", "relaxed": "Relaxed", "oversized": "Oversized"}
WEATHERS = {"hot": "Hot", "mild": "Mild", "cold": "Cold", "rain": "Rainy"}
STATUSES = {"clean": "Clean · ready to wear", "laundry": "In laundry", "unavailable": "Unavailable"}
OCCASIONS = {"daily": "Everyday", "school": "School", "office": "Work", "party": "Party", "exercise": "Light exercise"}
# Retained for compatibility with older stored records.
OCCASION_TARGET = {"daily": 1, "school": 2, "office": 3, "party": 4, "exercise": 1}
OCCASION_STYLES = {"daily": {"casual", "minimal", "street"}, "school": {"casual", "minimal", "smart"}, "office": {"smart", "minimal"}, "party": {"smart", "romantic"}, "exercise": {"sporty"}}
NEUTRALS = {"white", "black", "gray", "beige", "brown", "navy"}
