from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAW_DIR = BASE / "data" / "food-101"
NUTRITION_CSV = BASE / "data" / "nutrition" / "calories_table.csv"
ART = BASE / "artifacts"
MODELS_DIR = ART / "models"
PROC_DIR = ART / "processed"
METRICS_JSON = ART / "metrics.json"

CLASSES = [
    "pizza", "sushi", "french_fries", "ice_cream", "donuts", "waffles",
    "caesar_salad", "fried_rice", "omelette", "edamame",
    "spaghetti_bolognese", "hamburger",
]
IMG_SIZE = 128
SEED = 42
