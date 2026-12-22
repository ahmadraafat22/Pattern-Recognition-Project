import pandas as pd
from config import NUTRITION_CSV


def load_table():
    if not NUTRITION_CSV.exists():
        raise FileNotFoundError(f"Nutrition table not found: {NUTRITION_CSV}")
    return pd.read_csv(NUTRITION_CSV).set_index("class")


def table_is_complete(classes):
    try:
        table = load_table()
        required = ["kcal_per_100g", "default_serving_g", "source_url"]
        return all(
            cls in table.index
            and all(pd.notna(table.loc[cls, col]) and str(table.loc[cls, col]).strip()
                    for col in required)
            and float(table.loc[cls, "kcal_per_100g"]) > 0
            and float(table.loc[cls, "default_serving_g"]) > 0
            for cls in classes
        )
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


def estimate(cls, grams=None):
    table = load_table()
    if cls not in table.index:
        raise ValueError(f"No nutrition entry for class: {cls}")
    row = table.loc[cls]
    g = float(grams) if grams is not None else float(row["default_serving_g"])
    if g <= 0:
        raise ValueError("Serving weight must be greater than zero.")
    kcal100 = float(row["kcal_per_100g"])
    return {
        "class": cls, "kcal_per_100g": kcal100, "grams": g,
        "grams_source": "user" if grams is not None else "default_serving",
        "kcal": round(kcal100 * g / 100.0, 1),
        "nutrition_source": str(row["source_url"]),
    }
