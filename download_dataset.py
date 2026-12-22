"""Download a small 12-class subset of ethz/food101 through the Hugging Face
Dataset Viewer API. Only the selected images are downloaded.

Put this file in the FoodCalorieEstimator/ root folder, then run:
    python download_dataset.py
"""
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

TRAIN_PER_CLASS = 100   # maximum available: 750
TEST_PER_CLASS = 30     # maximum available: 250

API = "https://datasets-server.huggingface.co/filter"
OUT = Path(__file__).resolve().parent / "data" / "food-101" / "images"

# Label ids from the ethz/food101 dataset card
CLASSES = {
    "pizza": 76, "sushi": 95, "french_fries": 40, "ice_cream": 58,
    "donuts": 31, "waffles": 100, "caesar_salad": 11, "fried_rice": 44,
    "omelette": 67, "edamame": 33, "spaghetti_bolognese": 90,
    "hamburger": 53,
}


def fetch(url, tries=6):
    """GET with retries (the API can be busy or rate limited)."""
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "student-project"})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
        wait = 5 * 2 ** attempt
        print(f"  server busy, retrying in {wait}s")
        time.sleep(wait)


def get_page(split, label, offset, length):
    query = urllib.parse.urlencode({
        "dataset": "ethz/food101", "config": "default", "split": split,
        "where": f'"label"={label}', "offset": offset, "length": length,
    })
    return json.loads(fetch(f"{API}?{query}"))


def check_label(page, name, label):
    """Stop if the server's label names do not match the ids above."""
    for feature in page.get("features", []):
        if feature["name"] == "label":
            names = feature["type"].get("names")
            if names and names[label] != name:
                raise SystemExit(f"Label {label} is '{names[label]}', expected '{name}'")


def download(split, folder, name, label, wanted):
    target = OUT / folder / name
    target.mkdir(parents=True, exist_ok=True)
    offset = 0
    while offset < wanted:
        page = get_page(split, label, offset, min(100, wanted - offset))
        check_label(page, name, label)
        rows = page.get("rows", [])
        if not rows:
            break
        for item in rows:
            if item["row"]["label"] != label:
                raise SystemExit(f"Wrong label returned for {name}")
            path = target / f"{folder}_{item['row_idx']}.jpg"
            if path.exists():
                continue
            data = fetch(item["row"]["image"]["src"])
            Image.open(io.BytesIO(data)).convert("RGB").save(path, "JPEG", quality=95)
        offset += len(rows)

    count = len(list(target.glob("*.jpg")))
    print(f"{folder:5} {name:20} {count}/{wanted}")
    return count >= wanted


def main():
    complete = True
    for name, label in CLASSES.items():
        # The dataset calls its test split "validation"
        complete &= download("train", "train", name, label, TRAIN_PER_CLASS)
        complete &= download("validation", "test", name, label, TEST_PER_CLASS)
    print("All folders complete." if complete else "INCOMPLETE: run the script again.")


if __name__ == "__main__":
    main()