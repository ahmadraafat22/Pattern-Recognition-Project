import time
import cv2
import numpy as np
from config import RAW_DIR, CLASSES
from features import extract_features

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def read_split_ids(split):
    """List images in images/<split>/<class>/, relative to images/."""
    split_dir = RAW_DIR / "images" / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing split folder: {split_dir}")
    rows = []
    for name in CLASSES:
        class_dir = split_dir / name
        if class_dir.is_dir():
            rows.extend(
                f"{split}/{name}/{path.name}"
                for path in sorted(class_dir.iterdir())
                if path.suffix.lower() in IMAGE_TYPES
            )
    return rows


def count_split(split):
    try:
        return len(read_split_ids(split))
    except FileNotFoundError:
        return 0


def _feat(path):
    img = cv2.imread(str(path))
    try:
        return None if img is None else extract_features(img)
    except Exception:
        return None


def build_features(split):
    ids = read_split_ids(split)
    paths = [RAW_DIR / "images" / item for item in ids]
    total = len(paths)
    start = time.time()
    print(f"[dataset] Extracting features for '{split}' ({total} images)...", flush=True)

    feats = []
    for idx, p in enumerate(paths, start=1):
        feats.append(_feat(p))
        if idx % 250 == 0 or idx == total:
            elapsed = time.time() - start
            print(f"[dataset] {split}: {idx}/{total} done ({elapsed:.1f}s)", flush=True)

    keep = [i for i, feature in enumerate(feats) if feature is not None]
    if not keep:
        raise ValueError(f"No readable images found for {split} split.")
    X = np.vstack([feats[i] for i in keep])
    y = np.asarray([ids[i].split("/")[1] for i in keep])
    print(f"[dataset] Finished '{split}' -> shape {X.shape} in {time.time() - start:.1f}s", flush=True)
    return X, y, np.asarray([str(paths[i]) for i in keep])