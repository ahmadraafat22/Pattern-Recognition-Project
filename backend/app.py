import csv
import io
import json
import os
import shutil
import threading
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, Response
from markupsafe import escape

from calories import estimate, table_is_complete
from config import *
from dataset import count_split
from features import decode_image, extract_features
from ml_model import run_training

app = Flask(__name__, static_folder=str(BASE / "frontend"), static_url_path="")
from flask_cors import CORS
CORS(app)
STATE = {"predictions": 0, "history": [], "training": "idle", "error": None}
ZERO_METRICS = {
    "trained": False, "classes": [],
    "counts": {"train": 0, "test": 0, "feature_dim": 0, "pca_components": 0,
               "per_class_train": {}, "per_class_test": {}},
    "models": {}, "kmeans": {},
}
MODEL_FILES = {"KNN": "knn.pkl", "SVM": "svm.pkl", "K-Means": "kmeans.pkl"}


def models_ready():
    return all((MODELS_DIR / filename).exists() for filename in MODEL_FILES.values())


def read_metrics():
    if METRICS_JSON.exists():
        try:
            return json.loads(METRICS_JSON.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    return ZERO_METRICS


# ---------- Dataset diagnostics (open http://127.0.0.1:5000/diagnose) ----------
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
FOOD_DIR = BASE / "data" / "food-101"  # layout created by download_dataset.py


def count_images(folder):
    if not folder.is_dir():
        return 0
    return sum(1 for f in folder.iterdir() if f.suffix.lower() in IMAGE_TYPES)


def safe_count(split):
    """count_split() that reports its error instead of crashing the request."""
    try:
        return count_split(split), None
    except Exception as exc:
        return 0, f"{type(exc).__name__}: {exc}"


def diagnose():
    """Return (checks, problem). problem is None when the dataset is detected."""
    checks, problems = [], []

    def check(name, ok, detail, source=None):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok and source:
            problems.append(f"{source}: {detail}")

    for split in ("train", "test"):
        folder = FOOD_DIR / "images" / split
        check(f"{split} folder", folder.is_dir(), str(folder), "Folder not found")

        counts = {name: count_images(folder / name) for name in CLASSES}
        missing = [name for name, number in counts.items() if not number]
        total = sum(counts.values())
        detail = f"{total} images on disk"
        if missing:
            detail += "; no images for: " + ", ".join(missing)
        check(f"{split} images", not missing, detail, "Missing images")

        seen, error = safe_count(split)
        if error:
            detail = f"count_split('{split}') failed with {error}"
        else:
            detail = f"count_split('{split}') returned {seen}, disk has {total}"
        # Blame the code only when the files really are there
        source = "backend/dataset.py or config.py" if total else None
        check(f"{split} seen by code", not error and seen, detail, source)

    try:
        ready, detail = table_is_complete(CLASSES), "data/nutrition/calories_table.csv"
    except Exception as exc:
        ready, detail = False, f"{type(exc).__name__}: {exc}"
    checks.append({"name": "nutrition table (needed to train)",
                   "ok": bool(ready), "detail": detail})

    return checks, (" | ".join(problems) or None)


def find_dataset_copies():
    """Look for 'pizza' image folders in and next to the project (slow)."""
    skip = {".git", "node_modules", "venv", ".venv", "__pycache__", "AppData"}
    top = BASE.resolve().parent
    found = []
    for root, dirs, _ in os.walk(top):
        depth = len(Path(root).relative_to(top).parts)
        dirs[:] = [d for d in dirs if d not in skip and depth < 7]
        if Path(root).name == "pizza":
            number = count_images(Path(root))
            if number:
                found.append(f"{root}  ({number} images)")
    return found


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/diagnose")
def diagnose_page():
    checks, problem = diagnose()
    rows = "".join(
        f"<tr><td>{'OK' if c['ok'] else 'PROBLEM'}</td><td>{escape(c['name'])}</td>"
        f"<td>{escape(c['detail'])}</td></tr>" for c in checks
    )
    paths = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, Path)}
    path_list = "".join(
        f"<li>{escape(k)} = {escape(v)} (exists: {v.exists()})</li>" for k, v in paths.items()
    )
    copies = "".join(f"<li>{escape(c)}</li>" for c in find_dataset_copies())
    colour = "#b00020" if problem else "#1b7f3a"
    return (
        "<!doctype html><meta charset='utf-8'><title>Dataset check</title>"
        "<body style='font-family:sans-serif;padding:16px'>"
        f"<h2 style='color:{colour}'>{escape(problem or 'Dataset detected')}</h2>"
        f"<table border='1' cellpadding='6' style='border-collapse:collapse'>{rows}</table>"
        f"<h3>meta/ folder</h3><p>{'present' if (FOOD_DIR / 'meta').is_dir() else 'not present'}</p>"
        f"<h3>Paths from config.py</h3><ul>{path_list}</ul>"
        f"<h3>'pizza' image folders found</h3><ul>{copies or '<li>none</li>'}</ul>"
    )


@app.get("/api/status")
def status():
    train_count, test_count = safe_count("train")[0], safe_count("test")[0]
    problem = diagnose()[1]
    return jsonify(
        dataset_loaded=bool(train_count and test_count),
        train_images=train_count, test_images=test_count,
        classes=len(CLASSES), calories_table_ready=table_is_complete(CLASSES),
        models_trained=models_ready(), training=STATE["training"],
        error=STATE["error"] or problem, dataset_problem=problem,
        predictions_count=STATE["predictions"],
    )


@app.get("/api/metrics")
def metrics():
    return jsonify(read_metrics())


@app.post("/api/train")
def train():
    if STATE["training"] == "running":
        return jsonify(error="Training is already running."), 409
    if not safe_count("train")[0] or not safe_count("test")[0]:
        reason = diagnose()[1] or "No images found. Open /diagnose for details."
        return jsonify(error=reason), 400
    if not table_is_complete(CLASSES):
        return jsonify(error="Nutrition table is incomplete. Complete all documented rows first."), 400

    def job():
        STATE.update(training="running", error=None)
        try:
            run_training()
            STATE["training"] = "done"
        except Exception as exc:
            STATE.update(training="failed", error=str(exc))

    STATE["training"] = "running"
    threading.Thread(target=job, daemon=True).start()
    return jsonify(message="Training started."), 202


@app.post("/api/predict-image")
def predict_image():
    if not models_ready():
        return jsonify(error="Train all models first."), 400
    uploaded = request.files.get("file")
    image = decode_image(uploaded.read()) if uploaded else None
    if image is None:
        return jsonify(error="Upload a valid JPG or PNG image."), 400
    model_name = request.form.get("model", "SVM")
    if model_name not in MODEL_FILES:
        return jsonify(error="Unknown model."), 400
    try:
        grams_raw = request.form.get("grams", "").strip()
        grams = float(grams_raw) if grams_raw else None
        if grams is not None and grams <= 0:
            raise ValueError("Weight must be greater than zero.")
        features = extract_features(image).reshape(1, -1)

        if model_name == "K-Means":
            bundle = joblib.load(MODELS_DIR / MODEL_FILES[model_name])
            transformed = bundle["prep"].transform(features)
            cluster_id = int(bundle["kmeans"].predict(transformed)[0])
            info = bundle["clusters"][str(cluster_id)]
            weight = grams if grams is not None else float(info["mean_default_serving_g"])
            kcal100 = float(info["mean_kcal_per_100g"])
            label = info["majority_class"]
            result = {
                "model": model_name, "cluster": cluster_id,
                "majority_class": label, "purity": info["purity"],
                "distribution": info["distribution"], "confidence": info["purity"],
                "kcal_per_100g": kcal100, "grams": weight,
                "grams_source": "user" if grams is not None else "cluster_average_serving",
                "kcal": round(kcal100 * weight / 100, 1),
            }
        else:
            classifier = joblib.load(MODELS_DIR / MODEL_FILES[model_name])
            probabilities = classifier.predict_proba(features)[0]
            top_indices = np.argsort(probabilities)[::-1][:3]
            top = [{"class": str(classifier.classes_[i]),
                    "confidence": float(probabilities[i])} for i in top_indices]
            label = top[0]["class"]
            result = {"model": model_name, "top3": top, **estimate(label, grams)}
            result["confidence"] = top[0]["confidence"]

        STATE["predictions"] += 1
        STATE["history"].append({
            "n": STATE["predictions"], "model": model_name,
            "label": label, "kcal": result["kcal"],
        })
        result["predictions_count"] = STATE["predictions"]
        return jsonify(result)
    except (ValueError, KeyError, OSError) as exc:
        return jsonify(error=str(exc)), 400


@app.post("/api/validate")
def validate():
    if not models_ready():
        return jsonify(error="Train the models first."), 400
    body = request.get_json(silent=True) or {}
    model_name = body.get("model", "SVM")
    if model_name not in ("KNN", "SVM"):
        return jsonify(error="Live validation is available for KNN and SVM only."), 400
    n = max(1, min(int(body.get("n", 50)), 500))
    test_file = PROC_DIR / "test.npz"
    if not test_file.exists():
        return jsonify(error="Processed test split is missing. Train again."), 400
    data = np.load(test_file)
    indices = np.random.default_rng().choice(
        len(data["y"]), size=min(n, len(data["y"])), replace=False
    )
    classifier = joblib.load(MODELS_DIR / MODEL_FILES[model_name])
    predictions = classifier.predict(data["X"][indices])
    rows = [{"true": str(data["y"][i]), "pred": str(pred),
             "correct": bool(data["y"][i] == pred)}
            for i, pred in zip(indices, predictions)]
    correct = sum(row["correct"] for row in rows)
    return jsonify(model=model_name, tested=len(rows), correct=correct,
                   accuracy=correct / len(rows), rows=rows)


@app.get("/api/history.csv")
def history_csv():
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["n", "model", "label", "kcal"])
    writer.writeheader()
    writer.writerows(STATE["history"])
    return Response(output.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=predictions.csv"})


@app.post("/api/reset")
def reset():
    body = request.get_json(silent=True) or {}
    STATE.update(predictions=0, history=[], error=None)
    if body.get("wipe_models"):
        if ART.exists():
            shutil.rmtree(ART)
        STATE["training"] = "idle"
    return jsonify(ok=True, metrics=read_metrics(),
                   predictions_count=STATE["predictions"])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)