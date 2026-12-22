import json
import time
from collections import Counter

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, classification_report, confusion_matrix,
    f1_score, normalized_mutual_info_score, precision_score, recall_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from calories import load_table, table_is_complete
from config import *
from dataset import build_features


def prep_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
    ])


def full_pipeline(classifier):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", classifier),
    ])


def evaluate(name, model, X, y, classes):
    started = time.time()
    pred = model.predict(X)
    elapsed = time.time() - started
    return {
        "model": name,
        "accuracy": float(accuracy_score(y, pred)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y, pred, average="weighted", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y, pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=classes).tolist(),
        "per_class": classification_report(y, pred, labels=classes,
                                           output_dict=True, zero_division=0),
        "predict_seconds": float(elapsed),
    }


def cv_scores(grid, folds=5):
    best_index = grid.best_index_
    return [float(grid.cv_results_[f"split{i}_test_score"][best_index])
            for i in range(folds)]


def train_knn(X, y, cv):
    grid = GridSearchCV(
        full_pipeline(KNeighborsClassifier()),
        {
            "clf__n_neighbors": [3, 5, 9, 15],
            "clf__weights": ["uniform", "distance"],
            "clf__metric": ["euclidean", "cosine"],
        },
        cv=cv, scoring="accuracy", n_jobs=-1, refit=True,
    )
    grid.fit(X, y)
    return grid


def train_svm(X, y, cv):
    grid = GridSearchCV(
        full_pipeline(SVC(class_weight="balanced")),
        [
            {
                "clf__kernel": ["rbf"],
                "clf__C": [1, 5, 10],
                "clf__gamma": ["scale", 0.001],
            },
            {
                "clf__kernel": ["linear"],
                "clf__C": [0.1, 0.5, 1],
            },
        ],
        cv=cv, scoring="accuracy", n_jobs=-1, refit=True,
    )
    grid.fit(X, y)
    params = {key.replace("clf__", ""): value for key, value in grid.best_params_.items()}
    final = full_pipeline(
        SVC(probability=True, class_weight="balanced", random_state=SEED, **params)
    ).fit(X, y)
    return grid, final


def describe_clusters(kmeans, labels, nutrition):
    output = {}
    kcal_by_class = nutrition["kcal_per_100g"].astype(float).to_dict()
    serving_by_class = nutrition["default_serving_g"].astype(float).to_dict()
    for cluster_id in range(kmeans.n_clusters):
        members = labels[kmeans.labels_ == cluster_id]
        if not len(members):
            continue
        names, counts = np.unique(members, return_counts=True)
        order = np.argsort(counts)[::-1]
        output[str(cluster_id)] = {
            "size": int(len(members)),
            "majority_class": str(names[order[0]]),
            "purity": float(counts[order[0]] / len(members)),
            "distribution": {str(names[i]): int(counts[i]) for i in order[:5]},
            "mean_kcal_per_100g": float(np.mean([kcal_by_class[x] for x in members])),
            "mean_default_serving_g": float(np.mean([serving_by_class[x] for x in members])),
        }
    return output


def train_kmeans(X_train, y_train, X_test, y_test, n_clusters, nutrition):
    prep = prep_pipeline().fit(X_train)
    z_train, z_test = prep.transform(X_train), prep.transform(X_test)
    max_k = min(15, len(z_train) - 1)
    ks = list(range(2, max_k + 1))
    inertias, silhouettes = [], []
    sample = z_train[:min(2000, len(z_train))]
    for k in ks:
        candidate = KMeans(
            n_clusters=k, n_init=10, max_iter=300, random_state=SEED
        ).fit(z_train)
        inertias.append(float(candidate.inertia_))
        silhouettes.append(float(silhouette_score(
            sample, candidate.predict(sample), sample_size=min(2000, len(sample)),
            random_state=SEED
        )))
    kmeans = KMeans(
        n_clusters=n_clusters, n_init=15, max_iter=300, random_state=SEED
    ).fit(z_train)
    predicted = kmeans.predict(z_test)
    clusters = describe_clusters(kmeans, y_train, nutrition)
    test_sample = z_test[:min(2000, len(z_test))]
    test_labels = kmeans.predict(test_sample)
    result = {
        "k": int(n_clusters),
        "elbow": {"k": ks, "inertia": inertias, "silhouette": silhouettes},
        "silhouette_test": float(silhouette_score(test_sample, test_labels)),
        "ari_test": float(adjusted_rand_score(y_test, predicted)),
        "nmi_test": float(normalized_mutual_info_score(y_test, predicted)),
        "clusters": clusters,
    }
    return {"prep": prep, "kmeans": kmeans, "clusters": clusters}, result


def run_training():
    if not table_is_complete(CLASSES):
        raise ValueError(
            "calories_table.csv is incomplete. Fill kcal_per_100g, default_serving_g "
            "and source_url for every class using documented nutrition sources."
        )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, paths_train = build_features("train")
    X_test, y_test, paths_test = build_features("test")
    np.savez_compressed(PROC_DIR / "train.npz", X=X_train, y=y_train, paths=paths_train)
    np.savez_compressed(PROC_DIR / "test.npz", X=X_test, y=y_test, paths=paths_test)

    classes = sorted(set(y_train))
    if len(classes) < 2:
        raise ValueError("At least two classes are required for training.")
    nutrition = load_table()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("[train] Training KNN...", flush=True)
    t0 = time.time()
    knn_grid = train_knn(X_train, y_train, cv)
    print(f"[train] KNN finished in {time.time() - t0:.1f}s | best={knn_grid.best_params_}", flush=True)

    print("[train] Training SVM...", flush=True)
    t0 = time.time()
    svm_grid, svm = train_svm(X_train, y_train, cv)
    print(f"[train] SVM finished in {time.time() - t0:.1f}s | best={svm_grid.best_params_}", flush=True)

    print("[train] Training KMeans...", flush=True)
    t0 = time.time()
    kmeans_bundle, kmeans_result = train_kmeans(
        X_train, y_train, X_test, y_test, len(classes), nutrition
    )
    print(f"[train] KMeans finished in {time.time() - t0:.1f}s", flush=True)

    knn_result = evaluate("KNN", knn_grid.best_estimator_, X_test, y_test, classes)
    knn_result.update(best_params=knn_grid.best_params_, cv_scores=cv_scores(knn_grid))
    svm_result = evaluate("SVM", svm, X_test, y_test, classes)
    svm_result.update(best_params=svm_grid.best_params_, cv_scores=cv_scores(svm_grid))

    joblib.dump(knn_grid.best_estimator_, MODELS_DIR / "knn.pkl")
    joblib.dump(svm, MODELS_DIR / "svm.pkl")
    joblib.dump(kmeans_bundle, MODELS_DIR / "kmeans.pkl")

    metrics = {
        "trained": True,
        "classes": classes,
        "counts": {
            "train": int(len(y_train)), "test": int(len(y_test)),
            "feature_dim": int(X_train.shape[1]),
            "pca_components": 0,
            "per_class_train": dict(Counter(map(str, y_train))),
            "per_class_test": dict(Counter(map(str, y_test))),
        },
        "models": {"KNN": knn_result, "SVM": svm_result},
        "kmeans": kmeans_result,
    }
    METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("[train] All done! Metrics saved.", flush=True)
    return metrics