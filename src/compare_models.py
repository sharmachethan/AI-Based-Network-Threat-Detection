"""Compare the saved baseline with a new tree model on identical local splits.

Run only on the original prepared CIC-IDS2017 data and split indices. This is
still a random-split study; it does not establish unseen-capture generalization.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
CHUNK_SIZE = 10_000
BASELINE_THRESHOLD = 0.60
THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)


def score_subset(csv_path, sorted_indices, models, features):
    """Sequentially scan the CSV, holding only selected labels and scores."""
    labels = []
    scores = {name: [] for name in models}
    elapsed = {name: 0.0 for name in models}
    position = 0
    for chunk in pd.read_csv(csv_path, chunksize=CHUNK_SIZE, low_memory=False):
        end = position + len(chunk)
        left = np.searchsorted(sorted_indices, position)
        right = np.searchsorted(sorted_indices, end)
        if left != right:
            selected = chunk.iloc[sorted_indices[left:right] - position]
            X = selected[features].replace([np.inf, -np.inf], np.nan)
            labels.append(selected["Target"].to_numpy(dtype=np.int8))
            for name, model in models.items():
                start = time.perf_counter()
                attack_index = list(model.classes_).index(1)
                probabilities = model.predict_proba(X)[:, attack_index]
                elapsed[name] += time.perf_counter() - start
                scores[name].append(probabilities.astype(np.float32))
        position = end
    if sum(len(part) for part in labels) != len(sorted_indices):
        raise ValueError("CSV row count does not match saved split indices")
    return (np.concatenate(labels),
            {name: np.concatenate(parts) for name, parts in scores.items()},
            elapsed)


def metrics(y, scores, threshold, elapsed_seconds=None):
    predicted = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = map(int, confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    return {
        "threshold": float(threshold), "records": int(len(y)),
        "true_negatives": tn, "false_positives": fp,
        "false_negatives": fn, "true_positives": tp,
        "accuracy": float((tn + tp) / len(y)),
        "attack_precision": float(precision_score(y, predicted, zero_division=0)),
        "attack_recall": float(recall_score(y, predicted, zero_division=0)),
        "attack_f1": float(f1_score(y, predicted, zero_division=0)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "false_positive_rate": float(fp / (tn + fp)) if tn + fp else None,
        "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
        "prediction_seconds": elapsed_seconds,
        "mean_prediction_ms_per_row":
            float(elapsed_seconds / len(y) * 1000) if elapsed_seconds is not None else None,
    }


def choose_threshold(y, scores, minimum_recall):
    """Minimize validation false positives while retaining baseline recall."""
    candidates = [metrics(y, scores, value) for value in THRESHOLDS]
    eligible = [item for item in candidates
                if item["attack_recall"] >= minimum_recall]
    if eligible:
        chosen = min(eligible, key=lambda item: (item["false_positives"],
                                                  -item["attack_f1"], -item["threshold"]))
        policy = "Fewest validation false positives with recall >= baseline recall"
    else:
        chosen = max(candidates, key=lambda item: (item["attack_f1"],
                                                   -item["false_positives"]))
        policy = "Recall constraint infeasible; highest validation attack F1"
    return chosen["threshold"], policy, chosen


def main():
    data = ROOT / "data"
    model_dir = ROOT / "models"
    report = ROOT / "reports" / "model_comparison.json"
    alternative_path = model_dir / "hist_gradient_boosting.joblib"
    paths = [data / "binary_network_flows.csv", data / "training_sample.csv",
             data / "sample_indices.npy", data / "threshold_validation_indices.npy",
             data / "test_indices.npy", model_dir / "logistic_regression_baseline.joblib"]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required local files: " + ", ".join(missing))
    if report.exists() or alternative_path.exists():
        raise FileExistsError("Existing comparison output found; rename it before rerunning")

    sample_idx = np.load(data / "sample_indices.npy")
    validation_idx = np.sort(np.load(data / "threshold_validation_indices.npy"))
    test_idx = np.sort(np.load(data / "test_indices.npy"))
    if any(len(np.unique(x)) != len(x) for x in (sample_idx, validation_idx, test_idx)):
        raise ValueError("Duplicate row indices in saved splits")
    if any(len(np.intersect1d(a, b)) for a, b in
           ((sample_idx, validation_idx), (sample_idx, test_idx),
            (validation_idx, test_idx))):
        raise ValueError("Training sample, threshold validation and test must be disjoint")

    saved = joblib.load(model_dir / "logistic_regression_baseline.joblib")
    baseline = saved["model"]
    features = saved["feature_columns"]
    sample = pd.read_csv(data / "training_sample.csv", low_memory=False)
    if len(sample) != len(sample_idx):
        raise ValueError("Training sample length differs from sample indices")
    X = sample[features].replace([np.inf, -np.inf], np.nan)
    y = sample["Target"].to_numpy(dtype=np.int8)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Training sample must contain both binary classes")
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    alternative = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", HistGradientBoostingClassifier(
            max_iter=80, max_leaf_nodes=15, early_stopping=False, random_state=42
        )),
    ])
    print(f"Fitting tree model on {len(X_train):,} training rows...", flush=True)
    fit_start = time.perf_counter()
    alternative.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - fit_start
    models = {"logistic_regression": baseline, "hist_gradient_boosting": alternative}

    print("Scoring the separate threshold-validation rows...", flush=True)
    val_y, val_scores, val_times = score_subset(paths[0], validation_idx, models, features)
    baseline_val = metrics(val_y, val_scores["logistic_regression"],
                           BASELINE_THRESHOLD, val_times["logistic_regression"])
    chosen, policy, selected = choose_threshold(
        val_y, val_scores["hist_gradient_boosting"], baseline_val["attack_recall"]
    )
    alternative_val = metrics(val_y, val_scores["hist_gradient_boosting"],
                              chosen, val_times["hist_gradient_boosting"])
    print(f"Validation selected alternative threshold {chosen:.2f}; {policy}", flush=True)

    print("Scoring the untouched random-split test rows...", flush=True)
    test_y, test_scores, test_times = score_subset(paths[0], test_idx, models, features)
    results = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation": "shared held-out random test split; NOT group-aware or unseen-family",
        "limitations": ["Related flow and capture contexts may span random partitions.",
                        "Neither score calibration nor live traffic performance is established.",
                        "A threshold selected on validation may not satisfy its recall target on test."],
        "training_rows": int(len(X_train)), "features": len(features),
        "sklearn_version": sklearn.__version__,
        "alternative_fit_seconds": fit_seconds,
        "threshold_selection_policy": policy,
        "alternative_validation_candidate": selected,
        "validation": {"logistic_regression": baseline_val,
                       "hist_gradient_boosting": alternative_val},
        "test": {
            "logistic_regression": metrics(test_y, test_scores["logistic_regression"],
                                           BASELINE_THRESHOLD, test_times["logistic_regression"]),
            "hist_gradient_boosting": metrics(test_y, test_scores["hist_gradient_boosting"],
                                              chosen, test_times["hist_gradient_boosting"]),
        },
    }
    alternative_path.parent.mkdir(exist_ok=True)
    report.parent.mkdir(exist_ok=True)
    joblib.dump({"model": alternative, "feature_columns": features}, alternative_path)
    report.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Comparison written to {report}")
    for name, result in results["test"].items():
        print(f"{name}: threshold={result['threshold']:.2f}, "
              f"recall={result['attack_recall']:.4f}, precision={result['attack_precision']:.4f}, "
              f"F1={result['attack_f1']:.4f}, FP={result['false_positives']:,}, "
              f"FN={result['false_negatives']:,}")


if __name__ == "__main__":
    main()
