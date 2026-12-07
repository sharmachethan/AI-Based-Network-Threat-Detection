"""Audit per-family errors and exact-feature overlap on the saved random split.

Feature overlap compares parsed numeric vectors with the 80k rows used for
training. It is an audit signal, not a substitute for capture-aware validation.
"""

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.compare_models import metrics

ROOT = Path(__file__).resolve().parent.parent
CHUNK_SIZE = 10_000


def feature_hashes(frame, features):
    numeric = frame[features].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan).astype("float64")
    return pd.util.hash_pandas_object(numeric, index=False).to_numpy(dtype=np.uint64), numeric


def audit():
    data = ROOT / "data"
    model_dir = ROOT / "models"
    report_path = ROOT / "reports" / "error_audit.json"
    comparison_path = ROOT / "reports" / "model_comparison.json"
    inputs = [data / "training_sample.csv", data / "binary_network_flows.csv",
              data / "test_indices.npy", data / "sample_indices.npy",
              model_dir / "logistic_regression_baseline.joblib",
              model_dir / "hist_gradient_boosting.joblib", comparison_path]
    missing = [str(path) for path in inputs if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required local files: " + ", ".join(missing))
    if report_path.exists():
        raise FileExistsError("Audit report exists; rename it before rerunning")
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    if comparison.get("evaluation") != "shared held-out random test split; NOT group-aware or unseen-family":
        raise ValueError("Unexpected comparison report; do not mix different evaluations")
    loaded = {
        "logistic_regression": joblib.load(inputs[4]),
        "hist_gradient_boosting": joblib.load(inputs[5]),
    }
    features = loaded["logistic_regression"]["feature_columns"]
    if loaded["hist_gradient_boosting"]["feature_columns"] != features:
        raise ValueError("Model feature lists differ")
    models = {key: obj["model"] for key, obj in loaded.items()}
    thresholds = {key: comparison["test"][key]["threshold"] for key in models}

    sample = pd.read_csv(data / "training_sample.csv", low_memory=False)
    sample_indices = np.load(data / "sample_indices.npy")
    test_indices = np.sort(np.load(data / "test_indices.npy"))
    if len(sample_indices) != len(sample) or len(np.intersect1d(sample_indices, test_indices)):
        raise ValueError("Sample and test indices are inconsistent or overlap")
    fit_positions, _, _, _ = train_test_split(
        np.arange(len(sample)), sample["Target"].to_numpy(),
        test_size=.20, random_state=42, stratify=sample["Target"]
    )
    train_hashes, _ = feature_hashes(sample.iloc[fit_positions], features)
    unique_train_hashes = np.unique(train_hashes)
    training_families = set(sample.iloc[fit_positions]["Original_Label"].astype(str).str.strip())

    counts = defaultdict(lambda: defaultdict(lambda: {"records": 0, "errors": 0}))
    true_parts = []
    score_parts = {name: [] for name in models}
    overlap_parts = []
    position = 0
    for chunk in pd.read_csv(data / "binary_network_flows.csv",
                             chunksize=CHUNK_SIZE, low_memory=False):
        end = position + len(chunk)
        left = np.searchsorted(test_indices, position)
        right = np.searchsorted(test_indices, end)
        if left < right:
            selected = chunk.iloc[test_indices[left:right] - position]
            hashes, X = feature_hashes(selected, features)
            overlap = np.isin(hashes, unique_train_hashes)
            overlap_parts.append(overlap)
            y = selected["Target"].to_numpy(dtype=np.int8)
            true_parts.append(y)
            families = selected["Original_Label"].astype(str).str.strip().to_numpy()
            for name, model in models.items():
                probability = model.predict_proba(X)[:, list(model.classes_).index(1)]
                score_parts[name].append(probability.astype(np.float32))
                predicted = probability >= thresholds[name]
                for family in np.unique(families):
                    mask = families == family
                    entry = counts[name][family]
                    entry["records"] += int(mask.sum())
                    entry["errors"] += int((predicted[mask] != y[mask]).sum())
        position = end
    if sum(len(part) for part in true_parts) != len(test_indices):
        raise ValueError("Test indices are not compatible with binary CSV")

    y = np.concatenate(true_parts)
    overlap = np.concatenate(overlap_parts)
    results = {}
    for name, parts in score_parts.items():
        scores = np.concatenate(parts)
        threshold = thresholds[name]
        overall = metrics(y, scores, threshold)
        expected = comparison["test"][name]
        for key in ("true_negatives", "false_positives", "false_negatives", "true_positives"):
            if overall[key] != expected[key]:
                raise ValueError(f"{name} does not reproduce the comparison confusion matrix")
        results[name] = {
            "exact_feature_overlap": metrics(y[overlap], scores[overlap], threshold)
                if overlap.any() else None,
            "no_exact_feature_overlap": metrics(y[~overlap], scores[~overlap], threshold)
                if (~overlap).any() else None,
            "families": {family: {**stats,
                       "error_rate": stats["errors"] / stats["records"],
                       "appeared_in_training_fit": family in training_families}
                       for family, stats in sorted(counts[name].items())},
        }
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation": "random-split error audit; not unseen-family validation",
        "test_records": int(len(y)),
        "exact_feature_overlap_rows": int(overlap.sum()),
        "exact_feature_overlap_fraction": float(overlap.mean()),
        "training_fit_rows": int(len(fit_positions)),
        "limitations": [
            "Overlap uses hashes of parsed numeric feature vectors only; hash collisions are possible.",
            "Nonmatching features may still share the same capture day, host or attack context.",
            "Family labels are source labels used only for reporting, never inference.",
        ],
        "models": results,
    }
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Exact training-feature overlaps in test: {overlap.sum():,} / {len(y):,}")
    print(f"Saved audit to {report_path}")
    return report


if __name__ == "__main__":
    audit()
