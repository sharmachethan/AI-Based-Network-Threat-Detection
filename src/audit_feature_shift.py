"""Describe sampled benign feature distributions across capture days.

This is a post-hoc diagnostic, not a model evaluation or threshold search.
"""
import json
import math
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd

from src.evaluate_capture_holdout import ROOT, capture_day, sample_file

PER_FILE = 4000
REFERENCE_DAY = "wednesday"


def finite_number(value):
    number = float(value)
    return number if math.isfinite(number) else None


def describe(frame, features):
    numeric = frame[features].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    result = {}
    for feature in features:
        values = numeric[feature].dropna()
        if values.empty:
            result[feature] = {"finite_fraction": 0.0, "median": None, "iqr": None}
            continue
        q1, median, q3 = np.quantile(values.to_numpy(dtype=np.float64),
                                      [0.25, 0.5, 0.75])
        result[feature] = {
            "finite_fraction": float(len(values) / len(frame)),
            "median": finite_number(median),
            "iqr": finite_number(q3 - q1),
        }
    return result


def main():
    source = ROOT / "MachineLearningCSV" / "MachineLearningCVE"
    paths = sorted(source.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No original capture CSVs found in {source}")

    saved = joblib.load(ROOT / "models" / "logistic_regression_baseline.joblib")
    features = list(saved["feature_columns"])
    by_day = defaultdict(list)
    sources = []

    for index, path in enumerate(paths):
        frame, seen = sample_file(path, features, PER_FILE, 2026 + index)
        benign = frame.loc[frame["Label"].str.upper() == "BENIGN", features]
        day = capture_day(path)
        sources.append({
            "file": path.name, "day": day, "source_labelled_rows": seen,
            "sampled_rows": len(frame), "sampled_benign_rows": len(benign),
        })
        if not benign.empty:
            by_day[day].append(benign)
        print(f"{path.name}: {len(benign)} benign in {len(frame)} sampled rows",
              flush=True)

    if REFERENCE_DAY not in by_day:
        raise ValueError("No sampled benign Wednesday rows; cannot compare days")

    days = {}
    for day, parts in sorted(by_day.items()):
        frame = pd.concat(parts, ignore_index=True)
        days[day] = {
            "sampled_benign_rows": len(frame),
            "features": describe(frame, features),
        }

    reference = days[REFERENCE_DAY]["features"]
    shifts = {}
    for day, item in days.items():
        if day == REFERENCE_DAY:
            continue
        ranked = []
        for feature, current in item["features"].items():
            baseline = reference[feature]
            width = baseline["iqr"]
            if (current["median"] is None or baseline["median"] is None
                    or width is None or width <= 0):
                continue
            delta = current["median"] - baseline["median"]
            score = finite_number(abs(delta) / width)
            if score is not None:
                ranked.append({
                    "feature": feature,
                    "median_shift_in_reference_iqr": score,
                    "median_delta": finite_number(delta),
                })
        shifts[day] = sorted(
            ranked, key=lambda row: row["median_shift_in_reference_iqr"],
            reverse=True,
        )[:15]

    report = {
        "reference_day": REFERENCE_DAY,
        "sampling": "Uniform sample of up to 4,000 labelled rows per source file; "
                    "only sampled BENIGN rows are compared. Files have equal "
                    "sample caps, so day summaries are not population weighted.",
        "feature_count": len(features),
        "sources": sources,
        "days": days,
        "top_median_shifts": shifts,
        "limitations": [
            "Descriptive within-dataset analysis; it does not identify a cause.",
            "The audit uses test-day labels after evaluation and must not tune "
            "a model or threshold for those held-out tests.",
            "Zero-IQR Wednesday features are excluded from the shift ranking "
            "but remain in the per-day feature summaries.",
        ],
    }
    output = ROOT / "reports" / "feature_shift_wednesday_benign.json"
    output.parent.mkdir(exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
