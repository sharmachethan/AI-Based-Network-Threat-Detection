"""Measure saved-model inference on a small local feature CSV, without writing predictions.

The benchmark measures this computer and this input shape, not detection quality.
Run it outside pytest, after creating data/batch_demo.csv.
"""

import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent.parent


def measure(model_path: Path, csv_path: Path, batch_runs: int = 20,
            single_runs: int = 100) -> dict:
    saved = joblib.load(model_path)
    model = saved["model"]
    features = list(saved["feature_columns"])
    if not features or len(features) != len(set(features)):
        raise ValueError("Saved model has an invalid feature schema")
    frame = pd.read_csv(csv_path, nrows=1000)
    missing = set(features) - set(frame.columns)
    if missing:
        raise ValueError(f"Input CSV lacks {len(missing)} model features")
    if frame.empty:
        raise ValueError("Input CSV contains no rows")
    X = frame[features].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Benchmark CSV must have finite numeric feature values")
    if batch_runs < 1 or single_runs < 1:
        raise ValueError("Run counts must be positive")

    model.predict_proba(X)  # Warm up the pipeline before timing.
    model.predict_proba(X.iloc[:1])
    batch_times = []
    for _ in range(batch_runs):
        start = time.perf_counter()
        model.predict_proba(X)
        batch_times.append(time.perf_counter() - start)
    single_times = []
    for _ in range(single_runs):
        start = time.perf_counter()
        model.predict_proba(X.iloc[:1])
        single_times.append((time.perf_counter() - start) * 1000)

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_path.name,
        "input": csv_path.name,
        "rows": len(X),
        "features": len(features),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "scikit_learn": sklearn.__version__,
        "batch_runs": batch_runs,
        "single_runs": single_runs,
        "median_batch_seconds": statistics.median(batch_times),
        "median_batch_rows_per_second": len(X) / statistics.median(batch_times),
        "median_single_ms": statistics.median(single_times),
        "p95_single_ms": float(np.percentile(single_times, 95)),
        "scope": "Local warmed pipeline predict_proba only; excludes CSV parsing, HTTP, database, and feature extraction. Not an accuracy evaluation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "batch_demo.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "local_benchmark.json")
    args = parser.parse_args()
    model = ROOT / "models" / "logistic_regression_baseline.joblib"
    for path in (model, args.input):
        if not path.is_file():
            parser.error(f"Required file missing: {path}")
    if args.output.exists():
        parser.error(f"Output exists; rename or remove it before rerunning: {args.output}")
    result = measure(model, args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")
    print(f"Median batch: {result['median_batch_rows_per_second']:.0f} rows/s; "
          f"single row: {result['median_single_ms']:.2f} ms (p95 {result['p95_single_ms']:.2f} ms)")


if __name__ == "__main__":
    main()
