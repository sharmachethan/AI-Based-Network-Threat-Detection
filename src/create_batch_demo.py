"""Create a small demonstration CSV from local CIC binary flow records.

This is a demo input generator, not an evaluation or a new model training step.
Source labels are used only to choose optional attack examples and are not exported.
"""

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--attacks-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.count <= 1000:
        parser.error("--count must be between 1 and 1000")
    model_path = ROOT / "models" / "logistic_regression_baseline.joblib"
    source = ROOT / "data" / "binary_network_flows.csv"
    if not model_path.exists() or not source.exists():
        parser.error("The local model and data/binary_network_flows.csv are required")
    features = joblib.load(model_path)["feature_columns"]
    output = ROOT / "data" / "batch_demo.csv"
    count = 0
    offset = 0
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["flow_id", *features])
        for chunk in pd.read_csv(source, usecols=[*features, "Target"], chunksize=10_000):
            numeric = chunk[features].apply(pd.to_numeric, errors="coerce")
            finite = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)
            if args.attacks_only:
                finite &= chunk["Target"].eq(1).to_numpy()
            for position in np.flatnonzero(finite):
                writer.writerow([f"demo-source-row-{offset + position}",
                                 *numeric.iloc[position].tolist()])
                count += 1
                if count == args.count:
                    break
            if count == args.count:
                break
            offset += len(chunk)
    if count == 0:
        output.unlink()
        parser.error("No finite matching records found in the source file")
    print(f"Saved {count} labelled-source demo rows to {output}")
    print("The CSV contains no source labels or verified live traffic.")


if __name__ == "__main__":
    main()
