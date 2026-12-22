"""Build a training-only feature reference profile for Threat Desk.

This script is intentionally standalone: it does not modify the model, API,
database, dashboard, or source datasets. It fails closed unless the reconstructed
fit split's preprocessing statistics match the saved model artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "data" / "training_sample.csv"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "logistic_regression_baseline.joblib"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "reference_profile_training_v1.json"
PROFILE_VERSION = "1.0.0"
RANDOM_STATE = 42
TEST_SIZE = 0.20
EXCLUDED = {"Target", "Original_Label"}
QUANTILES = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_number(value: Any):
    if value is None or pd.isna(value):
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def build_feature_summary(frame: pd.DataFrame) -> dict:
    summary = {}
    n = len(frame)
    for name in frame.columns:
        series = pd.to_numeric(frame[name], errors="coerce")
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
        finite = np.isfinite(arr)
        finite_values = arr[finite]
        missing_count = int(pd.isna(series).sum())
        pos_inf = int(np.isposinf(arr).sum())
        neg_inf = int(np.isneginf(arr).sum())
        zeros = int(np.count_nonzero(finite_values == 0))
        if len(finite_values):
            q = np.quantile(finite_values, QUANTILES)
            minimum, maximum = float(np.min(finite_values)), float(np.max(finite_values))
            median = float(np.median(finite_values))
            iqr = float(q[4] - q[2])
            quantile_map = {str(p): _json_number(v) for p, v in zip(QUANTILES, q)}
        else:
            minimum = maximum = median = iqr = None
            quantile_map = {str(p): None for p in QUANTILES}
        unique_count = int(np.unique(finite_values).size)
        zero_prop = zeros / len(finite_values) if len(finite_values) else None
        summary[str(name)] = {
            "row_count": n,
            "finite_count": int(finite.sum()),
            "missing_count": missing_count,
            "positive_infinity_count": pos_inf,
            "negative_infinity_count": neg_inf,
            "zero_count": zeros,
            "zero_proportion_among_finite": _json_number(zero_prop),
            "minimum": _json_number(minimum),
            "maximum": _json_number(maximum),
            "median": _json_number(median),
            "iqr": _json_number(iqr),
            "quantiles": quantile_map,
            "unique_finite_values": unique_count,
            "is_constant": bool(unique_count == 1),
            "is_all_missing_or_nonfinite": bool(len(finite_values) == 0),
            "is_zero_heavy_90pct": bool(zero_prop is not None and zero_prop >= 0.90),
        }
    return summary


def _find_step(model, name):
    if not hasattr(model, "named_steps") or name not in model.named_steps:
        raise ValueError(f"Expected pipeline step {name!r} was not found.")
    return model.named_steps[name]


def validate_reconstruction(
    x_train: pd.DataFrame, saved: dict, validation_row_count: int, atol: float = 1e-8
) -> dict:
    model = saved.get("model")
    imputer = _find_step(model, "imputer")
    scaler = _find_step(model, "scaler")

    # sklearn's imputer statistics and scaler statistics are the strongest
    # available check that this reconstructed X_train matches the fit data.
    checks = {}
    expected_imputer = np.asarray(imputer.statistics_, dtype=np.float64)
    actual_medians = x_train.median(axis=0, skipna=True).reindex(x_train.columns).to_numpy(dtype=np.float64)
    if expected_imputer.shape != actual_medians.shape:
        raise ValueError("Imputer statistics shape does not match reconstructed feature schema.")
    checks["imputer_statistics_match"] = bool(np.allclose(
        expected_imputer, actual_medians, rtol=1e-7, atol=atol, equal_nan=True
    ))
    if not checks["imputer_statistics_match"]:
        maxdiff = float(np.nanmax(np.abs(expected_imputer - actual_medians)))
        raise ValueError(
            "Reconstructed split does not match the fitted imputer statistics "
            f"(maximum absolute difference {maxdiff:g}). Do not create a profile."
        )

    # Reproduce imputation and StandardScaler's population variance (ddof=0).
    transformed = imputer.transform(x_train)
    expected_mean = np.asarray(scaler.mean_, dtype=np.float64)
    expected_var = np.asarray(scaler.var_, dtype=np.float64)
    actual_mean = np.mean(transformed, axis=0)
    actual_var = np.var(transformed, axis=0, ddof=0)
    checks["scaler_mean_match"] = bool(np.allclose(expected_mean, actual_mean, rtol=1e-7, atol=atol))
    checks["scaler_variance_match"] = bool(np.allclose(expected_var, actual_var, rtol=1e-7, atol=atol))
    if not checks["scaler_mean_match"] or not checks["scaler_variance_match"]:
        raise ValueError(
            "Reconstructed split does not match fitted scaler mean/variance. "
            "Do not create a profile; verify dataset provenance and row order."
        )
    checks["feature_count"] = int(x_train.shape[1])
    checks["fit_row_count"] = int(x_train.shape[0])
    checks["validation_row_count"] = int(validation_row_count)

    # StandardScaler records the number of rows observed during fit.
    seen = np.asarray(scaler.n_samples_seen_)
    if seen.ndim == 0:
        seen_counts = np.repeat(int(seen), x_train.shape[1])
    else:
        seen_counts = seen.astype(np.int64).reshape(-1)
    if seen_counts.size not in (1, x_train.shape[1]):
        raise ValueError("Scaler n_samples_seen_ shape is incompatible with feature schema.")
    if not np.all(seen_counts == len(x_train)):
        raise ValueError(
            "Reconstructed fit row count does not match scaler n_samples_seen_; "
            "do not create a profile."
        )
    checks["scaler_n_samples_seen_match"] = True
    return checks




def reconstruct_training_rows(df: pd.DataFrame, feature_columns: list[str]):
    """Return the exact fit and validation feature frames used by Stage 1."""
    if "Target" not in df.columns:
        raise ValueError("Training sample has no Target column.")
    detected = [
        col for col in df.select_dtypes(include="number").columns
        if col not in EXCLUDED
    ]
    if detected != list(feature_columns):
        raise ValueError(
            "Numeric feature schema/order in training_sample.csv differs from "
            "the saved artifact. Refusing to guess or reorder silently."
        )
    x = df[list(feature_columns)]
    y = df["Target"].astype("int8")
    x_train, x_val, _, _ = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return x_train, x_val

def generate_profile(data_path: Path, model_path: Path, output_path: Path) -> dict:
    for path in (data_path, model_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing profile: {output_path}. "
            "Choose a new output path explicitly."
        )

    saved = joblib.load(model_path)  # Only load artifacts you trust.
    if not isinstance(saved, dict) or "model" not in saved or "feature_columns" not in saved:
        raise ValueError("Unexpected model artifact structure.")
    feature_columns = list(saved["feature_columns"])
    df = pd.read_csv(data_path, low_memory=True)
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Training sample is missing model features: {missing}")
    if "Target" not in df.columns:
        raise ValueError("Training sample has no Target column.")

    # Mirror src/train_baseline.py exactly: numeric columns excluding labels,
    # preserve CSV column order, stratified 80/20 split, seed 42.
    detected = [
        col for col in df.select_dtypes(include="number").columns
        if col not in EXCLUDED
    ]
    if detected != feature_columns:
        raise ValueError(
            "Numeric feature schema/order in training_sample.csv differs from "
            "the saved artifact. Refusing to guess or reorder silently."
        )
    x_train, x_val = reconstruct_training_rows(df, feature_columns)
    checks = validate_reconstruction(x_train, saved, validation_row_count=len(x_val))
    profile = {
        "profile_version": PROFILE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "primary operational drift reference; training rows only",
        "reference_population": "X_train used by src/train_baseline.py",
        "dataset": {
            "path_at_generation": str(data_path.resolve()),
            "sha256": sha256_file(data_path),
            "rows_in_training_sample_csv": int(len(df)),
            "columns_in_training_sample_csv": list(df.columns),
        },
        "model_artifact": {
            "path_at_generation": str(model_path.resolve()),
            "sha256": sha256_file(model_path),
        },
        "split": {
            "script": "src/train_baseline.py",
            "method": "sklearn.model_selection.train_test_split",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratify": "Target",
            "fit_rows": int(len(x_train)),
            "validation_rows": int(len(x_val)),
            "feature_count": int(len(feature_columns)),
            "validation_rows_excluded_from_profile": True,
        },
        "reconstruction_validation": checks,
        "feature_columns": feature_columns,
        "feature_summary": build_feature_summary(x_train),
        "notes": [
            "Raw model-input features are summarized before imputation and scaling.",
            "Missing and infinite values are reported separately.",
            "Model-statistics matching supports reconstruction but does not prove source CSV provenance.",
            "This profile describes the fitted random-split population, not all original CIC-IDS2017 rows.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create avoids overwriting a file that appears after the initial check.
    with output_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(profile, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    profile = generate_profile(args.data, args.model, args.output)
    print("Reference profile created:", args.output.resolve())
    print("Fit rows:", profile["split"]["fit_rows"])
    print("Features:", profile["split"]["feature_count"])
    print("Validation checks:", profile["reconstruction_validation"])


if __name__ == "__main__":
    main()
