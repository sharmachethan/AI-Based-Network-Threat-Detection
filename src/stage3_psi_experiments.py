"""Offline empirical evaluation for Threat Desk PSI. Run from repository root as a module."""

from __future__ import annotations
import argparse, json, time, hashlib, platform

try:
    import resource
except ImportError:  # Windows
    resource = None
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from src.build_reference_profile import reconstruct_training_rows
from src.psi_monitor import calculate_psi

DEFAULT_SPEC = Path("reports/psi_reference_training_v1.json")
DEFAULT_DATA = Path("data/training_sample.csv")
DEFAULT_MODEL = Path("models/logistic_regression_baseline.joblib")
DEFAULT_OUT = Path("reports/stage3_psi_v1")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def split_validation(x_val, y_val, seed):
    # Half calibration, half untouched final evaluation; stratify where possible.
    idx = np.arange(len(x_val))
    cal, final = train_test_split(idx, test_size=0.5, random_state=seed, stratify=y_val)
    return (
        x_val.iloc[cal].copy(),
        x_val.iloc[final].copy(),
        y_val.iloc[cal].copy(),
        y_val.iloc[final].copy(),
    )


def _get_features(report):
    return report.get("features", {})


def score_batch(reference, batch, spec):
    return calculate_psi(reference, batch, spec)


def score_values(report):
    out = []
    for name, r in _get_features(report).items():
        if r.get("status") == "scored":
            out.append((name, float(r["psi"]), "psi"))
        elif r.get("status") == "scored_novel_value_rate":
            out.append(
                (name, float(r.get("novel_value_rate", 0.0)), "novel_value_rate")
            )
    return out


def synthetic_batch(base, feature):
    """Only the selected feature needs to accept fractions and missing values."""
    b = base.copy(deep=True)
    b[feature] = pd.to_numeric(b[feature], errors="raise").astype("float64")
    return b


def extreme_batch(base, feature, ix, bound, magnitude, direction):
    if direction not in (-1, 1):
        raise ValueError("Expected -1 for underflow or +1 for overflow")
    bound = float(bound)
    value = bound + direction * max(abs(bound), 1.0) * (magnitude + 0.1)
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite synthetic extreme for {feature}")
    b = synthetic_batch(base, feature)
    b.loc[ix, feature] = value
    return b


def nested_zero_mass_batch(base, feature, magnitude, nested_order=None):
    """Zero a requested fraction of eligible finite nonzero rows.

    Pass the same precomputed permutation to all magnitudes to make selections
    nested: higher magnitudes contain every lower-magnitude selected row.
    Returns (modified_batch, metadata).
    """
    if not 0 <= magnitude <= 1:
        raise ValueError("magnitude must be between 0 and 1")
    b = synthetic_batch(base, feature)
    values = pd.to_numeric(b[feature], errors="coerce")
    eligible = b.index[(values.notna()) & np.isfinite(values) & (values != 0)].to_numpy()
    order = np.asarray(nested_order) if nested_order is not None else eligible.copy()
    if len(order) != len(eligible) or set(order.tolist()) != set(eligible.tolist()):
        raise ValueError("nested_order must be a permutation of eligible row indices")
    k = int(np.floor(len(eligible) * magnitude))
    selected = order[:k]
    original_zero = int((values == 0).sum())
    if k:
        b.loc[selected, feature] = 0.0
    after = pd.to_numeric(b[feature], errors="coerce")
    return b, {
        "eligible_nonzero_count": int(len(eligible)),
        "requested_modified_count": int(k),
        "actual_modified_count": int(k),
        "original_zero_count": original_zero,
        "modified_zero_count": int((after == 0).sum()),
        "original_zero_proportion": float((values == 0).mean()),
        "modified_zero_proportion": float((after == 0).mean()),
        "realized_shift_magnitude": float((after == 0).mean() - (values == 0).mean()),
    }


def _quality_snapshot(batch, feature, feature_spec, reference_series):
    raw = batch[feature]
    numeric = pd.to_numeric(raw, errors="coerce")
    arr = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
    finite = arr[np.isfinite(arr)]
    valid = finite
    result = {
        "rows": int(len(arr)), "missing_count": int(pd.isna(raw).sum()),
        "positive_infinity_count": int(np.isposinf(arr).sum()),
        "negative_infinity_count": int(np.isneginf(arr).sum()),
        "parse_failure_count": int((raw.notna() & numeric.isna()).sum()),
        "underflow_count": 0, "overflow_count": 0, "novel_value_count": 0,
        "novel_value_rate": 0.0,
    }
    if feature_spec.get("strategy") == "constant":
        result["novel_value_count"] = int(np.sum(valid != feature_spec["constant_value"]))
        result["novel_value_rate"] = result["novel_value_count"] / len(finite) if len(finite) else None
    elif feature_spec.get("strategy") in ("quantile", "zero_heavy"):
        result["underflow_count"] = int(np.sum(finite < feature_spec["minimum"]))
        result["overflow_count"] = int(np.sum(finite > feature_spec["maximum"]))
    return result


def run_experiments(
    spec_path=DEFAULT_SPEC,
    data_path=DEFAULT_DATA,
    model_path=DEFAULT_MODEL,
    out_dir=DEFAULT_OUT,
    seed=20261222,
    repetitions=30,
    batch_sizes=(100, 500, 1000, 5000, 10000),
    smoothings=(0.1, 0.5, 1.0),
    bins_note="fixed existing spec",
):
    started = time.perf_counter()
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory: {out_dir}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path, data_path, model_path = map(Path, (spec_path, data_path, model_path))
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    artifact = joblib.load(model_path)
    df = pd.read_csv(data_path, low_memory=True)
    x_fit, x_val = reconstruct_training_rows(df, list(artifact["feature_columns"]))
    # Preserve the original calibration and reserved population order.
    y = df["Target"].astype("int8")
    _, val_idx = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=42, stratify=y
    )
    x_val = df.iloc[val_idx][list(artifact["feature_columns"])].copy()
    y_val = y.iloc[val_idx]
    # Fixed seed split: 10k calibration, 10k final evaluation, stratified by target.
    cal, final, y_cal, y_final = split_validation(
        x_val.reset_index(drop=True), y_val.reset_index(drop=True), seed
    )
    features = list(spec["features"])
    if list(cal.columns) != features:
        raise ValueError(
            "Validation feature schema/order does not match frozen PSI specification."
        )
    if len(cal) < max(batch_sizes):
        raise ValueError("Calibration set is smaller than requested largest batch.")
    # Sampling-without-replacement within each replicate; replicates overlap. Paired indices
    # reused for each smoothing value.
    rng = np.random.default_rng(seed)
    sample_plan = {}
    for n in batch_sizes:
        sample_plan[n] = [
            rng.choice(len(cal), size=n, replace=False)
            for _ in range(1 if n == len(cal) else repetitions)
        ]
    rows = []
    # Use reference observations only as the fixed reference distribution; batches are held-out validation.
    # Recalculate PSI with each smoothing value by copying spec in memory, never editing frozen file.
    for smoothing in smoothings:
        local = json.loads(json.dumps(spec))
        local["smoothing"]["pseudocount_per_category"] = float(smoothing)
        local["smoothing"]["default"] = float(smoothing)
        for n, plans in sample_plan.items():
            for rep, ix in enumerate(plans):
                report = score_batch(x_fit, cal.iloc[ix], local)
                for feature, value, metric in score_values(report):
                    rows.append(
                        {
                            "experiment": "batch_smoothing_sensitivity",
                            "batch_size": n,
                            "repetition": rep,
                            "seed": seed,
                            "smoothing": smoothing,
                            "feature": feature,
                            "metric": metric,
                            "value": value,
                        }
                    )
    scores = pd.DataFrame(rows)
    scores.to_csv(out_dir / "per_repetition_scores.csv", index=False)
    agg = (
        scores.groupby(["batch_size", "smoothing", "feature", "metric"])["value"]
        .agg(
            mean="mean",
            median="median",
            std="std",
            p95=lambda s: s.quantile(0.95),
            maximum="max",
            count="count",
        )
        .reset_index()
    )
    agg.to_csv(out_dir / "per_feature_summary.csv", index=False)
    aggregate = (
        scores.groupby(["batch_size", "smoothing", "metric"])["value"]
        .agg(
            feature_observations="count",
            mean="mean",
            median="median",
            std="std",
            p95=lambda s: s.quantile(0.95),
            maximum="max",
        )
        .reset_index()
    )
    aggregate.to_csv(out_dir / "aggregate_summary.csv", index=False)
    # Feature multiplicity: empirical chance at least one feature exceeds a descriptive
    # quantile-based cutoff. This is diagnostic only, not an alert threshold.
    mult = []
    for (n, sm, rep, metric), g in scores.groupby(
        ["batch_size", "smoothing", "repetition", "metric"]
    ):
        mult.append(
            {
                "batch_size": int(n),
                "smoothing": float(sm),
                "repetition": int(rep),
                "metric": metric,
                "max_feature_value": float(g["value"].max()),
                "feature_count": int(g["feature"].nunique()),
            }
        )
    pd.DataFrame(mult).to_csv(out_dir / "per_repetition_max_feature.csv", index=False)
    # Controlled perturbations on a fixed validation batch. Quality metrics and PSI remain
    # separated; features chosen deterministically from reference strategies.
    shift_rows = []
    base_batch = cal.iloc[: min(5000, len(cal))].copy()
    rng_shift = np.random.default_rng(seed + 1)
    strategies = {n: f.get("strategy") for n, f in spec["features"].items()}
    zero_features = [
        n for n, s in strategies.items() if s == "zero_heavy" and n in base_batch
    ]
    quant_features = [
        n for n, s in strategies.items() if s == "quantile" and n in base_batch
    ]
    constant_features = [
        n for n, s in strategies.items() if s == "constant" and n in base_batch
    ]

    def record_shift(kind, feature, magnitude, batch):
        local = json.loads(json.dumps(spec))
        local["smoothing"]["pseudocount_per_category"] = 0.5
        local["smoothing"]["default"] = 0.5
        report = score_batch(x_fit, batch, local)
        r = report["features"][feature]
        before = _quality_snapshot(base_batch, feature, spec["features"][feature], x_fit[feature])
        after = _quality_snapshot(batch, feature, spec["features"][feature], x_fit[feature])
        shift_rows.append(
            {
                **{f"before_{key}": value for key, value in before.items()},
                **{f"after_{key}": value for key, value in after.items()},
                "shift_type": kind,
                "feature": feature,
                "magnitude": magnitude,
                "status": r.get("status"),
                "psi": r.get("psi"),
                "novel_value_rate": r.get("novel_value_rate"),
                "missing_count": r.get("quality", {}).get("missing_count"),
                "positive_infinity_count": r.get("quality", {}).get(
                    "positive_infinity_count"
                ),
                "negative_infinity_count": r.get("quality", {}).get(
                    "negative_infinity_count"
                ),
                "underflow_count": r.get("underflow_count"),
                "overflow_count": r.get("overflow_count"),
            }
        )

    for feature in zero_features[:3]:
        eligible_values = pd.to_numeric(base_batch[feature], errors="coerce")
        eligible = base_batch.index[eligible_values.notna() & np.isfinite(eligible_values) & (eligible_values != 0)].to_numpy()
        nested_order = rng_shift.permutation(eligible)
        for magnitude in (0.05, 0.15, 0.30):
            b, zero_meta = nested_zero_mass_batch(base_batch, feature, magnitude, nested_order)
            before = _quality_snapshot(base_batch, feature, spec["features"][feature], x_fit[feature])
            after = _quality_snapshot(b, feature, spec["features"][feature], x_fit[feature])
            local = json.loads(json.dumps(spec)); local["smoothing"]["pseudocount_per_category"] = 0.5; local["smoothing"]["default"] = 0.5
            result = score_batch(x_fit, b, local)["features"][feature]
            shift_rows.append({
                **zero_meta,
                **{f"before_{key}": value for key, value in before.items()},
                **{f"after_{key}": value for key, value in after.items()},
                "shift_type": "increase_zero_mass", "feature": feature, "magnitude": magnitude,
                "status": result.get("status"), "psi": result.get("psi"),
                "novel_value_rate": result.get("novel_value_rate"),
            })
    for feature in quant_features[:3]:
        finite = x_fit[feature].replace([np.inf, -np.inf], np.nan).dropna()
        iqr = float(finite.quantile(0.75) - finite.quantile(0.25))
        if not np.isfinite(iqr) or iqr <= 0:
            continue
        for magnitude in (0.25, 0.5, 1.0):
            b = synthetic_batch(base_batch, feature)
            valid = (
                pd.to_numeric(b[feature], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
                .index
            )
            if len(valid):
                count = max(1, int(len(b) * 0.2))
                chosen = rng_shift.choice(
                    valid.to_numpy(), min(count, len(valid)), replace=False
                )
                # Shift selected values by magnitude * reference IQR, always positive direction.
                b.loc[chosen, feature] = (
                    pd.to_numeric(b.loc[chosen, feature], errors="coerce")
                    + magnitude * iqr
                )
            record_shift("numeric_shift_iqr", feature, magnitude, b)
    for feature in constant_features[:3]:
        for magnitude in (0.01, 0.05, 0.20):
            b = synthetic_batch(base_batch, feature)
            k = max(1, int(len(b) * magnitude))
            ix = rng_shift.choice(b.index.to_numpy(), min(k, len(b)), replace=False)
            b.loc[ix, feature] = (
                float(spec["features"][feature]["constant_value"]) + 1.0
            )
            record_shift("constant_novel_values", feature, magnitude, b)
    # Missingness and extremes: keep these as separate quality/under-overflow diagnostics.
    for feature in quant_features[:3]:
        for magnitude in (0.05, 0.15, 0.30):
            b = synthetic_batch(base_batch, feature)
            k = max(1, int(len(b) * magnitude))
            ix = rng_shift.choice(b.index.to_numpy(), min(k, len(b)), replace=False)
            b.loc[ix, feature] = np.nan
            record_shift("increased_missingness", feature, magnitude, b)
        finite = x_fit[feature].replace([np.inf, -np.inf], np.nan).dropna()
        lo = float(finite.min())
        hi = float(finite.max())
        for magnitude in (0.05, 0.15, 0.30):
            k = max(1, int(len(base_batch) * magnitude))
            ix = rng_shift.choice(base_batch.index.to_numpy(), k, replace=False)
            for direction, bound, kind in [
                (-1, lo, "underflow_extremes"),
                (1, hi, "overflow_extremes"),
            ]:
                b = extreme_batch(base_batch, feature, ix, bound, magnitude, direction)
                record_shift(kind, feature, magnitude, b)
    pd.DataFrame(shift_rows).to_csv(
        out_dir / "controlled_shift_results.csv", index=False
    )
    # Plot distributions for per-feature values across repetitions.
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for metric in scores["metric"].unique():
            sub = scores[scores.metric == metric]
            fig, ax = plt.subplots(figsize=(10, 6))
            groups = []
            labels = []
            for (n, sm), g in sub.groupby(["batch_size", "smoothing"]):
                groups.append(g["value"].to_numpy())
                labels.append(f"n={n}\na={sm}")
            if groups:
                ax.boxplot(groups, showfliers=False)
                ax.set_xticks(range(1, len(labels) + 1), labels)
                ax.set_title(f"Stage 3 {metric}: feature-by-repetition values")
                ax.set_ylabel(metric)
                ax.tick_params(axis="x", labelrotation=0)
                fig.tight_layout()
                fig.savefig(out_dir / f"{metric}_boxplot.png", dpi=140)
                plt.close(fig)
    except ImportError as exc:
        print(f"WARNING: matplotlib is unavailable; experiment completed without plots. Install with: python -m pip install matplotlib. Details: {exc}")
    # Final evaluation partition is intentionally held untouched for subsequent calibration/evaluation.
    elapsed = time.perf_counter() - started
    try:
        if resource is None or platform.system() == "Windows":
            peak_rss_bytes = None
        else:
            peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_rss_bytes = int(peak_rss * 1024)
    except Exception:
        peak_rss_bytes = None
    config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "repetitions": repetitions,
        "actual_repetitions": {str(n): len(plan) for n, plan in sample_plan.items()},
        "batch_sizes": list(batch_sizes),
        "smoothing_values": list(smoothings),
        "calibration_rows": len(cal),
        "final_evaluation_rows_reserved": len(final),
        "calibration_class_counts": {
            str(k): int(v) for k, v in y_cal.value_counts().items()
        },
        "final_class_counts": {
            str(k): int(v) for k, v in y_final.value_counts().items()
        },
        "reference_spec_path": str(spec_path),
        "reference_spec_sha256": sha256(spec_path),
        "training_sample_sha256": sha256(data_path),
        "model_sha256": sha256(model_path),
        "reference_rows_used_for_independent_evaluation": 0,
        "sampling": "without replacement within each replicate; replicates overlap; same sampled indices paired across smoothing values",
        "historical_capture_day_evaluation": "not included; separate experiment required",
        "elapsed_seconds": elapsed,
        "peak_rss_bytes": peak_rss_bytes,
        "limitations": [
            "validation set is held out from model fitting but is from the same original sampled dataset",
            "overlapping replicates are not independent; summary percentiles describe empirical sampling variability, not independent trial confidence intervals",
            "synthetic shifts are controlled diagnostics, not realistic attack simulations",
            "no alert thresholds are applied",
        ],
    }
    (out_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    return config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", default=str(DEFAULT_SPEC))
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--output-dir", default=str(DEFAULT_OUT))
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--repetitions", type=int, default=30)
    p.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[100, 500, 1000, 5000, 10000]
    )
    p.add_argument("--smoothing", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    a = p.parse_args()
    result = run_experiments(
        a.spec,
        a.data,
        a.model,
        a.output_dir,
        a.seed,
        a.repetitions,
        tuple(a.batch_sizes),
        tuple(a.smoothing),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
