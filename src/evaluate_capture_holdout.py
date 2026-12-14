"""Retrain and test on distinct CIC-IDS2017 capture days.

Example: python -m src.evaluate_capture_holdout --test-day Friday --validation-day Wednesday
The saved API model is never modified. Raw source CSVs are required.
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.compare_models import metrics

ROOT = Path(__file__).resolve().parent.parent
CHUNK_SIZE = 20_000
TRAIN_PER_FILE = 15_000
VALIDATION_PER_FILE = 12_000
RANDOM_STATE = 2026


def capture_day(path):
    return path.name.split("-", 1)[0].casefold()


def raw_chunks(path, features):
    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE,
                             encoding_errors="replace", low_memory=False):
        chunk.columns = chunk.columns.astype(str).str.strip()
        if chunk.columns.duplicated().any() or "Label" not in chunk.columns:
            raise ValueError(f"Invalid raw CSV schema: {path.name}")
        missing = set(features) - set(chunk.columns)
        if missing:
            raise ValueError(f"{path.name} missing trained model features: {sorted(missing)}")
        chunk = chunk[[*features, "Label"]]
        labels = chunk["Label"].astype("string").str.strip()
        valid = labels.notna() & labels.ne("")
        if valid.any():
            chunk = chunk.loc[valid].copy()
            chunk["Label"] = labels.loc[valid].astype(str)
            yield chunk


def sample_file(path, features, size, seed):
    """Uniform row sampling via bounded random-key reservoir per source file."""
    rng = np.random.default_rng(seed)
    kept = None
    seen = 0
    for chunk in raw_chunks(path, features):
        seen += len(chunk)
        keys = rng.random(len(chunk))
        n = min(size, len(chunk))
        subset = chunk.iloc[np.argpartition(keys, n - 1)[:n]].copy()
        subset["_sample_key"] = keys[np.argpartition(keys, n - 1)[:n]]
        kept = subset if kept is None else pd.concat([kept, subset], ignore_index=True)
        if len(kept) > size:
            kept = kept.nsmallest(size, "_sample_key").copy()
    if kept is None:
        raise ValueError(f"No labelled rows in {path.name}")
    return kept.drop(columns="_sample_key"), seen


def sample_file_balanced(path, features, size, seed):
    """Sample benign and attack rows separately, retaining rare attacks.

    Up to half the quota goes to attacks when available; unused quota is
    filled from benign rows (or vice versa). Validation and test stay in
    their original capture distributions.
    """
    rng = np.random.default_rng(seed)
    kept = {0: None, 1: None}
    seen = 0
    for chunk in raw_chunks(path, features):
        seen += len(chunk)
        classes = (chunk["Label"].str.upper() != "BENIGN").to_numpy(dtype=np.int8)
        keys = rng.random(len(chunk))
        for cls in (0, 1):
            rows = np.flatnonzero(classes == cls)
            if not len(rows):
                continue
            group_keys = keys[rows]
            n = min(size, len(rows))
            selected = np.argpartition(group_keys, n - 1)[:n]
            part = chunk.iloc[rows[selected]].copy()
            part["_sample_key"] = group_keys[selected]
            kept[cls] = part if kept[cls] is None else pd.concat(
                [kept[cls], part], ignore_index=True)
            if len(kept[cls]) > size:
                kept[cls] = kept[cls].nsmallest(size, "_sample_key").copy()
    if kept[0] is None and kept[1] is None:
        raise ValueError(f"No labelled rows in {path.name}")
    benign = kept[0] if kept[0] is not None else pd.DataFrame()
    attack = kept[1] if kept[1] is not None else pd.DataFrame()
    n_attack = min(len(attack), size // 2)
    n_benign = min(len(benign), size - n_attack)
    n_attack += min(len(attack) - n_attack, size - n_attack - n_benign)
    n_benign += min(len(benign) - n_benign, size - n_attack - n_benign)
    frame = pd.concat([benign.nsmallest(n_benign, "_sample_key") if n_benign else benign,
                       attack.nsmallest(n_attack, "_sample_key") if n_attack else attack],
                      ignore_index=True)
    return frame.drop(columns="_sample_key"), seen


def inputs(frame, features):
    X = frame[features].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    labels = frame["Label"].astype(str).str.strip()
    y = (labels.str.upper() != "BENIGN").to_numpy(dtype=np.int8)
    return X, y, labels.to_numpy()


def choose_recall_threshold(y, scores, minimum_recall=.80):
    """Highest observed positive score cutoff meeting the recall floor.

    A fixed 0.01..0.99 grid can miss an entire shifted probability range on a
    new capture day. The positive-score order statistic is data adaptive and
    uses validation labels only; the test capture is never used for tuning.
    """
    positive = np.asarray(scores)[np.asarray(y) == 1]
    if not len(positive) or not np.isfinite(scores).all():
        raise ValueError("Validation requires positive labels and finite model scores")
    required = int(np.ceil(minimum_recall * len(positive)))
    threshold = float(np.partition(positive, len(positive) - required)[len(positive) - required])
    selected = metrics(y, scores, threshold)
    return threshold, selected


def choose_alert_budget_threshold(y, scores, max_fp_per_1000=10, minimum_recall=.80):
    """Maximize validation recall subject to a benign false-alert budget.

    Scores tied at the boundary are handled as one group. This experimental
    policy uses only the validation capture; it cannot guarantee the budget on
    a different capture. Report recall-floor feasibility instead of hiding it.
    """
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all() or set(y) != {0, 1}:
        raise ValueError("Validation requires two classes and finite scores")
    if not 0 <= max_fp_per_1000 <= 1000:
        raise ValueError("False-positive budget must be between 0 and 1000")
    benign = np.sort(scores[y == 0])
    allowed = int(np.floor(len(benign) * max_fp_per_1000 / 1000))
    candidates = np.unique(scores)
    false_positives = len(benign) - np.searchsorted(benign, candidates, side="left")
    eligible = np.flatnonzero(false_positives <= allowed)
    threshold = (float(candidates[eligible[0]]) if len(eligible)
                 else float(np.nextafter(candidates[-1], np.inf)))
    selected = metrics(y, scores, threshold)
    return threshold, selected, selected["attack_recall"] >= minimum_recall


def score_files(paths, features, models, thresholds):
    labels = []
    scores = {name: [] for name in models}
    family_counts = Counter()
    family_errors = {name: Counter() for name in models}
    total_by_file = {}
    for path in paths:
        total = 0
        for chunk in raw_chunks(path, features):
            X, y, families = inputs(chunk, features)
            total += len(y)
            labels.append(y)
            family_counts.update(families)
            for name, model in models.items():
                probability = model.predict_proba(X)[:, list(model.classes_).index(1)]
                # Keep float64: a threshold selected on another capture can be
                # far below float32's representable range. Downcasting here
                # changes classifications (e.g. 1e-55 becomes 0 in float32).
                scores[name].append(np.asarray(probability, dtype=np.float64))
                incorrect = (probability >= thresholds[name]) != y
                family_errors[name].update(families[incorrect])
        total_by_file[path.name] = total
    if not labels:
        raise ValueError("No labelled rows in selected evaluation files")
    return (np.concatenate(labels), {name: np.concatenate(parts) for name, parts in scores.items()},
            total_by_file, family_counts, family_errors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-day", required=True,
                        help="A weekday prefix of the original source CSV filenames")
    parser.add_argument("--validation-day", required=True)
    parser.add_argument("--balanced-train", action="store_true",
                        help="Enrich rare attacks in training samples only")
    parser.add_argument("--max-fp-per-1000", type=float,
                        help="Exploratory validation threshold policy: cap false alerts per 1,000 benign flows")
    args = parser.parse_args(argv)
    test_day = args.test_day.casefold()
    validation_day = args.validation_day.casefold()
    if test_day == validation_day or not test_day.isalpha() or not validation_day.isalpha():
        parser.error("Select two distinct weekday names")
    if args.max_fp_per_1000 is not None and not 0 <= args.max_fp_per_1000 <= 1000:
        parser.error("--max-fp-per-1000 must be between 0 and 1000")
    source = ROOT / "MachineLearningCSV" / "MachineLearningCVE"
    csv_files = sorted(source.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No source CSV files in {source}")
    available = {capture_day(path) for path in csv_files}
    if test_day not in available or validation_day not in available:
        parser.error(f"Available capture days: {', '.join(sorted(available))}")
    train_files = [p for p in csv_files if capture_day(p) not in {test_day, validation_day}]
    val_files = [p for p in csv_files if capture_day(p) == validation_day]
    test_files = [p for p in csv_files if capture_day(p) == test_day]
    if not train_files:
        raise ValueError("No remaining capture files for training")
    suffix = "_balanced" if args.balanced_train else ""
    if args.max_fp_per_1000 is not None:
        suffix += "_fp" + f"{args.max_fp_per_1000:g}".replace(".", "p")
    report_path = ROOT / "reports" / f"capture_holdout_{test_day}_val_{validation_day}{suffix}.json"
    if report_path.exists():
        raise FileExistsError(f"Report exists; rename it before rerunning: {report_path}")
    saved = joblib.load(ROOT / "models" / "logistic_regression_baseline.joblib")
    features = saved["feature_columns"]  # schema only: the saved fitted model is not used
    training_parts = []
    training_file_counts = {}
    for file_no, path in enumerate(train_files):
        sampling = sample_file_balanced if args.balanced_train else sample_file
        frame, seen = sampling(path, features, TRAIN_PER_FILE, RANDOM_STATE + file_no)
        training_parts.append(frame)
        sample_attack = int((frame["Label"].str.upper() != "BENIGN").sum())
        training_file_counts[path.name] = {"source_rows": seen, "sampled_rows": len(frame),
                                            "sampled_attack_rows": sample_attack}
        print(f"Training sample: {path.name}: {len(frame):,} / {seen:,}", flush=True)
    train_frame = pd.concat(training_parts, ignore_index=True)
    X_train, y_train, train_families = inputs(train_frame, features)
    if set(y_train) != {0, 1}:
        raise ValueError("Training captures must contain benign and attack records")
    models = {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=300, class_weight="balanced",
                                               random_state=42)),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", HistGradientBoostingClassifier(
                max_iter=80, max_leaf_nodes=15, early_stopping=False, random_state=42)),
        ]),
    }
    for name, model in models.items():
        print(f"Fitting {name} on {len(y_train):,} rows...", flush=True)
        model.fit(X_train, y_train)

    validation_parts = []
    validation_file_counts = {}
    for file_no, path in enumerate(val_files):
        frame, seen = sample_file(path, features, VALIDATION_PER_FILE,
                                  RANDOM_STATE + 100 + file_no)
        validation_parts.append(frame)
        validation_file_counts[path.name] = {"source_rows": seen, "sampled_rows": len(frame)}
    val_frame = pd.concat(validation_parts, ignore_index=True)
    X_val, y_val, _ = inputs(val_frame, features)
    if set(y_val) != {0, 1}:
        raise ValueError("Validation captures must include both classes")
    thresholds = {}
    selection = {}
    for name, model in models.items():
        scores = model.predict_proba(X_val)[:, list(model.classes_).index(1)]
        if args.max_fp_per_1000 is None:
            threshold, chosen = choose_recall_threshold(y_val, scores, minimum_recall=.80)
            policy = "Highest observed validation threshold retaining >=80% attack recall"
            recall_floor_met = True
        else:
            threshold, chosen, recall_floor_met = choose_alert_budget_threshold(
                y_val, scores, max_fp_per_1000=args.max_fp_per_1000)
            policy = "Maximum validation attack recall under a specified benign false-alert budget"
        thresholds[name] = threshold
        selection[name] = {"policy": policy, "validation": chosen,
                           "max_fp_per_1000_benign": args.max_fp_per_1000,
                           "validation_recall_floor_80pct_met": recall_floor_met,
                           "score_quantiles": {
                               label: [float(v) for v in np.quantile(scores[y_val == cls],
                                                                   [.01, .5, .99])]
                               for label, cls in (("benign", 0), ("attack", 1))}}
        print(f"{name}: validation threshold={threshold:.8g}, "
              f"recall={chosen['attack_recall']:.3f}, "
              f"FP={chosen['false_positives']:,}", flush=True)

    print(f"Scoring entirely held-out {test_day} capture files...", flush=True)
    test_y, test_scores, test_counts, family_counts, family_errors = score_files(
        test_files, features, models, thresholds
    )
    test_results = {}
    training_family_set = set(train_families)
    for name, scores in test_scores.items():
        summary = metrics(test_y, scores, thresholds[name])
        benign_errors = sum(count for family, count in family_errors[name].items()
                            if str(family).upper() == "BENIGN")
        attack_errors = sum(count for family, count in family_errors[name].items()
                            if str(family).upper() != "BENIGN")
        if (summary["false_positives"] != benign_errors or
                summary["false_negatives"] != attack_errors):
            raise RuntimeError("Per-family errors disagree with confusion matrix")
        if len(set(test_y)) == 1:
            summary["attack_recall"] = None if 1 not in test_y else summary["attack_recall"]
            summary["attack_precision"] = None if 0 not in test_y else summary["attack_precision"]
        test_results[name] = {
            "summary": summary,
            "source_labels": {str(family): {"records": count,
                "errors": family_errors[name][family],
                "appeared_in_training": family in training_family_set}
                for family, count in sorted(family_counts.items())},
        }
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation": "capture-DAY holdout; models retrained from other source CSV files",
        "test_day": test_day, "validation_day": validation_day,
        "max_validation_fp_per_1000_benign": args.max_fp_per_1000,
        "training_sampling": "per-source attack-enriched" if args.balanced_train
                             else "per-source uniform",
        "training_files": training_file_counts,
        "validation_files": validation_file_counts,
        "test_files": test_counts,
        "training_rows": len(y_train), "validation_rows": len(y_val),
        "test_rows": len(test_y), "feature_count": len(features),
        "class_counts": {
            "train": {"benign": int((y_train == 0).sum()),
                      "attack": int((y_train == 1).sum())},
            "validation": {"benign": int((y_val == 0).sum()),
                           "attack": int((y_val == 1).sum())},
            "test": {"benign": int((test_y == 0).sum()),
                     "attack": int((test_y == 1).sum())},
        },
        "threshold_selection": selection, "test": test_results,
        "limitations": [
            "Only a sampled subset of training and validation captures is used; held-out test captures are scored in full.",
            "Within-dataset day holdout does not establish performance on other organizations or live traffic.",
            "This evaluates newly fitted models, not the model currently served by the API.",
        ],
    }
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {report_path}")
    for name, item in test_results.items():
        m = item["summary"]
        print(f"{name}: threshold={m['threshold']:.8g}, "
              f"recall={m['attack_recall']}, precision={m['attack_precision']}, "
              f"FP={m['false_positives']:,}, FN={m['false_negatives']:,}")
    return result


if __name__ == "__main__":
    main()
