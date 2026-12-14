"""Summarize existing evaluation reports without running or retuning a model.

This is a derived exhibit. Tuesday, Thursday and Friday were separately held
out by capture day. Fitted models and threshold policies differ across runs.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SOURCES = (
    "model_comparison.json",
    "error_audit.json",
    "capture_holdout_friday_val_wednesday.json",
    "capture_holdout_friday_val_wednesday_balanced.json",
    "capture_holdout_tuesday_val_wednesday.json",
    "capture_holdout_tuesday_val_wednesday_balanced.json",
    "capture_holdout_thursday_val_wednesday_balanced_fp10.json",
)


def _load(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _holdout(day, uniform, enriched):
    """Validate two sampling variants against the same untouched test capture."""
    _check(uniform["test_day"] == enriched["test_day"] == day and
           uniform["validation_day"] == enriched["validation_day"] == "wednesday",
           f"Expected {day.title()} test and Wednesday validation protocols")
    _check(uniform["test_files"] == enriched["test_files"] and
           uniform["validation_files"] == enriched["validation_files"] and
           uniform["class_counts"]["test"] == enriched["class_counts"]["test"],
           f"The {day.title()} test or validation sets differ")
    _check(uniform["training_rows"] == enriched["training_rows"] and
           uniform["training_rows"] > 0,
           f"Unexpected {day.title()} training sample sizes")
    test_counts = uniform["class_counts"]["test"]
    _check(sum(test_counts.values()) == uniform["test_rows"],
           f"{day.title()} class counts do not total the test size")
    experiments = []
    for label, report in (("uniform", uniform), ("attack_enriched", enriched)):
        train = report["class_counts"]["train"]
        _check(sum(train.values()) == report["training_rows"],
               "Training class counts do not total the sampled rows")
        models = {}
        for model_name in ("logistic_regression", "hist_gradient_boosting"):
            entry = report["test"][model_name]
            summary = entry["summary"]
            _check(summary["records"] == report["test_rows"] and
                   sum(summary[k] for k in ("true_negatives", "false_positives",
                                             "false_negatives", "true_positives")) == report["test_rows"],
                   f"Invalid {day.title()} confusion matrix for {model_name}")
            _check(summary["false_positives"] + summary["true_negatives"] == test_counts["benign"] and
                   summary["false_negatives"] + summary["true_positives"] == test_counts["attack"],
                   f"Invalid {day.title()} class totals for {model_name}")
            families = {}
            for family, counts in sorted(entry["source_labels"].items()):
                n, errors = counts["records"], counts["errors"]
                _check(0 <= errors <= n and n > 0, f"Invalid {family} counts")
                families[family] = {
                    "records": n, "errors": errors,
                    "recall": None if family.upper() == "BENIGN" else (n - errors) / n,
                    "appeared_in_training": counts["appeared_in_training"],
                }
            _check(sum(v["records"] for v in families.values()) == report["test_rows"],
                   f"Source-label totals do not cover {day.title()}")
            _check(families["BENIGN"]["errors"] == summary["false_positives"] and
                   sum(v["errors"] for name, v in families.items() if name != "BENIGN") == summary["false_negatives"],
                   "Source-label errors disagree with confusion matrix")
            models[model_name] = {
                "threshold": summary["threshold"],
                "attack_recall": summary["attack_recall"],
                "attack_precision": summary["attack_precision"],
                "false_positives": summary["false_positives"],
                "false_negatives": summary["false_negatives"],
                "false_positives_per_1000_benign": 1000 * summary["false_positives"] / test_counts["benign"],
                "source_labels": families,
            }
        experiments.append({"training_sampling": label, "training_class_counts": train,
                            "models": models})
    first = experiments[0]["models"]["logistic_regression"]["source_labels"]
    unseen = [label for label, counts in first.items()
              if label.upper() != "BENIGN" and not counts["appeared_in_training"]]
    _check(len(unseen) == len(first) - 1,
           f"Some {day.title()} attack labels occurred in training; update interpretation")
    for experiment in experiments:
        for model in experiment["models"].values():
            _check(all(not model["source_labels"][label]["appeared_in_training"] for label in unseen),
                   "Training label coverage differs across models or sampling variants")
    return {"test_rows": uniform["test_rows"], "test_class_counts": test_counts,
            "attack_source_labels_absent_from_training": unseen,
            "experiments": experiments}


def _budget_holdout(report):
    """Verify the prospective Thursday budget protocol and its two outcomes."""
    _check(report["test_day"] == "thursday" and report["validation_day"] == "wednesday" and
           report["training_sampling"] == "per-source attack-enriched" and
           report["max_validation_fp_per_1000_benign"] == 10,
           "Unexpected Thursday validation-budget protocol")
    test_counts = report["class_counts"]["test"]
    validation_counts = report["class_counts"]["validation"]
    _check(sum(test_counts.values()) == report["test_rows"] and
           sum(validation_counts.values()) == report["validation_rows"] and
           sum(report["class_counts"]["train"].values()) == report["training_rows"],
           "Thursday class counts do not match report rows")
    models = {}
    for name in ("logistic_regression", "hist_gradient_boosting"):
        selection = report["threshold_selection"][name]
        validation = selection["validation"]
        summary = report["test"][name]["summary"]
        _check(selection["max_fp_per_1000_benign"] == 10 and
               selection["validation_recall_floor_80pct_met"] ==
               (validation["attack_recall"] >= .80),
               f"Invalid Thursday validation feasibility for {name}")
        for counts, metrics, label in ((validation_counts, validation, "validation"),
                                       (test_counts, summary, "test")):
            _check(metrics["records"] == sum(counts.values()) and
                   metrics["true_negatives"] + metrics["false_positives"] == counts["benign"] and
                   metrics["false_negatives"] + metrics["true_positives"] == counts["attack"],
                   f"Invalid Thursday {label} confusion matrix for {name}")
        _check(validation["false_positives"] / validation_counts["benign"] * 1000 <= 10,
               f"Thursday {name} exceeded the validation budget")
        families = {}
        for label, count in sorted(report["test"][name]["source_labels"].items()):
            n, errors = count["records"], count["errors"]
            _check(0 <= errors <= n and n > 0, f"Invalid {label} counts")
            families[label] = {"records": n, "errors": errors,
                               "recall": None if label.upper() == "BENIGN" else (n-errors)/n,
                               "appeared_in_training": count["appeared_in_training"]}
        _check(sum(v["records"] for v in families.values()) == report["test_rows"] and
               families["BENIGN"]["errors"] == summary["false_positives"] and
               sum(v["errors"] for k, v in families.items() if k != "BENIGN") ==
               summary["false_negatives"], "Thursday per-label errors disagree with test matrix")
        _check(all(not v["appeared_in_training"] for k, v in families.items() if k != "BENIGN"),
               "A Thursday attack source label appeared in training")
        models[name] = {
            "validation": {"attack_recall": validation["attack_recall"],
                           "false_positives": validation["false_positives"],
                           "false_positives_per_1000_benign":
                               1000 * validation["false_positives"] / validation_counts["benign"],
                           "recall_floor_80pct_met": selection["validation_recall_floor_80pct_met"]},
            "test": {"attack_recall": summary["attack_recall"],
                     "attack_precision": summary["attack_precision"],
                     "false_positives": summary["false_positives"],
                     "false_negatives": summary["false_negatives"],
                     "false_positives_per_1000_benign":
                         1000 * summary["false_positives"] / test_counts["benign"]},
            "source_labels": families,
        }
    labels = [key for key in models["logistic_regression"]["source_labels"] if key != "BENIGN"]
    return {"test_rows": report["test_rows"], "training_class_counts": report["class_counts"]["train"],
            "validation_class_counts": validation_counts, "test_class_counts": test_counts,
            "validation_budget_fp_per_1000_benign": 10,
            "attack_source_labels_absent_from_training": labels, "models": models}


def build_dossier(directory=REPORTS):
    """Verify provenance and arithmetic before deriving a presentation summary."""
    random, audit, friday_uniform, friday_enriched, tuesday_uniform, tuesday_enriched, thursday = (
        _load(directory, name) for name in SOURCES)
    _check(random["test"]["logistic_regression"]["records"] == audit["test_records"],
           "Random-split and audit record counts differ")
    _check(audit["exact_feature_overlap_rows"] <= audit["test_records"],
           "Invalid feature-overlap count")
    return {
        "schema_version": 3,
        "provenance": list(SOURCES),
        "protocol": "Tuesday and Friday capture-day tests; Wednesday threshold validation; models retrained per training sample and test day",
        "random_split": {
            "test_rows": audit["test_records"],
            "exact_feature_overlap_rows": audit["exact_feature_overlap_rows"],
            "models": {name: {key: random["test"][name][key] for key in
                              ("attack_recall", "attack_precision", "attack_f1", "false_positives")}
                       for name in ("logistic_regression", "hist_gradient_boosting")},
        },
        "friday": _holdout("friday", friday_uniform, friday_enriched),
        "tuesday": _holdout("tuesday", tuesday_uniform, tuesday_enriched),
        "thursday": _budget_holdout(thursday),
        "limitations": [
            "Derived from saved reports; no new fit, score, threshold selection or independent test.",
            "Random-split and capture-day models have different training conditions and must not be ranked as paired trials.",
            "Tuesday and Friday training sets differ (90,000 versus 60,000 rows); cross-day values are stress tests, not a paired model comparison.",
            "Tuesday and Friday thresholds were chosen on Wednesday for at least 80% attack recall, not for a false-alarm budget.",
            "Thursday instead uses a 10-per-1,000 validation false-alert budget; neither model reached 80% validation recall.",
            "The Thursday false-alert budget did not transfer to the held-out capture.",
            "Absent source labels are dataset labels, not evidence of real-world zero-day detection.",
            "All three test days belong to the same CIC-IDS2017 collection, not a new organization or live network.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--output", type=Path, default=REPORTS / "generalization_dossier.json")
    args = parser.parse_args(argv)
    dossier = build_dossier(args.reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dossier, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved derived generalization dossier to {args.output}")


if __name__ == "__main__":
    main()
