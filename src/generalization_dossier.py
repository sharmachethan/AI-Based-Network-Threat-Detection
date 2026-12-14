"""Summarize existing evaluation reports without running or retuning a model.

This is a derived exhibit. Friday was held out by capture day; the random
split and Friday experiments fitted different models and are not paired trials.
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
)


def _load(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def build_dossier(directory=REPORTS):
    """Verify provenance and arithmetic before deriving a presentation summary."""
    random, audit, uniform, enriched = (_load(directory, name) for name in SOURCES)
    _check(random["test"]["logistic_regression"]["records"] == audit["test_records"],
           "Random-split and audit record counts differ")
    _check(audit["exact_feature_overlap_rows"] <= audit["test_records"],
           "Invalid feature-overlap count")
    _check(uniform["test_day"] == enriched["test_day"] == "friday" and
           uniform["validation_day"] == enriched["validation_day"] == "wednesday",
           "Expected Friday test and Wednesday validation protocols")
    _check(uniform["test_files"] == enriched["test_files"] and
           uniform["class_counts"]["test"] == enriched["class_counts"]["test"],
           "The Friday test sets differ")
    _check(uniform["training_rows"] == enriched["training_rows"] == 60000,
           "Unexpected training sample sizes")

    test_counts = uniform["class_counts"]["test"]
    _check(sum(test_counts.values()) == uniform["test_rows"],
           "Friday class counts do not total the test size")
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
                   f"Invalid Friday confusion matrix for {model_name}")
            _check(summary["false_positives"] + summary["true_negatives"] == test_counts["benign"] and
                   summary["false_negatives"] + summary["true_positives"] == test_counts["attack"],
                   f"Invalid Friday class totals for {model_name}")
            families = {}
            for family, counts in sorted(entry["source_labels"].items()):
                n, errors = counts["records"], counts["errors"]
                _check(0 <= errors <= n and n > 0, f"Invalid {family} counts")
                families[family] = {
                    "records": n,
                    "errors": errors,
                    "recall": None if family.upper() == "BENIGN" else (n - errors) / n,
                    "appeared_in_training": counts["appeared_in_training"],
                }
            _check(sum(v["records"] for v in families.values()) == report["test_rows"],
                   "Source-label totals do not cover Friday")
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

    unseen = [label for label, counts in experiments[0]["models"]["logistic_regression"]["source_labels"].items()
              if label.upper() != "BENIGN" and not counts["appeared_in_training"]]
    _check(len(unseen) == len(experiments[0]["models"]["logistic_regression"]["source_labels"]) - 1,
           "Some Friday attack source labels occurred in training; update the interpretation")
    return {
        "schema_version": 1,
        "provenance": list(SOURCES),
        "protocol": "Friday capture-day test; Wednesday threshold validation; models retrained per training sample",
        "random_split": {
            "test_rows": audit["test_records"],
            "exact_feature_overlap_rows": audit["exact_feature_overlap_rows"],
            "models": {name: {key: random["test"][name][key] for key in
                              ("attack_recall", "attack_precision", "attack_f1", "false_positives")}
                       for name in ("logistic_regression", "hist_gradient_boosting")},
        },
        "friday": {"test_rows": uniform["test_rows"], "test_class_counts": test_counts,
                   "attack_source_labels_absent_from_training": unseen,
                   "experiments": experiments},
        "limitations": [
            "Derived from saved reports; no new fit, score, threshold selection or independent test.",
            "Random-split and Friday models have different training conditions and must not be ranked as paired trials.",
            "Absent source labels are dataset labels, not evidence of real-world zero-day detection.",
            "The Friday capture is from the same overall dataset, not a new organization or live network.",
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
