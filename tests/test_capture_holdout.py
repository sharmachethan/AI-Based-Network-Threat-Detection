"""Small synthetic day partitions test exclusion of whole capture files."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src import evaluate_capture_holdout as holdout


@pytest.fixture
def capture_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(holdout, "ROOT", tmp_path)
    monkeypatch.setattr(holdout, "CHUNK_SIZE", 15)
    monkeypatch.setattr(holdout, "TRAIN_PER_FILE", 30)
    monkeypatch.setattr(holdout, "VALIDATION_PER_FILE", 30)
    folder = tmp_path / "MachineLearningCSV" / "MachineLearningCVE"
    folder.mkdir(parents=True)
    (tmp_path / "models").mkdir()
    (tmp_path / "reports").mkdir()
    joblib.dump({"feature_columns": ["duration", "packets"]},
                tmp_path / "models" / "logistic_regression_baseline.joblib")
    rng = np.random.default_rng(12)
    for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"):
        values = rng.normal(size=(60, 2))
        labels = np.where(values[:, 0] > 0, f"{day}-specific-attack", "BENIGN")
        if day == "Monday":
            labels[:] = "BENIGN"
        pd.DataFrame({" duration": values[:, 0], " packets": values[:, 1],
                      " Label": labels}).to_csv(folder / f"{day}-capture.csv", index=False)
    return tmp_path


def test_days_never_overlap_between_train_validation_and_test(capture_sources):
    result = holdout.main(["--test-day", "Friday", "--validation-day", "Wednesday"])
    assert result["test_day"] == "friday"
    assert result["validation_day"] == "wednesday"
    assert len(result["training_files"]) == 3
    assert all("Friday" not in name and "Wednesday" not in name
               for name in result["training_files"])
    assert list(result["test_files"]) == ["Friday-capture.csv"]
    assert result["test_rows"] == 60
    for name, record in result["test"].items():
        assert record["summary"]["records"] == 60
        assert not record["source_labels"]["Friday-specific-attack"]["appeared_in_training"]


def test_refuses_same_validation_and_test_day(capture_sources):
    with pytest.raises(SystemExit):
        holdout.main(["--test-day", "Friday", "--validation-day", "Friday"])


def test_threshold_adapts_to_tiny_validation_probabilities():
    y = np.array([0, 0, 1, 1, 1, 1, 1])
    scores = np.array([.00001, .00002, .00010, .00020, .00030, .00040, .00050])
    threshold, selected = holdout.choose_recall_threshold(y, scores, .80)
    assert threshold == pytest.approx(.00020)
    assert selected["attack_recall"] == pytest.approx(.80)
    assert selected["false_positives"] == 0


def test_alert_budget_handles_ties_and_reports_unmet_recall_floor():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([.8, .8, .1, .8, .7, .6])
    threshold, selected, feasible = holdout.choose_alert_budget_threshold(y, scores, 0)
    assert threshold > .8
    assert selected["false_positives"] == 0
    assert not feasible
    threshold, selected, feasible = holdout.choose_alert_budget_threshold(y, scores, 1000)
    assert threshold == pytest.approx(.1)
    assert selected["attack_recall"] == 1
    assert feasible


def test_scoring_preserves_probabilities_below_float32_range(tmp_path):
    source = tmp_path / "Friday-capture.csv"
    pd.DataFrame({"duration": [1e-60, 1e-40], "Label": ["BENIGN", "FridayAttack"]
                  }).to_csv(source, index=False)

    class TinyProbabilityModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            p = X["duration"].to_numpy(dtype=np.float64)
            return np.column_stack((1 - p, p))

    labels, scores, _, _, errors = holdout.score_files(
        [source], ["duration"], {"tiny": TinyProbabilityModel()},
        {"tiny": 1e-55})
    assert scores["tiny"].dtype == np.float64
    assert (scores["tiny"] >= 1e-55).tolist() == [False, True]
    assert errors["tiny"]["BENIGN"] == 0
    assert errors["tiny"]["FridayAttack"] == 0


def test_balanced_sampler_keeps_available_attacks(tmp_path):
    source = tmp_path / "Tuesday-capture.csv"
    pd.DataFrame({"duration": np.arange(100),
                  "Label": ["BENIGN"] * 90 + ["RareAttack"] * 10}).to_csv(
        source, index=False)
    frame, seen = holdout.sample_file_balanced(source, ["duration"], 20, 42)
    assert seen == 100
    assert len(frame) == 20
    assert (frame["Label"] == "RareAttack").sum() == 10


def test_balanced_report_has_separate_filename(capture_sources):
    report = holdout.main(["--test-day", "Friday", "--validation-day", "Wednesday",
                           "--balanced-train"])
    assert report["training_sampling"] == "per-source attack-enriched"
    assert (capture_sources / "reports" /
            "capture_holdout_friday_val_wednesday_balanced.json").exists()


def test_budget_report_is_separate_and_discloses_validation_feasibility(capture_sources):
    report = holdout.main(["--test-day", "Thursday", "--validation-day", "Wednesday",
                           "--balanced-train", "--max-fp-per-1000", "10"])
    assert (capture_sources / "reports" /
            "capture_holdout_thursday_val_wednesday_balanced_fp10.json").exists()
    assert report["max_validation_fp_per_1000_benign"] == 10
    for item in report["threshold_selection"].values():
        assert item["max_fp_per_1000_benign"] == 10
        assert isinstance(item["validation_recall_floor_80pct_met"], bool)
        benign = report["class_counts"]["validation"]["benign"]
        assert item["validation"]["false_positives"] <= int(benign * .01)
