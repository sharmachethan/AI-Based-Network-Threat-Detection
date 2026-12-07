"""Evaluate the comparison logic on disposable data, not CIC-IDS2017 metrics."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import compare_models
from src import audit_model_errors


def test_threshold_policy_respects_baseline_recall():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([.05, .20, .70, .60, .80, .90])
    threshold, policy, result = compare_models.choose_threshold(labels, scores, 1.0)
    assert threshold == pytest.approx(.60)
    assert result["false_positives"] == 1
    assert "recall >= baseline" in policy


def test_comparison_writes_disjoint_validation_and_test_results(tmp_path, monkeypatch):
    monkeypatch.setattr(compare_models, "ROOT", tmp_path)
    monkeypatch.setattr(compare_models, "CHUNK_SIZE", 25)
    (tmp_path / "data").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "reports").mkdir()
    rng = np.random.default_rng(42)
    features = ["duration", "bytes", "packets"]
    X = rng.normal(size=(180, 3))
    labels = (X[:, 0] + X[:, 1] > 0).astype(int)
    data = pd.DataFrame(X, columns=features)
    data["Target"] = labels
    data["Original_Label"] = np.where(labels == 1, "Attack", "BENIGN")
    data.to_csv(tmp_path / "data" / "binary_network_flows.csv", index=False)
    sample_idx = np.arange(0, 100)
    val_idx = np.arange(100, 140)
    test_idx = np.arange(140, 180)
    data.iloc[sample_idx].to_csv(tmp_path / "data" / "training_sample.csv", index=False)
    for name, indices in [("sample", sample_idx),
                          ("threshold_validation", val_idx), ("test", test_idx)]:
        np.save(tmp_path / "data" / f"{name}_indices.npy", indices)
    baseline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=300, class_weight="balanced")),
    ])
    baseline.fit(data.iloc[:80][features], labels[:80])
    joblib.dump({"model": baseline, "feature_columns": features},
                tmp_path / "models" / "logistic_regression_baseline.joblib")

    compare_models.main()
    result = json.loads((tmp_path / "reports" / "model_comparison.json").read_text())
    assert result["validation"]["logistic_regression"]["records"] == 40
    assert result["test"]["hist_gradient_boosting"]["records"] == 40
    assert result["test"]["logistic_regression"]["threshold"] == .60
    assert result["test"]["hist_gradient_boosting"]["false_positives"] >= 0
    assert (tmp_path / "models" / "hist_gradient_boosting.joblib").exists()
    monkeypatch.setattr(audit_model_errors, "ROOT", tmp_path)
    monkeypatch.setattr(audit_model_errors, "CHUNK_SIZE", 25)
    audit = audit_model_errors.audit()
    assert audit["test_records"] == 40
    assert audit["models"]["logistic_regression"]["families"]["Attack"]["records"] > 0
    assert (tmp_path / "reports" / "error_audit.json").exists()


def test_split_overlap_is_rejected_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(compare_models, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "models").mkdir()
    for name, index in [("sample", [0, 1]),
                        ("threshold_validation", [1, 2]), ("test", [3, 4])]:
        np.save(tmp_path / "data" / f"{name}_indices.npy", np.array(index))
    for name in ["binary_network_flows.csv", "training_sample.csv"]:
        (tmp_path / "data" / name).touch()
    (tmp_path / "models" / "logistic_regression_baseline.joblib").touch()
    with pytest.raises(ValueError, match="disjoint"):
        compare_models.main()
