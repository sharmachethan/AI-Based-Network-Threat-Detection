import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.build_reference_profile import (
    build_feature_summary, generate_profile, validate_reconstruction
)


def test_summary_tracks_zero_missing_infinity_and_quantiles():
    frame = pd.DataFrame({
        "zero_heavy": [0.0, 0.0, 0.0, 1.0, np.nan, np.inf, -np.inf],
        "constant": [4.0] * 7,
        "all_invalid": [np.nan, np.inf, -np.inf, np.nan, np.nan, np.nan, np.nan],
    })
    result = build_feature_summary(frame)
    z = result["zero_heavy"]
    assert z["finite_count"] == 4
    assert z["missing_count"] == 1
    assert z["positive_infinity_count"] == 1
    assert z["negative_infinity_count"] == 1
    assert z["zero_count"] == 3
    assert z["zero_proportion_among_finite"] == pytest.approx(0.75)
    assert z["minimum"] == 0.0 and z["maximum"] == 1.0
    assert "0.99" in z["quantiles"]
    assert result["constant"]["is_constant"] is True
    assert result["constant"]["iqr"] == 0.0
    assert result["all_invalid"]["is_all_missing_or_nonfinite"] is True
    assert result["all_invalid"]["finite_count"] == 0


def test_summary_marks_zero_heavy_at_ninety_percent():
    assert build_feature_summary(pd.DataFrame({"x": [0]*9+[1]}))["x"]["is_zero_heavy_90pct"] is True


def make_fixture(tmp_path, *, reverse_artifact_features=False):
    rng = np.random.default_rng(7)
    n = 100
    frame = pd.DataFrame({
        "f1": rng.normal(size=n),
        "f2": rng.normal(loc=2, scale=3, size=n),
        "f3": rng.integers(0, 4, size=n).astype(float),
    })
    frame["Target"] = np.array([0, 1] * (n // 2), dtype=np.int8)
    frame["Original_Label"] = np.where(frame["Target"] == 1, "Attack", "BENIGN")
    features = ["f1", "f2", "f3"]
    x_train, _, y_train, _ = train_test_split(
        frame[features], frame["Target"], test_size=0.2,
        random_state=42, stratify=frame["Target"]
    )
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=100)),
    ]).fit(x_train, y_train)
    model_path = tmp_path / "model.joblib"
    artifact_features = list(reversed(features)) if reverse_artifact_features else features
    joblib.dump({"model": model, "feature_columns": artifact_features}, model_path)
    data_path = tmp_path / "sample.csv"
    frame.to_csv(data_path, index=False)
    return data_path, model_path, frame, features


def test_end_to_end_profile_generation_excludes_validation_rows(tmp_path):
    data, model, frame, features = make_fixture(tmp_path)
    out = tmp_path / "profile.json"
    profile = generate_profile(data, model, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert profile == loaded
    assert profile["split"]["fit_rows"] == 80
    assert profile["split"]["validation_rows"] == 20
    assert profile["reconstruction_validation"]["validation_row_count"] == 20
    assert profile["reconstruction_validation"]["scaler_n_samples_seen_match"] is True
    assert all(v["row_count"] == 80 for v in profile["feature_summary"].values())
    assert profile["feature_columns"] == features


def test_rejects_mismatched_feature_order(tmp_path):
    data, model, _, _ = make_fixture(tmp_path, reverse_artifact_features=True)
    with pytest.raises(ValueError, match="schema/order"):
        generate_profile(data, model, tmp_path / "profile.json")


def test_rejects_inconsistent_preprocessing_statistics(tmp_path):
    data, model_path, frame, features = make_fixture(tmp_path)
    artifact = joblib.load(model_path)
    artifact["model"].named_steps["scaler"].mean_[0] += 10
    joblib.dump(artifact, model_path)
    x_train, _, _, _ = train_test_split(
        frame[features], frame["Target"], test_size=0.2,
        random_state=42, stratify=frame["Target"]
    )
    with pytest.raises(ValueError, match="scaler mean/variance"):
        validate_reconstruction(x_train, artifact, validation_row_count=20)


def test_refuses_to_overwrite_existing_output(tmp_path):
    data, model, _, _ = make_fixture(tmp_path)
    out = tmp_path / "profile.json"
    out.write_text('{"keep":"me"}', encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        generate_profile(data, model, out)
    assert out.read_text(encoding="utf-8") == '{"keep":"me"}'
