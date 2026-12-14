"""Check the feature-shift report using small synthetic capture files."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import audit_feature_shift as audit


def test_audit_uses_benign_rows_and_preserves_model(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    source = tmp_path / "MachineLearningCSV" / "MachineLearningCVE"
    source.mkdir(parents=True)
    models = tmp_path / "models"
    models.mkdir()
    (tmp_path / "reports").mkdir()

    model_path = models / "logistic_regression_baseline.joblib"
    joblib.dump({"feature_columns": ["duration", "packets"]}, model_path)
    original_model = model_path.read_bytes()

    for day, offset in (("Monday", 2), ("Wednesday", 0), ("Friday", 100)):
        pd.DataFrame({
            "duration": np.arange(12, dtype=float) + offset,
            "packets": np.arange(12, dtype=float) + 1,
            "Label": ["BENIGN"] * 8 + ["Attack"] * 4,
        }).to_csv(source / f"{day}-capture.csv", index=False)

    audit.main()
    output = tmp_path / "reports" / "feature_shift_wednesday_benign.json"
    report = json.loads(output.read_text(encoding="utf-8"))

    assert report["feature_count"] == 2
    assert report["days"]["friday"]["sampled_benign_rows"] == 8
    assert report["days"]["wednesday"]["sampled_benign_rows"] == 8
    assert report["days"]["friday"]["features"]["duration"]["median"] == 103.5
    assert report["top_median_shifts"]["friday"][0]["feature"] == "duration"
    assert model_path.read_bytes() == original_model

    with pytest.raises(FileExistsError):
        audit.main()
