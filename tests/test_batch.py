"""CSV import checks use the installed model, without needing the dataset CSV."""

import csv
import io
import sys

import joblib
import pandas as pd

from fastapi.testclient import TestClient

from src import database
from src.api import app, feature_columns

client = TestClient(app)


def make_csv(rows, headers=None):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(headers or ["flow_id", *feature_columns])
    writer.writerows(rows)
    return output.getvalue()


def test_batch_saves_good_row_and_reports_bad_row(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "batch.db")
    database.initialize_database()
    good = ["valid-flow", *(["0"] * len(feature_columns))]
    bad = ["invalid-flow", "not-a-number", *(["0"] * (len(feature_columns) - 1))]
    response = client.post("/predict/batch", content=make_csv([good, bad]),
                           headers={"Content-Type": "text/csv"})
    assert response.status_code == 200
    body = response.json()
    assert (body["rows"], body["saved"], body["failed"]) == (2, 1, 1)
    assert body["results"][0]["record_id"] == 1
    assert body["results"][1]["flow_id"] == "invalid-flow"
    assert len(database.get_recent_predictions()) == 1


def test_batch_rejects_schema_and_oversize_before_saving(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "batch.db")
    database.initialize_database()
    missing_feature = make_csv([["flow"]], ["flow_id"])
    assert client.post("/predict/batch", content=missing_feature,
                       headers={"Content-Type": "text/csv"}).status_code == 422
    duplicated_header = make_csv([], ["flow_id", "flow_id", *feature_columns])
    assert client.post("/predict/batch", content=duplicated_header,
                       headers={"Content-Type": "text/csv"}).status_code == 422
    assert client.post("/predict/batch", content=b"a" * (2 * 1024 * 1024 + 1),
                       headers={"Content-Type": "text/csv"}).status_code == 413
    assert database.get_recent_predictions() == []


def test_batch_requires_csv_content_type():
    assert client.post("/predict/batch", json={"flow_id": "test"}).status_code == 415


def test_demo_generator_exports_only_finite_features(tmp_path, monkeypatch):
    from src import create_batch_demo
    monkeypatch.setattr(create_batch_demo, "ROOT", tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "data").mkdir()
    joblib.dump({"feature_columns": ["duration", "bytes"]},
                tmp_path / "models" / "logistic_regression_baseline.joblib")
    pd.DataFrame({"duration": [1, 2, 3], "bytes": [4, float("inf"), 6],
                  "Target": [1, 1, 0]}).to_csv(
        tmp_path / "data" / "binary_network_flows.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["create_batch_demo", "--count", "2"])
    create_batch_demo.main()
    with (tmp_path / "data" / "batch_demo.csv").open(newline="") as handle:
        generated = list(csv.DictReader(handle))
    assert len(generated) == 2
    assert set(generated[0]) == {"flow_id", "duration", "bytes"}
    assert generated[0]["flow_id"] == "demo-source-row-0"
    assert generated[1]["flow_id"] == "demo-source-row-2"
