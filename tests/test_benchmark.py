import os
from pathlib import Path

import pandas as pd
import pytest

from src.benchmark_local import measure


def test_local_benchmark_uses_saved_schema_and_reports_only_timing(tmp_path):
    csv_path = tmp_path / "input.csv"
    pd.DataFrame({f"synthetic_feature_{i}": [0.0, 1.0]
                  for i in range(6)}).to_csv(csv_path, index=False)
    report = measure(Path(os.environ["NETWORK_MODEL_PATH"]), csv_path,
                     batch_runs=2, single_runs=3)
    assert report["rows"] == 2
    assert report["features"] == 6
    assert report["median_batch_rows_per_second"] > 0
    assert report["p95_single_ms"] >= report["median_single_ms"]
    assert "predictions" not in report

    pd.DataFrame({"wrong_feature": [0]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="lacks"):
        measure(Path(os.environ["NETWORK_MODEL_PATH"]), csv_path)
