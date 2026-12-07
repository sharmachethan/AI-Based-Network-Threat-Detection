"""Give tests a temporary synthetic model; never depend on the 1 GB dataset.

This model tests API wiring only. It has no intrusion-detection validity.
The actual saved project model remains untouched and is used outside pytest.
"""

import atexit
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_directory = tempfile.TemporaryDirectory(prefix="threatdesk-test-model-")
atexit.register(_directory.cleanup)
_model_path = Path(_directory.name) / "synthetic-model.joblib"
_features = [f"synthetic_feature_{number}" for number in range(6)]
_random = np.random.default_rng(42)
_X = pd.DataFrame(_random.normal(size=(100, len(_features))), columns=_features)
_y = (_X[_features[0]] + _X[_features[1]] > 0).astype(int)
_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=200, random_state=42)),
])
_pipeline.fit(_X, _y)
joblib.dump({"model": _pipeline, "feature_columns": _features}, _model_path)
os.environ["NETWORK_MODEL_PATH"] = str(_model_path)
