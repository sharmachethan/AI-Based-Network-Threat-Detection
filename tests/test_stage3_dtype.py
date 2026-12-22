import numpy as np
import pandas as pd
from src.stage3_psi_experiments import synthetic_batch, extreme_batch


def test_integer_underflow_and_overflow_are_independent():
    base = pd.DataFrame(
        {"x": [0, 1, 2], "other": [3, 4, 5]}, index=[2, 4, 6], dtype="int64"
    )
    original = base.copy()
    low = extreme_batch(base, "x", [4], 0, 0.05, -1)
    high = extreme_batch(base, "x", [4], 2, 0.05, 1)
    assert low.x.dtype == high.x.dtype == np.dtype("float64")
    np.testing.assert_allclose(low.x, [0, -0.15, 2])
    np.testing.assert_allclose(high.x, [0, 2.3, 2])
    pd.testing.assert_series_equal(low.other, base.other)
    pd.testing.assert_frame_equal(base, original)


def test_fractional_shift_and_missingness_on_integer_feature():
    base = pd.DataFrame({"x": [1, 2, 3]}, dtype="int64")
    b = synthetic_batch(base, "x")
    b.loc[[0], "x"] += 0.25
    b.loc[[1], "x"] = np.nan
    np.testing.assert_allclose(b.x, [1.25, np.nan, 3])
    assert base.x.tolist() == [1, 2, 3]
