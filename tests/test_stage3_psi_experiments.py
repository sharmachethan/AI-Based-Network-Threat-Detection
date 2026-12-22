import numpy as np
import pandas as pd
from src.stage3_psi_experiments import split_validation

def test_validation_partition_is_disjoint_and_complete():
    x = pd.DataFrame({"x": np.arange(200)})
    y = pd.Series([0, 1] * 100)
    cal, final, yc, yf = split_validation(x, y, 123)
    assert len(cal) == len(final) == 100
    assert set(cal.x).isdisjoint(set(final.x))
    assert set(cal.x) | set(final.x) == set(x.x)
    assert yc.value_counts().to_dict() == yf.value_counts().to_dict()

def test_split_reproducible():
    x = pd.DataFrame({"x": np.arange(200)})
    y = pd.Series([0, 1] * 100)
    a = split_validation(x, y, 9)
    b = split_validation(x, y, 9)
    assert a[0].x.tolist() == b[0].x.tolist()
    assert a[1].x.tolist() == b[1].x.tolist()
