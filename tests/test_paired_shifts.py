import numpy as np
import pandas as pd
import pytest
from src.paired_shifts import FEATURES, SEED, experiment, export, partitions, variants
from src.psi_monitor import build_spec, calculate_psi
from src.stage3_psi_experiments import split_validation


def test_partition_matches_v2():
    y = pd.Series([0,1]*500)
    fit, cal, reserved = partitions(y)
    from sklearn.model_selection import train_test_split
    _, val = train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
    old, rest, _, _ = split_validation(pd.DataFrame({"i":val}),y.iloc[val],SEED)
    assert np.array_equal(old.i,cal) and np.array_equal(rest.i,reserved)
    assert len(set(fit)|set(cal)|set(reserved)) == len(y)


def test_non_cumulative_and_finite():
    x = np.r_[np.arange(20), np.inf, -np.inf, np.nan]
    original = x.copy()
    seen = list(variants(x,3,np.random.default_rng(2)))
    for dose, ix, shifted in seen:
        assert len(ix)==4 and np.array_equal(ix,seen[0][1])
        expected = original.copy()
        expected[ix] += dose*3
        np.testing.assert_equal(expected,shifted)
    np.testing.assert_equal(original,x)


def test_zero_iqr():
    with pytest.raises(ValueError):
        list(variants(np.arange(20),0,np.random.default_rng(2)))


def sample():
    df = pd.DataFrame({n:np.arange(100) for n in FEATURES})
    return df, build_spec(df,{})


def test_scoring_and_pairing():
    df, spec = sample()
    r = experiment(df,df,spec,2)
    pd.testing.assert_frame_equal(r,experiment(df,df,spec,2))
    assert len(r)==72
    for _,g in r.groupby(["feature","repetition"]):
        assert g.selection_sha256.nunique()==1
        assert set(g.changed)=={0,20}
        assert (g[g.magnitude==0].delta_psi==0).all()
        assert (g.after_invalid_count==0).all()
    x=df.astype(float)
    ix=np.random.default_rng([SEED,0,1]).choice(np.arange(100),20,replace=False)
    x.iloc[ix,0]+=49.5
    target=calculate_psi(df,x,spec,smoothing=.1)["features"][FEATURES[0]]
    assert r.iloc[9].after_psi==pytest.approx(target["psi"])
    assert r.iloc[9].new_overflow==target["overflow_count"]


def test_export_and_preservation(tmp_path):
    df,spec=sample()
    r=experiment(df,df,spec,2)
    out=tmp_path/"study"
    export(r,out)
    assert len(pd.read_csv(out/"paired_summary.csv"))==36
    for ext in ["png","pdf"]:
        assert (out/f"paired_shifts.{ext}").stat().st_size>1000
    with pytest.raises(FileExistsError):
        export(r,out)
