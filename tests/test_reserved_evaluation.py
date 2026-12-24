import json
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from src import reserved_evaluation as ev
from src.psi_monitor import build_spec


def test_inclusive_threshold_and_rates():
    r=ev.classification([0,0,0,1,1],[.1,.3,.6,.59,.8])
    assert [r[k] for k in ("tn","fp","fn","tp")]==[2,1,1,1]
    assert r["false_positive_rate"]==pytest.approx(1/3)
    assert r["false_negative_rate"]==.5
    assert r["roc_auc"]==pytest.approx(5/6)


def test_perfect():
    r=ev.classification([0,1],[.2,.9])
    for key in ["accuracy","balanced_accuracy","f1","mcc","pr_auc_trapezoid","average_precision"]:
        assert r[key]==1


def test_invalid():
    for bad in [np.nan,1.01,-.1]:
        with pytest.raises(ValueError):
            ev.classification([0,1],[0,bad])


def test_missing_indices(tmp_path):
    assert ev.index_audit(tmp_path)["status"]=="unverified"


def test_index_overlap(tmp_path):
    for name,n in zip(["sample","threshold_validation","test"],[100000,50000,566149]):
        np.save(tmp_path/f"{name}_indices.npy",np.arange(n))
    with pytest.raises(ValueError,match="overlap"):
        ev.index_audit(tmp_path)


def test_drift_accounting():
    x=pd.DataFrame({"a":np.arange(20,dtype=float),"b":np.zeros(20)})
    batch=x.copy()
    batch.loc[1,"a"]=np.nan
    batch.loc[12,"b"]=1
    detail,r=ev.drift(x,batch,build_spec(x,{}),10)
    assert r.invalid_cells.tolist()==[1,0]
    assert r.scored.tolist()==[1,1]
    assert detail.iloc[-1].novelty==pytest.approx(.1)
    with pytest.raises(ValueError):
        ev.drift(x,batch,{},11)


def test_write_once(tmp_path):
    x=pd.DataFrame({"a":np.linspace(-1,1,1000)})
    y=(x.a>0).astype(int).to_numpy()
    model=LogisticRegression().fit(x,y)
    out=tmp_path/"reports"
    args=(model,x,x,y,build_spec(x,{}),{},out)
    ev.evaluate(*args)
    assert json.loads((out/"evaluation.json").read_text())["classification"]["rows"]==1000
    assert len(list(out.iterdir()))==5
    with pytest.raises(FileExistsError):
        ev.evaluate(*args)
