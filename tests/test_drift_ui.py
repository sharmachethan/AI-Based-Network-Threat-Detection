import pandas as pd
from src.psi_monitor import build_spec
from src.drift_view import compare, read_batch
from src.drift_ui import example, display_table, top_scores

def spec():
    return build_spec(pd.DataFrame({"Flow":range(100),"Constant":[0]*100,"Sparse":[0]*95+[1]*5}),{})

def test_baseline_reproducible():
    s=spec()
    pd.testing.assert_frame_equal(example(s),example(s))

def test_shift():
    s=spec()
    x=example(s,True)
    a,r=compare(read_batch(x.to_csv(index=False).encode(),s),s)
    assert a.invalid.sum()==100
    assert r["features"]["Constant"]["novel_value_rate"]==.05
    assert a.PSI.max()>compare(example(s),s)[0].PSI.max()

def test_summary():
    s=spec()
    a,_=compare(example(s,True),s)
    assert display_table(a)["Novelty (%)"].max()==5
    assert len(top_scores(a))==2

def test_empty_quality():
    s=spec()
    a,_=compare(example(s)*float("nan"),s)
    assert top_scores(a).empty
