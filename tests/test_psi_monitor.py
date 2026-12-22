import numpy as np
import pandas as pd
import pytest
from src.psi_monitor import build_spec, calculate_psi

def frame(x): return pd.DataFrame({"x":x})
def test_identical_reference_monitoring_zero_psi():
    r=frame(np.arange(100,dtype=float)); s=build_spec(r,{},smoothing=.5)
    out=calculate_psi(r,r,s)
    assert out["features"]["x"]["psi"] == pytest.approx(0,abs=1e-12)

def test_shifted_distribution_increases_psi():
    r=frame(np.arange(100,dtype=float)); s=build_spec(r,{},smoothing=.5)
    out=calculate_psi(r,frame(np.arange(100,dtype=float)+1000),s)
    assert out["features"]["x"]["psi"] > 0.1
    assert out["features"]["x"]["overflow_count"] == 100

def test_same_proportions_different_sample_sizes():
    r=frame(list(range(10))*10); s=build_spec(r,{},bins=4)
    a=calculate_psi(r,frame(list(range(10))*2),s)["features"]["x"]["psi"]
    b=calculate_psi(r,frame(list(range(10))*100),s)["features"]["x"]["psi"]
    assert a > 0 and b > 0
    assert a > b  # fixed pseudocount has greater relative effect on smaller batches

def test_duplicate_quantile_boundaries_and_count_conservation():
    r=frame([0]*95+[1,2,2,3,3]); s=build_spec(r,{},bins=10)
    f=s["features"]["x"]
    assert len(f["edges"]) < 11
    out=calculate_psi(r,r,s)["features"]["x"]
    assert sum(out["bin_counts"].values()) == out["quality"]["valid_count"]

def test_zero_heavy_and_constant_novel_values():
    r=pd.DataFrame({"z":[0]*95+list(range(1,6)), "c":[7.0]*100})
    s=build_spec(r,{})
    assert s["features"]["z"]["strategy"]=="zero_heavy"
    out=calculate_psi(r,pd.DataFrame({"z":[0,0,1,100], "c":[7,8,7,9]}),s)
    assert out["features"]["c"]["status"]=="scored_novel_value_rate"
    assert out["features"]["c"]["novel_value_rate"]==pytest.approx(.5)
    assert out["features"]["z"]["bin_counts"]["overflow"]==1

def test_unseen_values_underflow_overflow_and_edges():
    r=frame([10,20,30,40,50,60,70,80,90,100]); s=build_spec(r,{},bins=4)
    edges=s["features"]["x"]["edges"]
    monitor=frame([0,1000,*edges])
    result=calculate_psi(r,monitor,s)["features"]["x"]
    assert result["underflow_count"]==1 and result["overflow_count"]==1
    assert sum(result["bin_counts"].values())==len(monitor)
    assert result["status"]=="scored"

def test_missing_infinities_parse_failures_separate():
    r=frame(np.arange(1,21,dtype=float)); s=build_spec(r,{})
    m=frame([1,np.nan,np.inf,-np.inf,"bad"])
    q=calculate_psi(r,m,s)["features"]["x"]["quality"]
    assert q["missing_count"]==1 and q["positive_infinity_count"]==1
    assert q["negative_infinity_count"]==1 and q["parse_failure_count"]==1
    assert q["valid_count"]==1

def test_empty_batch_unscorable_and_all_invalid_reference():
    r=frame([1,2,3,4]); s=build_spec(r,{})
    out=calculate_psi(r,frame([]),s)["features"]["x"]
    assert out["status"]=="unscorable" and out["psi"] is None
    bad=build_spec(frame([np.nan,np.inf]),{})
    assert calculate_psi(frame([np.nan,np.inf]),frame([1]),bad)["features"]["x"]["status"]=="unscorable"

def test_extreme_finite_values_and_reproducibility():
    r=frame([1,2,3,4,5]); s1=build_spec(r,{},bins=3); s2=build_spec(r,{},bins=3)
    assert s1["features"]["x"]["edges"]==s2["features"]["x"]["edges"]
    out=calculate_psi(r,frame([-1e308,1e308]),s1)
    assert np.isfinite(out["features"]["x"]["psi"])

def test_schema_rejected():
    r=pd.DataFrame({"x":[1,2,3],"y":[4,5,6]}); s=build_spec(r,{})
    with pytest.raises(ValueError,match="schema"):
        calculate_psi(r[["y","x"]],r,s)

def test_reference_counts_sum_to_valid_count():
    r=frame([0]*95+list(range(1,6))); s=build_spec(r,{})
    f=s["features"]["x"]
    assert sum(f["reference_counts"].values())==f["valid_reference_count"]
