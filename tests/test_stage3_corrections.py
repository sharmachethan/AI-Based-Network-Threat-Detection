import numpy as np
import pandas as pd
from src.stage3_psi_experiments import synthetic_batch, _quality_snapshot, nested_zero_mass_batch

def test_synthetic_batch_accepts_fractional_values_without_mutating_source():
    source=pd.DataFrame({'x':pd.Series([1,2,0],dtype='int64')})
    changed=synthetic_batch(source,'x'); changed.loc[0,'x']=1.25
    assert changed['x'].dtype=='float64' and source.loc[0,'x']==1

def test_quality_snapshot_records_missing_infinity_and_bounds():
    frame=pd.DataFrame({'x':[0.,1.,np.nan,np.inf,-np.inf,99.]})
    fs={'strategy':'quantile','minimum':0.,'maximum':1.}
    q=_quality_snapshot(frame,'x',fs,pd.Series([0.,1.]))
    assert q['missing_count']==1
    assert q['positive_infinity_count']==1 and q['negative_infinity_count']==1
    assert q['underflow_count']==0 and q['overflow_count']==1


def test_zero_mass_uses_eligible_nonzero_rows_and_nested_selection():
    frame=pd.DataFrame({'x':[0.,1.,2.,3.,4.,np.nan,0.,5.,6.,7.]})
    eligible=frame.index[frame.x.notna() & np.isfinite(frame.x) & (frame.x != 0)].to_numpy()
    order=np.array([1,2,3,4,7,8,9])
    small, sm=nested_zero_mass_batch(frame,'x',.2,order)
    large, lg=nested_zero_mass_batch(frame,'x',.6,order)
    assert sm['eligible_nonzero_count']==7 and sm['actual_modified_count']==1
    assert lg['actual_modified_count']==4
    assert set(small.index[small.x==0]).issubset(set(large.index[large.x==0]))
    assert lg['modified_zero_proportion'] > sm['modified_zero_proportion']
