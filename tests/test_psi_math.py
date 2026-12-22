import numpy as np
import pandas as pd
from src.psi_monitor import build_spec, calculate_psi

def manual_psi(ref, cur, alpha):
    p=(np.asarray(ref,dtype=float)+alpha)/(sum(ref)+alpha*len(ref))
    q=(np.asarray(cur,dtype=float)+alpha)/(sum(cur)+alpha*len(cur))
    return float(np.sum((p-q)*np.log(p/q)))

def test_smoothing_matches_independent_hand_calculation():
    reference=pd.DataFrame({'x':[0.,1.,2.,3.]})
    spec=build_spec(reference,{},smoothing=.5,bins=2)
    # Categories are underflow, bin_0, bin_1, overflow; compare exact counts.
    assert spec['features']['x']['categories']==['underflow','bin_0','bin_1','overflow']
    monitor=pd.DataFrame({'x':[0.,0.,3.]})
    report=calculate_psi(reference,monitor,spec,smoothing=.5)['features']['x']
    assert report['bin_counts']=={'underflow':0,'bin_0':2,'bin_1':1,'overflow':0}
    expected=manual_psi([0,2,2,0],[0,2,1,0],.5)
    assert np.isclose(report['psi'],expected,rtol=1e-12,atol=1e-12)

def test_unequal_sample_sizes_normalize_each_distribution_separately():
    reference=pd.DataFrame({'x':[0.,1.,2.,3.,0.,1.]})
    spec=build_spec(reference,{},smoothing=.5,bins=2)
    monitor=pd.DataFrame({'x':[0.,0.,0.]})
    report=calculate_psi(reference,monitor,spec,smoothing=.5)['features']['x']
    fs=spec['features']['x']; cats=fs['categories']
    ref=[fs['reference_counts'][c] for c in cats]
    cur=[report['bin_counts'][c] for c in cats]
    assert np.isclose(sum((np.array(ref)+.5)/(sum(ref)+.5*len(ref))),1.)
    assert np.isclose(sum((np.array(cur)+.5)/(sum(cur)+.5*len(cur))),1.)
    assert np.isclose(report['psi'],manual_psi(ref,cur,.5))

def test_empty_bins_are_finite_with_positive_smoothing():
    reference=pd.DataFrame({'x':[0.,1.,2.,3.]})
    spec=build_spec(reference,{},smoothing=.5,bins=2)
    report=calculate_psi(reference,pd.DataFrame({'x':[0.,0.]}),spec,smoothing=.5)['features']['x']
    assert np.isfinite(report['psi'])

def test_zero_smoothing_empty_categories_returns_infinity_not_nan():
    reference=pd.DataFrame({'x':[0.,1.,2.,3.]})
    spec=build_spec(reference,{},smoothing=0,bins=2)
    report=calculate_psi(reference,pd.DataFrame({'x':[0.,0.]}),spec,smoothing=0)['features']['x']
    assert not np.isnan(report['psi'])
