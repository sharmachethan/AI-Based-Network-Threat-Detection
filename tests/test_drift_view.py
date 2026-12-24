import pandas as pd
import pytest
from src.drift_view import demo, compare, read_batch
from src.psi_monitor import build_spec

def spec():
    return build_spec(pd.DataFrame({"duration":range(100),"flag":[0]*100}),{})

def test_demo():
    s=spec()
    assert compare(demo(s),s)[0].invalid.sum()==100

def test_order_and_quality():
    s=spec()
    batch=read_batch(b"flag,duration\n0,1\n1,bad\n",s)
    assert list(batch)==["duration","flag"]
    table,_=compare(batch,s)
    assert table.parse_errors.sum()==1
    assert table.novelty.max()==0.5

@pytest.mark.parametrize("payload",[b"flag,flag\n1,2",b"duration,flag\n",b"duration,flag\n1,2,3"])
def test_invalid(payload):
    with pytest.raises(ValueError):
        read_batch(payload,spec())
