import json
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from src import drift_api as api
from src.psi_monitor import build_spec

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setattr(api,'DB',tmp_path/'history.db')
    monkeypatch.setattr(api,'SPEC',tmp_path/'spec.json')
    api.SPEC.write_text(json.dumps(build_spec(pd.DataFrame({'x':range(100),'y':[0]*100}),{})))
    app=FastAPI()
    app.include_router(api.router)
    with TestClient(app) as c:
        yield c

def post(c,body=b'x,y\n1,0\n,1',save='false'):
    return c.post('/drift/score?save='+save,headers={'Content-Type':'text/csv'},content=body)

def test_preview(client):
    data=post(client).json()
    assert data['id'] is None and data['summary']['invalid_cells']==1
    assert data['report']['features']['y']['novel_value_rate']==0.5
    assert not api.DB.exists()

def test_persist(client):
    for _ in range(2):
        assert post(client,save='true').status_code==200
    rows=client.get('/drift/history?limit=1').json()
    assert len(rows)==1 and rows[0]['id']==2 and 'report' not in rows[0]
    assert rows[0]['psi_features']==1 and rows[0]['constants_with_novelty']==1

def test_wrong_schema(client):
    assert post(client,b'x,y,z\n1,2,3','true').status_code==422
    assert client.get('/drift/history').json()==[]

def test_bounds(client,monkeypatch):
    monkeypatch.setattr(api,'LIMIT',3)
    assert post(client).status_code==413
    assert client.get('/drift/history?limit=101').status_code==422
    assert client.post('/drift/score').status_code==415

def test_missing_reference(client):
    api.SPEC.unlink()
    assert post(client).status_code==503

def test_missing_values(client):
    assert post(client,b'x,y\n,\n').json()['summary']['max_psi'] is None

def test_retention(client):
    for i in range(501):
        api.history({'value':i})
    rows=api.history(limit=501)
    assert len(rows)==500 and rows[-1]['value']==1
