import pytest
from src import drift_history_view as view

ROW = dict(id=1, source="CSV upload", created_at_utc="2026-12-23T15:26:44+00:00",
           reference_sha256="a", smoothing=0.5, flows=1000, psi_features=70,
           invalid_cells=100, constants_with_novelty=8, max_psi=2., top_feature="flag")


@pytest.mark.parametrize("field,value", [("flows",5000),("psi_features",69),
                                         ("reference_sha256","b"),("smoothing",1.)])
def test_separate_groups(field,value):
    other = dict(ROW, id=2, **{field:value})
    assert len(view.groups([ROW,other])) == 2
    with pytest.raises(ValueError):
        view.comparison(ROW, other)


def test_order_and_difference():
    second = dict(ROW,id=2,max_psi=1.,invalid_cells=0)
    assert list(view.groups([second,ROW]).values()) == [[ROW,second]]
    assert view.comparison(ROW,second)["B minus A"].tolist() == [-1,-100,0]


def test_missing_score():
    assert view.comparison(ROW,dict(ROW,max_psi=None))["B minus A"].isna().iloc[0]


def test_local_time():
    assert view.table([ROW])["Recorded (IST)"].iloc[0] == "2026-12-23 20:56:44"


def test_save(monkeypatch):
    calls = []
    monkeypatch.setattr(view,"read_batch",lambda data,spec: None)
    monkeypatch.setattr(view,"request",lambda *args: calls.append(args) or {"id":3})
    assert view.save_csv(b"sample",{}) == 3
    assert calls == [("/score?save=true",b"sample")]
