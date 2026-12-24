"""Local API client. No automatic writes and no raw CSV history."""
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from datetime import datetime
import pandas as pd
from src.drift_view import read_batch

BASE = "http://127.0.0.1:8000/drift"


def request(path, data=None):
    req = Request(BASE+path, data=data, headers={"Content-Type":"text/csv"} if data is not None else {})
    try:
        with urlopen(req, timeout=45 if data is not None else 5) as resp:
            return json.load(resp)
    except HTTPError as e:
        raise ValueError(f"HTTP {e.code}. Check the API, reference and CSV format.") from e


def save_csv(data, spec):
    read_batch(data, spec)
    return request("/score?save=true", data)["id"]


def group_key(row):
    return (row["reference_sha256"],row["smoothing"],row["flows"],row["psi_features"])


def groups(rows):
    result = {}
    for row in sorted(rows,key=lambda r:r["id"]):
        result.setdefault(group_key(row),[]).append(row)
    return result


def comparison(first,second):
    if group_key(first)!=group_key(second):
        raise ValueError("Incompatible run settings")
    result=[]
    for key,label in [("max_psi","Maximum PSI"),("invalid_cells","Invalid cells"),("constants_with_novelty","Constants with novelty")]:
        a,b=first.get(key),second.get(key)
        result.append({"Measure":label,"A":a,"B":b,"B minus A":None if a is None or b is None else b-a})
    return pd.DataFrame(result)


def table(rows):
    frame=pd.DataFrame(rows)
    frame["Recorded (IST)"]=pd.to_datetime(frame.created_at_utc,utc=True).dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d %H:%M:%S")
    return frame.rename(columns={"id":"Run","flows":"Flows","max_psi":"Maximum PSI","top_feature":"Top feature",
        "invalid_cells":"Invalid cells","constants_with_novelty":"Novel constants"})[
        ["Run","source","Recorded (IST)","Flows","Maximum PSI","Top feature","Invalid cells","Novel constants"]]


def illustrations(raw):
    import hashlib
    from src.drift_ui import example
    from src.drift_view import demo, compare
    spec = json.loads(raw)
    result = []
    for i, (label, frame) in enumerate([
        ("Synthetic baseline", example(spec)),
        ("Synthetic shift", example(spec, True)),
        ("Synthetic stress", demo(spec))
    ], 1):
        data, report = compare(frame, spec)
        scores = data.dropna(subset=["PSI"])
        result.append(dict(id=i, source=label, created_at_utc=report["created_at_utc"],
            reference_sha256=hashlib.sha256(raw).hexdigest(),
            smoothing=spec["smoothing"]["pseudocount_per_category"],
            flows=len(frame), psi_features=len(scores), invalid_cells=int(data.invalid.sum()),
            constants_with_novelty=int((data.novelty.astype(float)>0).sum()),
            max_psi=float(scores.PSI.max()) if len(scores) else None,
            top_feature=scores.feature.iloc[0] if len(scores) else None))
    return result
