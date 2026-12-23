"""Read-only batch comparisons for the Threat Desk dashboard."""
import csv
import io
import json
import numpy as np
import pandas as pd
from src.psi_monitor import calculate_psi


def read_batch(data, spec):
    if len(data) > 10 * 1024**2:
        raise ValueError("CSV exceeds 10 MiB.")
    stream = io.StringIO(data.decode("utf-8-sig"))
    names = list(spec["features"])
    header = next(csv.reader(stream), [])
    if len(header) != len(names) or set(header) != set(names):
        raise ValueError("Use the exact feature names from the template, without labels or duplicate columns.")
    stream.seek(0)
    for i, row in enumerate(csv.reader(stream)):
        if i > 10000 or len(row) != len(names):
            raise ValueError("Check row width and the 10,000 flow limit.")
    stream.seek(0)
    batch = pd.read_csv(stream, dtype=str, keep_default_na=False, na_values=["", "NaN", "nan"])
    if batch.empty:
        raise ValueError("The CSV has no flows.")
    return batch[names]


def demo(spec):
    # Artificial stress case, never interpreted as measured traffic.
    cols = {}
    for name, f in spec["features"].items():
        cols[name] = np.full(1000, f.get("minimum", np.nan), dtype=float)
    frame = pd.DataFrame(cols)
    injected = False
    for name, f in spec["features"].items():
        if f["strategy"] == "constant":
            frame.loc[:49, name] += 1
        elif f["strategy"] == "quantile" and not injected:
            frame.loc[:99, name] = np.nan
            injected = True
    return frame


def compare(batch, spec):
    # calculate_psi reads only column order from its first argument.
    schema = pd.DataFrame(columns=list(spec["features"]))
    report = calculate_psi(schema, batch, spec)
    rows = []
    for name, r in report["features"].items():
        q = r["quality"]
        rows.append(dict(feature=name, status=r["status"], PSI=r.get("psi"),
                         novelty=r.get("novel_value_rate"), invalid=q["invalid_count"],
                         missing=q["missing_count"], parse_errors=q["parse_failure_count"],
                         positive_inf=q["positive_infinity_count"], negative_inf=q["negative_infinity_count"],
                         below=r.get("underflow_count"), above=r.get("overflow_count")))
    return pd.DataFrame(rows).sort_values("PSI", ascending=False), report
