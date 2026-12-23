"""Drift Monitor presentation and synthetic, marginal-only examples."""
import numpy as np
import pandas as pd

LABELS = dict(feature="Feature", status="Method", novelty="Novelty (%)",
              invalid="Invalid cells", missing="Missing", parse_errors="Parse errors",
              positive_inf="+Infinity", negative_inf="−Infinity",
              below="Below minimum", above="Above maximum")


def example(spec, shifted=False):
    """Approximate each training histogram independently without reading any flow records."""
    rng = np.random.default_rng(42)
    cols = {}
    for name, f in spec["features"].items():
        strategy = f["strategy"]
        if strategy == "all_invalid":
            x = np.full(1000, np.nan)
        elif strategy == "constant":
            x = np.full(1000, f["constant_value"], dtype=float)
            if shifted:
                x[:50] += 1
        else:
            bins = [k for k in f["categories"] if f["reference_counts"][k]]
            weights = np.array([f["reference_counts"][k] for k in bins], dtype=float)
            counts = np.diff(np.r_[0, np.rint(1000 * weights.cumsum()/weights.sum()).astype(int)])
            values = []
            for k in bins:
                if k == "zero":
                    values.append(0.)
                else:
                    i = int(k.split("_")[1])
                    a, b = f["edges"][i:i+2]
                    v = a/2 + b/2
                    values.append(a if (v >= b or (strategy == "zero_heavy" and v == 0)) else v)
            x = np.repeat(np.array(values, dtype=float), counts)
            rng.shuffle(x)
        cols[name] = x
    frame = pd.DataFrame(cols)
    if shifted:
        features = [n for n,f in spec["features"].items() if f["strategy"] == "quantile"]
        for n in features[:5]:
            frame.loc[:299,n] = spec["features"][n]["maximum"]
        if features:
            frame.loc[900:,features[0]] = np.nan
    return frame


def display_table(summary):
    out = summary.copy()
    out["novelty"] = pd.to_numeric(out.novelty, errors="coerce") * 100
    out["PSI"] = pd.to_numeric(out.PSI, errors="coerce")
    out["status"] = out.status.replace({"scored":"PSI", "scored_novel_value_rate":"Novelty", "unscorable":"Unavailable"})
    return out.rename(columns=LABELS)


def top_scores(summary):
    return display_table(summary).dropna(subset=["PSI"]).nlargest(10, "PSI")[["Feature","PSI"]]
