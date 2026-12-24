"""Paired numerical sensitivity study. Run from the Threat Desk project root."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from src.psi_monitor import calculate_psi
from src.stage3_psi_experiments import sha256, DEFAULT_DATA, DEFAULT_SPEC, DEFAULT_MODEL

FEATURES = ("Destination Port", "Flow Duration", "Total Fwd Packets")
SEED = 20261222
ALPHAS = (0.1, 0.5, 1.0)
DOSES = (0., .25, .5, 1.)
OUT = Path("reports/stage3_paired_v3")


def partitions(y):
    fit, val = train_test_split(np.arange(len(y)), test_size=.2, random_state=42, stratify=y)
    cal, reserved = train_test_split(val, test_size=.5, random_state=SEED, stratify=y.iloc[val])
    return fit, cal, reserved


def variants(values, iqr, rng):
    if not np.isfinite(iqr) or iqr <= 0:
        raise ValueError("Reference IQR must be positive and finite")
    finite = np.flatnonzero(np.isfinite(values))
    if len(finite) < 5:
        raise ValueError("Too few valid rows for a 20% selection")
    chosen = np.sort(rng.choice(finite, len(finite)//5, replace=False))
    for dose in DOSES:
        x = values.astype(float, copy=True)
        x[chosen] += dose * iqr
        if not np.isfinite(x[chosen]).all():
            raise ValueError("Nonfinite shifted value")
        yield dose, chosen, x


def experiment(fit, batch, spec, repetitions=30):
    rows = []
    for j, name in enumerate(FEATURES):
        fs = spec["features"][name]
        if fs["strategy"] != "quantile":
            raise ValueError(f"Unexpected strategy for {name}")
        local = dict(spec, features={name: fs})
        ref = fit[[name]]
        q = fit[name].replace([np.inf,-np.inf], np.nan).quantile([.25,.75])
        iqr = float(q.iloc[1]-q.iloc[0])
        original = batch[name].to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(original)
        for rep in range(1, repetitions+1):
            rng = np.random.default_rng([SEED, j, rep])
            baseline = {}
            for dose, ix, x in variants(original, iqr, rng):
                key = hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest()
                current = pd.DataFrame({name:x})
                for alpha in ALPHAS:
                    r = calculate_psi(ref,current,local,smoothing=alpha)["features"][name]
                    if r["status"] != "scored" or not np.isfinite(r["psi"]):
                        raise ValueError(f"Unavailable PSI for {name}")
                    stats = dict(r["quality"], underflow=r["underflow_count"],
                                 overflow=r["overflow_count"], mean=x[valid].mean(),
                                 median=np.median(x[valid]), psi=r["psi"])
                    before = baseline.setdefault(alpha,stats)
                    rows.append(dict(feature=name, repetition=rep, smoothing=alpha,
                        magnitude=dose, reference_iqr=iqr, requested_increment=dose*iqr,
                        selection_sha256=key, selected=len(ix), changed=int((x[ix]!=original[ix]).sum()),
                        mean_increment=(x[ix]-original[ix]).mean(),
                        new_overflow=int(((original[ix]<=fs["maximum"]) & (x[ix]>fs["maximum"])).sum()),
                        delta_psi=stats["psi"]-before["psi"],
                        **{"before_"+k:v for k,v in before.items()},
                        **{"after_"+k:v for k,v in stats.items()}))
    return pd.DataFrame(rows)


def export(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = df.groupby(["feature","smoothing","magnitude"])
    if (df.groupby(["feature","repetition"]).selection_sha256.nunique()!=1).any():
        raise ValueError("Unpaired selections")
    summary = g.agg(n=("delta_psi","size"), mean_psi=("after_psi","mean"),
        mean_delta=("delta_psi","mean"), median_delta=("delta_psi","median"),
        p10=("delta_psi",lambda x:x.quantile(.1)), p90=("delta_psi",lambda x:x.quantile(.9)),
        mean_changed=("changed","mean"), mean_new_overflow=("new_overflow","mean")).reset_index()
    out.mkdir(parents=True,exist_ok=False)
    df.to_csv(out/"paired_scores.csv", index=False)
    summary.to_csv(out/"paired_summary.csv", index=False)
    fig, axes = plt.subplots(1,3,figsize=(12,4.3),layout="constrained")
    for ax, feature in zip(axes, FEATURES):
        for a,color,marker in zip(ALPHAS,["#036982","#C05014","#65459A"],["o","s","^"]):
            t=summary[(summary.feature==feature)&(summary.smoothing==a)]
            x=t.magnitude.to_numpy()
            ax.fill_between(x,t.p10.to_numpy(),t.p90.to_numpy(),color=color,alpha=.11)
            ax.plot(x,t.median_delta,marker=marker,color=color,label=f"α = {a}")
        ax.set(title=feature,xticks=DOSES,xlabel="Shift × training IQR")
        ax.grid(axis="y",alpha=.2)
        ax.axhline(0,color="grey",lw=.7)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Change in PSI from paired baseline")
    axes[0].legend(frameon=False)
    fig.suptitle("Numerical sensitivity  |  Median and 10th–90th percentiles across row selections")
    for ext in ("png","pdf"):
        fig.savefig(out/f"paired_shifts.{ext}",dpi=300)
    plt.close(fig)
    print(summary[summary.smoothing==.5].to_string(index=False))


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserving existing {OUT}")
    cfg = json.loads(Path("reports/stage3_psi_v2/experiment_config.json").read_bytes())
    hashes = {}
    for path,key in [(DEFAULT_DATA,"training_sample_sha256"),(DEFAULT_SPEC,"reference_spec_sha256"),
                     (DEFAULT_MODEL,"model_sha256")]:
        hashes[key] = sha256(path)
        if hashes[key] != cfg[key]:
            raise ValueError(f"V2 input mismatch for {path}")
    if cfg["seed"] != SEED:
        raise ValueError("V2 seed mismatch")
    spec = json.loads(DEFAULT_SPEC.read_bytes())
    data = pd.read_csv(DEFAULT_DATA,usecols=["Target",*FEATURES],low_memory=True)
    y = data.Target.astype("int8")
    fit, cal, reserved = partitions(y)
    if (len(fit),len(cal),len(reserved)) != (80000,10000,10000) or set(cal)&set(reserved):
        raise ValueError("Unexpected split")
    if {str(k):int(v) for k,v in y.iloc[cal].value_counts().items()} != cfg["calibration_class_counts"]:
        raise ValueError("V2 class counts disagree")
    result = experiment(data.iloc[fit],data.iloc[cal[:5000]],spec)
    export(result,OUT)
    metadata = dict(hashes,seed=SEED, fit_rows=len(fit), calibration_rows=len(cal),
        reserved_rows_scored=0, batch="First 5000 calibration rows, fixed", repetitions=30,
        selection="floor(20% of finite values), paired within feature and repetition",
        batch_sha256=hashlib.sha256(cal[:5000].astype("<i8").tobytes()).hexdigest(),
        smoothing=ALPHAS, doses=DOSES, numpy=np.__version__, pandas=pd.__version__,
        sklearn=sklearn.__version__, runner_sha256=sha256(__file__))
    (OUT/"paired_config.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"Completed {len(result)} scores in {OUT}")


if __name__ == "__main__":
    main()
