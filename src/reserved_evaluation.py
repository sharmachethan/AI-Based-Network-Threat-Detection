"""Fixed internal classification recheck and reserved drift evaluation."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn import metrics as m

from src.build_reference_profile import reconstruct_training_rows, validate_reconstruction
from src.paired_shifts import partitions
from src.stage3_psi_experiments import DEFAULT_DATA, DEFAULT_MODEL, DEFAULT_SPEC, sha256
from src.psi_monitor import calculate_psi

OUT = Path("reports/reserved_evaluation_v1")
THRESHOLD = 0.60
ALPHA = 0.5
BATCH = 1000
EXPECTED = {
    "training_sample_sha256": "424911bb73b0456321fdab75296255c00572ad3a689a3605e7a518f3657c7b26",
    "reference_spec_sha256": "1c90c9693fd4c968699f6588f974d31049ef02b5d8b440dcbbfaa8ab7233cdb6",
    "model_sha256": "7e5dad8c88634a3935c009c1818acca9c8c39b117acd69fa8c8405093516e061",
    "batch_sha256": "68ebe3f6db7159d4275a2c39d16a49a05a5355c199dd0d90f905ac14b0a0ebcb"
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(ix):
    return hashlib.sha256(np.asarray(ix, dtype="<i8").tobytes()).hexdigest()


def index_audit(folder):
    files = [folder / f"{name}_indices.npy" for name in ("sample", "threshold_validation", "test")]
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        return {"status": "unverified", "missing": missing}
    arrays = [np.load(p, allow_pickle=False) for p in files]
    for p, a, n in zip(files, arrays, (100000, 50000, 566149)):
        require(a.shape == (n,) and a.dtype.kind in "iu" and a.min() >= 0
                and np.unique(a).size == n, f"Unexpected indices in {p}")
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        require(not np.intersect1d(arrays[i], arrays[j]).size, "Index sets overlap")
    return {"status": "disjoint index files only", "sha256": {p.name: sha256(p) for p in files}}


def prepare():
    for path, key in [(DEFAULT_MODEL, "model_sha256"), (DEFAULT_SPEC, "reference_spec_sha256"),
                      (DEFAULT_DATA, "training_sample_sha256")]:
        require(sha256(path) == EXPECTED[key], f"V3 hash mismatch: {path}")
    indices = index_audit(DEFAULT_DATA.parent)
    spec = json.loads(DEFAULT_SPEC.read_bytes())
    saved = joblib.load(DEFAULT_MODEL)
    model = saved["model"]
    cols = list(saved["feature_columns"])
    require(len(cols) == 78 and cols == list(spec["features"]), "Unexpected schema")
    require(list(model.classes_) == [0, 1], "Unexpected model classes")
    require(spec["smoothing"]["pseudocount_per_category"] == ALPHA, "Unexpected smoothing")
    data = pd.read_csv(DEFAULT_DATA, low_memory=True)
    require(len(data) == 100000 and data.Target.isin([0, 1]).all(), "Unexpected training sample")
    y = data.Target.astype("int8")
    fit, cal, reserved = partitions(y)
    require(tuple(map(len, (fit, cal, reserved))) == (80000, 10000, 10000)
            and np.array_equal(np.sort(np.r_[fit, cal, reserved]), np.arange(len(data))),
            "Invalid split")
    require(digest(cal[:5000]) == EXPECTED["batch_sha256"], "V3 calibration mismatch")
    train, validation = reconstruct_training_rows(data, cols)
    require(np.array_equal(train.index, fit), "Fit indices differ")
    checks = validate_reconstruction(train, saved, len(validation))
    meta = dict(v3_checks=EXPECTED, reconstruction=checks, index_audit=indices,
                partitions={k:digest(v) for k,v in zip(("fit","calibration","reserved"),(fit,cal,reserved))},
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, joblib=joblib.__version__,
                code={p.name:sha256(p) for p in [Path(__file__),Path("src/paired_shifts.py"),
                       Path("src/psi_monitor.py"),Path("src/build_reference_profile.py")]})
    return model, train, data.loc[reserved, cols], y.iloc[reserved].to_numpy(), spec, meta


def classification(y, p):
    y, p = np.asarray(y), np.asarray(p)
    require(y.ndim == 1 and y.shape == p.shape and set(y) == {0, 1}
            and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid scores or labels")
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = map(int, m.confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision, recall, _ = m.precision_recall_curve(y, p)
    return dict(rows=len(y), threshold=THRESHOLD, tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=m.accuracy_score(y,pred), precision=m.precision_score(y,pred,zero_division=0),
                recall=m.recall_score(y,pred), f1=m.f1_score(y,pred), specificity=tn/(tn+fp),
                false_positive_rate=fp/(tn+fp), false_negative_rate=fn/(fn+tp),
                balanced_accuracy=m.balanced_accuracy_score(y,pred), mcc=m.matthews_corrcoef(y,pred),
                roc_auc=m.roc_auc_score(y,p), pr_auc_trapezoid=m.auc(recall,precision),
                average_precision=m.average_precision_score(y,p))


def drift(train, x, spec, size=BATCH):
    require(len(x)>0 and len(x)%size==0, "Incomplete batches")
    details, batches = [], []
    for start in range(0, len(x), size):
        batch = start//size+1
        t = perf_counter()
        scores = calculate_psi(train, x.iloc[start:start+size], spec, smoothing=ALPHA)["features"]
        elapsed = perf_counter()-t
        valid = {}
        for name, r in scores.items():
            if r["status"] == "scored":
                require(np.isfinite(r["psi"]), "Nonfinite PSI")
                valid[name] = r["psi"]
            details.append(dict(batch=batch, feature=name, status=r["status"], psi=r.get("psi"),
                                novelty=r.get("novel_value_rate"), below=r.get("underflow_count"),
                                above=r.get("overflow_count"), **r["quality"]))
        top = max(valid, key=valid.get) if valid else None
        batches.append(dict(batch=batch, rows=size, scored=len(valid), top_feature=top,
                            max_psi=valid.get(top), invalid_cells=sum(r["quality"]["invalid_count"]
                            for r in scores.values()), drift_seconds=elapsed))
    return pd.DataFrame(details), pd.DataFrame(batches)


def benchmark(model, x):
    row = x.iloc[:1]
    model.predict_proba(row)
    times = []
    for _ in range(100):
        start = perf_counter()
        model.predict_proba(row)
        times.append(1000*(perf_counter()-start))
    t = perf_counter()
    p = model.predict_proba(x)[:,1]
    elapsed = perf_counter()-t
    return p, dict(single_row_calls=100, median_ms=float(np.median(times)),
                   p95_ms=float(np.percentile(times,95)), batch_seconds=elapsed,
                   rows_per_second=len(x)/elapsed)


def peak_mib():
    if platform.system()=="Windows":
        import ctypes as c
        from ctypes import wintypes as w
        class Counters(c.Structure):
            _fields_ = [("cb",w.DWORD),("faults",w.DWORD),("peak",c.c_size_t),
                        ("rest",c.c_size_t*7)]
        info=Counters()
        info.cb=c.sizeof(info)
        if c.windll.psapi.GetProcessMemoryInfo(w.HANDLE(-1),c.byref(info),info.cb):
            return info.peak/2**20
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if platform.system()=="Darwin" else 1024)


def figures(out, y, p, metrics, batches):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2, figsize=(11,8), layout="constrained")
    a,b,c,d=axes.flat
    m.ConfusionMatrixDisplay.from_predictions(y,p>=THRESHOLD,display_labels=["Benign","Attack"],
        colorbar=False,cmap="Blues",values_format="d",ax=a)
    a.set_title("Classification at 0.60")
    fpr,tpr,_=m.roc_curve(y,p)
    b.plot(fpr,tpr,color="#006D77")
    b.plot([0,1],[0,1],"--",color="gray")
    b.set(title=f"ROC area {metrics['roc_auc']:.4f}",xlabel="False positive rate",ylabel="Recall")
    precision, recall, _=m.precision_recall_curve(y,p)
    c.plot(recall,precision,color="#006D77")
    c.axhline(np.mean(y),ls="--",color="gray")
    c.set(title=f"Average precision {metrics['average_precision']:.4f}",xlabel="Recall",ylabel="Precision")
    d.bar(batches.batch,batches.max_psi,color="#32689A")
    d.set(title="Maximum feature PSI per batch",xlabel="Random split order",ylabel="Maximum PSI",
          xticks=batches.batch)
    fig.suptitle("Threat Desk   |   Internal validation subset and reserved drift batches")
    for ext in ("pdf","png"):
        fig.savefig(out/f"evaluation.{ext}",dpi=300)
    plt.close(fig)


def evaluate(model, train, x, y, spec, meta, out=OUT):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        tmp=Path(temp)
        p, speed=benchmark(model,x)
        metrics=classification(y,p)
        details,batches=drift(train,x,spec)
        speed["process_peak_mib_before_plots"]=peak_mib()
        summary=dict(scope="Previously validated subset for classification. Reserved for drift only.",
                     classification=metrics, benchmark=speed, smoothing=ALPHA, batch_size=BATCH,
                     batches=len(batches), provenance=meta)
        details.to_csv(tmp/"feature_drift.csv",index=False)
        batches.to_csv(tmp/"batch_drift.csv",index=False)
        figures(tmp,y,p,metrics,batches)
        (tmp/"evaluation.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
        out.mkdir()
        for file in tmp.iterdir():
            file.rename(out/file.name)
    print(json.dumps(metrics,indent=2))
    print(batches.to_string(index=False))
    print("Saved",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=parser.parse_args()
    if args.run and OUT.exists():
        raise FileExistsError(OUT)
    inputs=prepare()
    if args.check:
        print(json.dumps(inputs[-1],indent=2))
        print("Input checks passed. No reserved predictions or PSI computed.")
    else:
        evaluate(*inputs)
