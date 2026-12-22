"""Standalone offline PSI monitoring; no API/database/dashboard integration."""
from __future__ import annotations
import argparse, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from src.build_reference_profile import (
    DEFAULT_DATA, DEFAULT_MODEL, sha256_file, reconstruct_training_rows,
    validate_reconstruction,
)
DEFAULT_PROFILE = Path("reports/psi_reference_training_v1.json")
DEFAULT_MONITORING = Path("data/batch_demo.csv")

def _finite(series):
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)

def _counts(values, spec):
    valid=np.isfinite(values); x=values[valid]
    cats=list(spec["categories"]); counts={c:0 for c in cats}
    if spec["strategy"]=="all_invalid":
        return counts, valid, x
    if spec["strategy"]=="constant":
        for v in x:
            counts["reference_value" if v==spec["constant_value"] else "novel_value"]+=1
        return counts, valid, x
    for v in x:
        if spec["strategy"]=="zero_heavy" and v==0:
            counts["zero"]+=1; continue
        if v < spec["minimum"]:
            counts["underflow"]+=1; continue
        if v > spec["maximum"]:
            counts["overflow"]+=1; continue
        # Edges are left-closed/right-open, except final interval includes max.
        edges=spec["edges"]
        idx=int(np.searchsorted(edges, v, side="right")-1)
        idx=max(0,min(idx,len(edges)-2))
        counts[f"bin_{idx}"]+=1
    return counts, valid, x

def build_spec(frame, metadata, smoothing=0.5, bins=10):
    if smoothing < 0: raise ValueError("smoothing must be >= 0")
    if bins < 2: raise ValueError("bins must be >= 2")
    features={}
    for name in frame.columns:
        raw=frame[name]
        numeric=pd.to_numeric(raw,errors="coerce")
        arr=numeric.to_numpy(dtype=np.float64,na_value=np.nan)
        finite=arr[np.isfinite(arr)]
        parse_fail=int((raw.notna() & numeric.isna()).sum())
        pos=int(np.isposinf(arr).sum()); neg=int(np.isneginf(arr).sum())
        missing=int(raw.isna().sum())
        common={"missing_count":missing,"positive_infinity_count":pos,
                "negative_infinity_count":neg,"parse_failure_count":parse_fail}
        if len(finite)==0:
            spec={**common,"strategy":"all_invalid","edges":[],"categories":[],
                  "reference_counts":{},"reference_proportions":{},"valid_reference_count":0}
        elif np.all(finite==finite[0]):
            categories=["reference_value","novel_value"]
            spec={**common,"strategy":"constant","constant_value":float(finite[0]),
                  "minimum":float(finite[0]),"maximum":float(finite[0]),"edges":[],
                  "categories":categories,"reference_counts":{"reference_value":len(finite),"novel_value":0},
                  "reference_proportions":{"reference_value":1.0,"novel_value":0.0},
                  "valid_reference_count":len(finite)}
        else:
            zero_prop=float(np.mean(finite==0))
            strategy="zero_heavy" if zero_prop>=0.90 else "quantile"
            values=finite[finite!=0] if strategy=="zero_heavy" else finite
            q=np.linspace(0,1,bins+1)
            edges=np.unique(np.quantile(values,q)).astype(float).tolist()
            if len(edges)<2: # defensive: zero-heavy nonzero support may be constant
                strategy="zero_heavy"
                edges=[float(np.min(values)),float(np.max(values))]
            categories=[]
            if strategy=="zero_heavy": categories.append("zero")
            categories += ["underflow"]+[f"bin_{i}" for i in range(len(edges)-1)]+["overflow"]
            spec={**common,"strategy":strategy,"minimum":float(np.min(finite)),
                  "maximum":float(np.max(finite)),"edges":edges,"categories":categories,
                  "valid_reference_count":len(finite)}
            c,_,_=_counts(arr,spec)
            spec["reference_counts"]=c
            spec["reference_proportions"]={k:v/len(finite) for k,v in c.items()}
        features[name]=spec
    return {"spec_version":"1.0.0","created_at_utc":datetime.now(timezone.utc).isoformat(),
      "method":"PSI with fixed reference-derived bins; finite observations only",
      "smoothing":{"pseudocount_per_category":float(smoothing),"default":0.5,
                   "application":"add to each category count in both distributions, then normalize"},
      "binning":{"target_quantile_bins":bins,"intervals":"[left,right); final interval includes maximum",
                 "underflow":"x < reference minimum","overflow":"x > reference maximum",
                 "zero_heavy_rule":"zero proportion >= 0.90; zero is a separate category"},
      "provenance":metadata,"features":features}

def generate_spec(data_path, model_path, profile_path, output_path, smoothing=0.5,bins=10):
    if Path(output_path).exists(): raise FileExistsError(f"Refusing to overwrite: {output_path}")
    saved=__import__("joblib").load(model_path)
    df=pd.read_csv(data_path,low_memory=True)
    cols=list(saved["feature_columns"])
    x_train,x_val=reconstruct_training_rows(df,cols)
    checks=validate_reconstruction(x_train,saved,len(x_val))
    spec=build_spec(x_train,{"training_sample_sha256":sha256_file(Path(data_path)),
       "model_sha256":sha256_file(Path(model_path)),"profile_sha256":sha256_file(Path(profile_path)) if Path(profile_path).is_file() else None,
       "fit_rows":len(x_train),"validation_rows_excluded":len(x_val),"feature_columns":cols,
       "reference_rows_are_reconstructed_stage1_fit_rows":True},smoothing,bins)
    spec["reconstruction_validation"]=checks
    Path(output_path).parent.mkdir(parents=True,exist_ok=True)
    with open(output_path,"x",encoding="utf-8") as f: json.dump(spec,f,indent=2,allow_nan=False); f.write("\n")
    return spec

def calculate_psi(reference_frame, monitoring_frame, spec, smoothing=None):
    if list(reference_frame.columns)!=list(spec["features"]) or list(monitoring_frame.columns)!=list(spec["features"]):
        raise ValueError("Incompatible feature schema/order.")
    alpha=spec["smoothing"]["pseudocount_per_category"] if smoothing is None else float(smoothing)
    if alpha<0: raise ValueError("smoothing must be >= 0")
    reports={}
    for name, fs in spec["features"].items():
        vals=_finite(monitoring_frame[name])
        counts,valid,x=_counts(vals,fs)
        invalid=int(len(vals)-valid.sum())
        parse_fail=int((monitoring_frame[name].notna() & pd.to_numeric(monitoring_frame[name],errors="coerce").isna()).sum())
        n=int(valid.sum())
        quality={"rows":len(vals),"valid_count":n,"missing_count":int(pd.isna(monitoring_frame[name]).sum()),
          "positive_infinity_count":int(np.isposinf(vals).sum()),"negative_infinity_count":int(np.isneginf(vals).sum()),
          "parse_failure_count":parse_fail,"invalid_count":invalid}
        if n==0 or fs["strategy"]=="all_invalid":
            reports[name]={"status":"unscorable","psi":None,"bin_counts":counts,"quality":quality,
                           "message":"No valid numeric observations or reference has no valid observations."}
            continue
        if fs["strategy"]=="constant":
            novel=counts["novel_value"]/n
            reports[name]={"status":"scored_novel_value_rate","psi":None,"novel_value_count":counts["novel_value"],
                "novel_value_rate":novel,"bin_counts":counts,"quality":quality,
                "message":"Constant reference: monitor novel-value rate; ordinary PSI not defined."}
            continue
        ref=np.array([fs["reference_counts"][c] for c in fs["categories"]],dtype=float)
        cur=np.array([counts[c] for c in fs["categories"]],dtype=float)
        # Add the same pseudocount to every category in both distributions,
        # then normalize each distribution independently. With alpha=0, handle
        # zero-probability categories explicitly: 0-vs-0 contributes 0; a
        # category present in only one distribution yields infinite PSI.
        ref_total = float(ref.sum() + alpha * len(ref))
        cur_total = float(cur.sum() + alpha * len(cur))
        if ref_total <= 0 or cur_total <= 0:
            reports[name] = {"status": "unscorable", "psi": None,
                "bin_counts": counts, "quality": quality,
                "message": "No positive mass after smoothing."}
            continue
        p = (ref + alpha) / ref_total
        q = (cur + alpha) / cur_total
        both_zero = (p == 0) & (q == 0)
        one_zero = ((p == 0) & (q > 0)) | ((q == 0) & (p > 0))
        terms = np.zeros_like(p, dtype=float)
        valid_terms = ~(both_zero | one_zero)
        terms[valid_terms] = (p[valid_terms] - q[valid_terms]) * np.log(p[valid_terms] / q[valid_terms])
        terms[one_zero] = np.inf
        psi = float(np.sum(terms))
        reports[name]={"status":"scored","psi":psi,"bin_counts":counts,"reference_counts":fs["reference_counts"],
           "monitoring_proportions":{c:counts[c]/n for c in fs["categories"]},
           "reference_proportions":fs["reference_proportions"],"quality":quality,
           "underflow_count":counts.get("underflow",0),"overflow_count":counts.get("overflow",0),
           "smoothing":{"pseudocount_per_category":alpha,"categories":len(ref)}}
    return {"report_version":"1.0.0","created_at_utc":datetime.now(timezone.utc).isoformat(),
      "monitoring_rows":len(monitoring_frame),"features":reports,
      "interpretation":"PSI describes marginal distribution difference, not attack probability or model accuracy."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=DEFAULT_DATA); p.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    p.add_argument("--profile",type=Path,default=Path("reports/reference_profile_training_v1.json"))
    p.add_argument("--output",type=Path,default=DEFAULT_SPEC_PATH); p.add_argument("--smoothing",type=float,default=.5); p.add_argument("--bins",type=int,default=10)
    a=p.parse_args(); s=generate_spec(a.data,a.model,a.profile,a.output,a.smoothing,a.bins)
    print("Created",a.output,"features",len(s["features"]),"fit rows",s["provenance"]["fit_rows"])
DEFAULT_SPEC_PATH=Path("reports/psi_reference_training_v1.json")
if __name__=="__main__": main()
