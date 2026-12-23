from pathlib import Path
import sys
import json
import hashlib
import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.drift_view import compare, demo, read_batch

st.set_page_config(page_title="Threat Desk | Drift monitor", layout="wide")
st.caption("THREAT DESK   /   OFFLINE ANALYSIS")
st.title("Feature drift monitor")
st.write("Compare a batch of extracted flows with the fixed training reference. PSI measures distribution changes. It cannot identify an attack or estimate accuracy.")
path = ROOT / "reports" / "psi_reference_training_v1.json"
if not path.is_file():
    st.warning("Missing reference. Restore reports/psi_reference_training_v1.json from your project backup.")
    st.stop()
raw = path.read_bytes()
spec = json.loads(raw)
digest = hashlib.sha256(raw).hexdigest()
if digest != "1c90c9693fd4c968699f6588f974d31049ef02b5d8b440dcbbfaa8ab7233cdb6":
    st.warning("This reference differs from the Stage 3 v2 reference. Verify its origin before comparing results.")
st.caption(f"Reference {digest[:12]} · {len(spec['features'])} features · smoothing {spec['smoothing']['pseudocount_per_category']}")
import altair as alt
import csv
from src.drift_ui import example, display_table, top_scores

mode = st.radio("Batch source", ["Synthetic baseline","Synthetic shift","Stress test","Upload CSV"], horizontal=True)
if mode == "Upload CSV":
    st.download_button("Download CSV header", pd.DataFrame(columns=list(spec["features"])).to_csv(index=False), "flow_header.csv")
    f = st.file_uploader("Feature-only CSV · up to 10 MiB and 10,000 rows", type=["csv"])
    if f is None:
        st.stop()
    try:
        frame = read_batch(f.getvalue(), spec)
    except (ValueError, csv.Error) as err:
        st.error(str(err))
        st.stop()
elif mode == "Stress test":
    frame = demo(spec)
    st.info("Original synthetic stress test using feature minima, 100 missing cells and novel values.")
else:
    frame = example(spec, mode == "Synthetic shift")
    st.caption("Illustration only. Each column approximates its reference histogram independently. Rows do not represent real traffic.")
    if mode == "Synthetic shift":
        st.info("The first five quantile features have 300 values set to their maximum. The first also has 100 missing values. Constant features have 5% novelty.")

summary, report = compare(frame,spec)
report.update(source=mode, reference_sha256=digest, smoothing=spec["smoothing"])
table = display_table(summary)
a,b,c,d = st.columns(4)
for col,label,num in zip((a,b,c,d),["Flows","PSI features","Invalid cells","Constants with novelty"],
                         [len(frame),summary.PSI.count(),summary.invalid.sum(),(table["Novelty (%)"]>0).sum()]):
    col.metric(label,f"{int(num):,}",border=True)

overview,quality,features = st.tabs(["Distribution shifts","Data quality","All features"])
with overview:
    top = top_scores(summary)
    if len(top):
        st.subheader("Largest PSI scores")
        chart = alt.Chart(top).mark_bar(color="#29afaa",cornerRadiusEnd=4).encode(
            x=alt.X("PSI:Q",title="Population Stability Index"),
            y=alt.Y("Feature:N",sort="-x",title=None,axis=alt.Axis(labelLimit=240)),
            tooltip=["Feature",alt.Tooltip("PSI:Q",format=".6f")]).properties(height=32*len(top))
        st.altair_chart(chart,width="stretch")
    else:
        st.info("No feature has a measurable PSI in this batch.")
    st.caption("Up to ten features ranked by distribution difference. No alert threshold is applied.")
    name=st.selectbox("Inspect feature",summary.feature.tolist())
    r=report["features"][name]
    q=r["quality"]
    if r["status"]=="scored_novel_value_rate":
        c1,c2,c3=st.columns(3)
        c1.metric("Novelty rate",f"{r['novel_value_rate']:.2%}")
        c2.metric("Novel observations",r["novel_value_count"])
        c3.metric("Matching observations",r["bin_counts"]["reference_value"])
        st.progress(float(r["novel_value_rate"]))
        st.caption(f"Training value {spec['features'][name]['constant_value']:g} · {q['valid_count']:,} valid observations. Constant features use novelty rate instead of PSI.")
    elif r["status"]=="scored":
        st.write(f"**PSI {r['psi']:.6f}** · {q['valid_count']:,} valid observations · {q['invalid_count']:,} invalid")
        cats=spec["features"][name]["categories"]
        records=[{"Bin":k.replace("_"," ").title(),"Source":label,"Share":r[key][k]} for k in cats
                 for label,key in (("Reference","reference_proportions"),("Batch","monitoring_proportions"))]
        bars=alt.Chart(pd.DataFrame(records)).mark_bar().encode(
            x=alt.X("Bin:N",sort=list(dict.fromkeys(t["Bin"] for t in records)),title=None),
            xOffset="Source:N",y=alt.Y("Share:Q",axis=alt.Axis(format=".0%")),
            color=alt.Color("Source:N",scale=alt.Scale(domain=["Reference","Batch"],range=["#729cf7","#29afaa"])),
            tooltip=["Bin","Source",alt.Tooltip("Share:Q",format=".2%")]).properties(height=235)
        st.altair_chart(bars,width="stretch")
        st.caption("Shares of valid values before smoothing, in reference bin order.")
    else:
        st.warning(r.get("message","Unavailable for this batch."))
    with st.expander("Technical details"):
        st.json({"edges":spec["features"][name]["edges"],"result":r})
with quality:
    st.subheader("Input quality")
    a,b,c=st.columns(3)
    a.metric("Missing cells",int(summary.missing.sum()))
    b.metric("Parse failures",int(summary.parse_errors.sum()))
    c.metric("Infinite values",int(summary.positive_inf.sum()+summary.negative_inf.sum()))
    issues=table.loc[summary.invalid>0,["Feature","Invalid cells","Missing","Parse errors","+Infinity","−Infinity"]]
    if issues.empty:
        st.success("No invalid cells detected.")
    else:
        st.dataframe(issues,hide_index=True,width="stretch")
    st.subheader("Constant features")
    st.dataframe(table.loc[table.Method=="Novelty",["Feature","Novelty (%)","Invalid cells"]],hide_index=True,width="stretch")
with features:
    query=st.text_input("Search feature names")
    method=st.selectbox("Method",["All","PSI","Novelty","Unavailable"])
    view=table[table.Feature.str.contains(query,case=False,regex=False)]
    if method!="All":
        view=view[view.Method==method]
    st.caption(f"{len(view)} of {len(table)} features · N/A indicates an unavailable or inapplicable measurement.")
    st.dataframe(view.round(6).astype(object).where(view.notna(),"N/A").astype(str),hide_index=True,width="stretch")
st.divider()
a,b=st.columns(2)
a.download_button("Download full JSON",json.dumps(report,indent=2,allow_nan=False),"drift_report.json","application/json")
b.download_button("Download all features as CSV",table.to_csv(index=False,na_rep="N/A"),"drift_features.csv","text/csv")
