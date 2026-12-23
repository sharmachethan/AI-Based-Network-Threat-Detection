from pathlib import Path
import sys
import json
import csv
import pandas as pd
import streamlit as st
import altair as alt

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from src.drift_history_view import request,save_csv,groups,table,comparison

st.set_page_config(page_title="Threat Desk | Drift History",layout="wide")
st.caption("THREAT DESK  /  LOCAL MONITORING")
st.title("Drift History")
st.write("Review saved batch summaries from the local API. Run order reflects upload time. A high PSI alone cannot identify an attack.")
illustration = st.radio("History source", ["Saved runs", "Illustration"], horizontal=True) == "Illustration"
if illustration:
    from src.drift_history_view import illustrations
    st.info("Synthetic examples only. 1 = baseline, 2 = shift, 3 = stress. No API calls or database writes. Times reflect example generation.")
    try:
        rows = illustrations((ROOT/"reports/psi_reference_training_v1.json").read_bytes())
    except (OSError, ValueError, KeyError) as e:
        st.error(f"Check your local reference file. {e}")
        st.stop()
else:
    st.caption("CSV uploads may include synthetic data. Run 1 from the setup check is a stress test if you used the supplied verification script.")
    with st.expander("Score and save a CSV"):
        st.write("Only a summary is stored. The database retains 500 runs and removes the oldest when full. Each click creates a separate run.")
        f=st.file_uploader("Feature-only CSV · 10 MiB and 10,000 rows maximum",type=["csv"])
        if st.button("Save batch summary",disabled=f is None):
            try:
                spec=json.loads((ROOT/"reports/psi_reference_training_v1.json").read_bytes())
                run=save_csv(f.getvalue(),spec)
                st.success(f"Saved run {run}")
            except (ValueError,OSError,KeyError,csv.Error) as e:
                st.error(f"Could not confirm the save. Refresh before retrying. {e}")
    st.button("Refresh history")
    try:
        rows=request("/history?limit=100")
    except (ValueError,OSError) as e:
        st.warning(f"History unavailable. Start FastAPI at 127.0.0.1:8000 and refresh. {e}")
        st.stop()
if not rows:
    st.info("No saved runs yet. Use Score and save a CSV above.")
    st.stop()
sets=groups(rows)
keys=sorted(sets,key=lambda k:sets[k][-1]["id"],reverse=True)
key=st.selectbox("Example group" if illustration else "Comparable runs · latest 100 summaries",keys,
    format_func=lambda k:f"{k[2]:,} flows · {k[3]} PSI features · smoothing {k[1]} · reference {k[0][:12]}")
batch=sets[key]
df=table(batch)
latest=batch[-1]
a,b,c,d=st.columns(4)
for col,label,value in zip((a,b,c,d),["Runs in group","Latest run","Latest maximum PSI","Latest invalid cells"],
    [len(batch),latest["id"],"N/A" if latest["max_psi"] is None else f"{latest['max_psi']:.6f}",latest["invalid_cells"]]):
    col.metric(label,value,border=True)
st.subheader("Batch trend")
measure=st.radio("Measure",["Maximum PSI","Invalid cells","Novel constants"],horizontal=True)
if len(batch)==1:
    st.info("One run in this group. Save a second comparable batch to see the trend and comparison.")
elif df[measure].notna().any():
    plot=alt.Chart(df).mark_line(point=True,color="#23afa5").encode(
        x=alt.X("Run:O",sort=df.Run.tolist()),y=alt.Y(measure+":Q",scale=alt.Scale(zero=True)),
        tooltip=["Run:O","Recorded (IST):N","Top feature:N",measure+":Q"])
    st.altair_chart(plot.properties(height=260),width="stretch")
else:
    st.info("No valid values for this measure.")
st.caption("Each point is one batch summary. The feature with maximum PSI can differ between runs.")
if len(batch)>1:
    st.subheader("Compare two runs")
    by_id={r["id"]:r for r in batch}
    ids=list(reversed(by_id))
    a,b=st.columns(2)
    first=a.selectbox("Run A",ids,index=1)
    second=b.selectbox("Run B",[i for i in ids if i!=first])
    left,right=by_id[first],by_id[second]
    st.dataframe(comparison(left,right).round(6),hide_index=True,width="stretch")
    st.caption(f"Top feature in A: {left['top_feature'] or 'N/A'} · in B: {right['top_feature'] or 'N/A'}")
st.subheader("Batch summaries")
st.dataframe(df.iloc[::-1],hide_index=True,width="stretch")
st.download_button("Download selected group",pd.DataFrame(batch).to_csv(index=False),"synthetic_examples.csv" if illustration else "drift_history.csv","text/csv")
