"""Upload a small CSV of already extracted CIC flow features to the local API."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Batch import", page_icon="📥", layout="wide")
st.title("Batch import")
st.caption("Upload up to 1,000 flow records (2 MiB). Each row needs flow_id and every "
           "trained model feature; correlation_key is optional. Raw packet captures "
           "and Suricata logs are not compatible CSV inputs.")

uploaded = st.file_uploader("Select a UTF-8 flow feature CSV", type=["csv"])
if uploaded is not None:
    content = uploaded.getvalue()
    st.write(f"Selected **{uploaded.name}** ({len(content):,} bytes)")
    if len(content) > 2 * 1024 * 1024:
        st.error("File exceeds the 2 MiB import limit. Split it into smaller batches.")
    elif st.button("Analyze and store flows", type="primary"):
        req = Request("http://127.0.0.1:8000/predict/batch", data=content,
                      headers={"Content-Type": "text/csv"}, method="POST")
        try:
            with urlopen(req, timeout=120) as response:
                result = json.load(response)
        except HTTPError as exc:
            try:
                st.error(f"Import rejected ({exc.code}): {json.load(exc).get('detail')}")
            except (ValueError, OSError):
                st.error(f"Import rejected ({exc.code}).")
        except URLError:
            st.error("Cannot reach the API on 127.0.0.1:8000. Start Uvicorn first.")
        else:
            st.success(f"Saved {result['saved']} of {result['rows']} rows; "
                       f"{result['failed']} failed.")
            st.dataframe(pd.DataFrame(result["results"]), use_container_width=True,
                         hide_index=True)
            st.download_button("Download import results (JSON)",
                               json.dumps(result, indent=2).encode("utf-8"),
                               file_name="batch_import_results.json",
                               mime="application/json")

st.info("Each valid row is saved independently. Re-uploading the same CSV creates "
        "another set of prediction records; review results before retrying.")
