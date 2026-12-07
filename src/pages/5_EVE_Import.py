"""Local upload of a small excerpt from a recorded Suricata eve.json log."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Recorded alert import", page_icon="📡", layout="wide")
st.title("Recorded security alerts")
st.caption("Import a recorded Suricata EVE JSON-lines excerpt. Only alert events "
           "are stored; other event types are skipped. These alerts are signature "
           "evidence and are not fed to the CIC flow classifier.")

uploaded = st.file_uploader("Select a small eve.json excerpt", type=["json", "jsonl", "ndjson"])
if uploaded is not None:
    content = uploaded.getvalue()
    st.write(f"Selected **{uploaded.name}** ({len(content):,} bytes)")
    if len(content) > 2 * 1024 * 1024:
        st.error("File exceeds 2 MiB. Create a smaller excerpt of up to 2,000 lines.")
    elif st.button("Import recorded alerts", type="primary"):
        request = Request("http://127.0.0.1:8000/events/ingest", data=content,
                          headers={"Content-Type": "application/x-ndjson"}, method="POST")
        try:
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
        except HTTPError as exc:
            try:
                st.error(f"Import rejected ({exc.code}): {json.load(exc).get('detail')}")
            except (ValueError, OSError):
                st.error(f"Import rejected ({exc.code}).")
        except URLError:
            st.error("Cannot reach the local API. Start Uvicorn on 127.0.0.1:8000.")
        else:
            st.success(f"Saved {result['saved']} new alerts; "
                       f"{result['duplicates']} duplicates, {result['skipped']} skipped, "
                       f"{result['failed']} failed.")
            if result["results"]:
                st.dataframe(pd.DataFrame(result["results"]),
                             use_container_width=True, hide_index=True)
            st.download_button("Download import result", json.dumps(result, indent=2),
                               file_name="eve_import_result.json", mime="application/json")

st.info("Uploaded logs may contain network addresses. The local database stores "
        "normalized alert metadata and source-IP incident links, not packet payloads.")
