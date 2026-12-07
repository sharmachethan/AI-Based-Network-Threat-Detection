"""Local analyst workflow for correlated attack predictions."""

import json

import pandas as pd
import streamlit as st

from src.database import get_incident, list_incidents, update_incident

st.set_page_config(page_title="Incident desk", page_icon="🛡️", layout="wide")
st.title("Incident desk")
st.caption("Attack flows group only when a prediction includes an explicit correlation key. "
           "A shared key is an investigation hint, not proof of a common attacker.")

status_filter = st.selectbox("Status", ["All", "open", "investigating", "resolved", "false_positive"])
rows = list_incidents(200, None if status_filter == "All" else status_filter)

left, middle, right = st.columns(3)
left.metric("Visible incidents", len(rows))
middle.metric("Open", sum(row["status"] == "open" for row in rows))
right.metric("High severity", sum(row["severity"] == "high" for row in rows))

if not rows:
    st.info("No matching incidents. Predict an attack with a correlation_key to create one.")
else:
    st.dataframe(pd.DataFrame(rows)[["id", "correlation_key", "status", "severity",
                                 "alert_count", "last_seen"]],
                 use_container_width=True, hide_index=True)
    selected_id = st.selectbox("Inspect incident", [row["id"] for row in rows],
                               format_func=lambda value: f"Incident #{value}")
    incident = get_incident(selected_id)
    if incident:
        st.subheader(f"Incident #{selected_id}")
        st.write(f"**Key:** {incident['correlation_key']} · **First seen:** "
                 f"{incident['first_seen']} · **Last seen:** {incident['last_seen']}")
        st.write("**Linked alerts**")
        if incident["alerts"]:
            st.dataframe(pd.DataFrame(incident["alerts"])[["id", "flow_id",
                        "attack_probability", "risk_level", "created_at"]],
                         use_container_width=True, hide_index=True)
            for alert in incident["alerts"]:
                with st.expander(f"Flow {alert['flow_id']} · record {alert['id']}"):
                    try:
                        explanation = json.loads(alert["explanation"])
                        st.write(explanation.get("summary", "No explanation"))
                        st.dataframe(explanation.get("top_features", []), hide_index=True)
                    except (ValueError, TypeError):
                        st.write(alert["explanation"] or "No explanation")

        st.write("**Recorded security alerts**")
        if incident.get("security_events"):
            st.dataframe(pd.DataFrame(incident["security_events"])[
                ["event_at", "src_ip", "dest_ip", "protocol", "signature",
                 "severity"]], use_container_width=True, hide_index=True)
        else:
            st.caption("No recorded Suricata alerts linked to this incident.")

        with st.form(f"incident-update-{selected_id}"):
            status = st.selectbox("Set status", ["open", "investigating", "resolved",
                                                 "false_positive"],
                                  index=["open", "investigating", "resolved",
                                         "false_positive"].index(incident["status"]))
            note = st.text_area("Analyst note", value=incident["analyst_note"],
                                max_chars=2000)
            if st.form_submit_button("Save investigation"):
                update_incident(selected_id, status, note)
                st.rerun()
        st.subheader("Audit trail")
        st.dataframe(pd.DataFrame(incident["audit"]),
                     use_container_width=True, hide_index=True)

st.caption("Local demonstration workflow; authentication and multi-user controls "
           "are required before network deployment.")
