import streamlit as st

from pages.shared import get_incidents

st.title("ROADGUARD 360")
st.subheader("Predict the danger. Prevent the crash. Save the life.")

incidents = get_incidents()
total_incidents = len(incidents)
pending_incidents = len(incidents[incidents["Status"] == "Pending"]) if total_incidents else 0
resolved_incidents = len(incidents[incidents["Status"] == "Resolved"]) if total_incidents else 0

detected_objects = st.session_state.get("total_detections", 0)
risk_score = st.session_state.get("risk_score", None)
tracked_vehicle_count = st.session_state.get("tracked_vehicle_count", 0)
overspeed_count = st.session_state.get("overspeed_vehicle_count", 0)

metric_columns = st.columns(4)
metric_columns[0].metric("Detections across frames", detected_objects)
metric_columns[1].metric("Simulated Incidents", total_incidents)
metric_columns[2].metric("Pending", pending_incidents)
metric_columns[3].metric("Resolved", resolved_incidents)

tracking_columns = st.columns(3)
tracking_columns[0].metric("Distinct vehicle tracking IDs observed", tracked_vehicle_count)
tracking_columns[1].metric("Overspeed Alerts", overspeed_count)
tracking_columns[2].metric(
    "Configured Limit",
    f"{st.session_state.get('configured_speed_limit', 50)} km/h",
)

st.divider()

latest_column, risk_column = st.columns(2)

with latest_column:
    st.subheader("Latest Incident")
    if total_incidents:
        latest = incidents.iloc[0]
        st.write(f"**Incident:** {latest['Incident ID']}")
        st.write(f"**Severity:** {latest['Severity']}")
        st.write(f"**Status:** {latest['Status']}")
        st.write(
            f"**Location:** {latest['Latitude']:.4f}, {latest['Longitude']:.4f}"
        )
        st.caption("DEMO DATA - Simulated incident record")
    else:
        st.info("No incidents have been generated yet.")

with risk_column:
    st.subheader("Latest Prototype Risk")
    if risk_score is None:
        st.info("Run AI Road Detection to calculate a prototype risk estimate.")
    else:
        level = st.session_state.get("risk_level", "LOW")
        st.metric("Risk Score", f"{risk_score} / 100")
        st.caption(f"Risk level: {level}. This is not a validated crash prediction.")

st.divider()
st.subheader("Navigate the Modules")
nav_columns = st.columns(3)
nav_columns[0].page_link("pages/detection.py", label="AI Road Detection", icon=":material/videocam:")
nav_columns[1].page_link("pages/intelligence.py", label="Road Danger Intelligence", icon=":material/shield:")
nav_columns[2].page_link("pages/sos.py", label="Crash Detection & SOS", icon=":material/emergency:")
nav_columns[0].page_link("pages/hospitals.py", label="Hospital Finder", icon=":material/local_hospital:")
nav_columns[1].page_link("pages/history.py", label="Incident History", icon=":material/history:")
nav_columns[2].page_link("pages/about.py", label="About Project", icon=":material/info:")
