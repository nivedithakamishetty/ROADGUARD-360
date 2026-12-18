from datetime import datetime
import uuid

import streamlit as st

from pages.shared import (
    create_sos_alert,
    get_database_connection,
    get_incidents,
    get_latest_sos_alert,
    valid_coordinates,
)

st.title("Crash Detection & SOS")
st.warning("DEMO ONLY – No emergency services have been contacted.")
st.caption("Create and review simulated incidents. This workflow does not dispatch help.")

latitude_column, longitude_column = st.columns(2)
latitude = latitude_column.number_input(
    "Incident latitude",
    min_value=-90.0,
    max_value=90.0,
    value=None,
    step=0.0001,
    format="%.5f",
    placeholder="Enter latitude",
)
longitude = longitude_column.number_input(
    "Incident longitude",
    min_value=-180.0,
    max_value=180.0,
    value=None,
    step=0.0001,
    format="%.5f",
    placeholder="Enter longitude",
)

coordinates_valid = valid_coordinates(latitude, longitude)
if coordinates_valid:
    st.write(f"Incident coordinates: **{latitude:.5f}, {longitude:.5f}**")
    st.map({"lat": [latitude], "lon": [longitude]}, zoom=12)
else:
    st.info("Enter the incident's coordinates. The app does not guess your location.")

severity = st.selectbox("Severity", ["Low", "Medium", "High"])

if st.button("Simulate Crash", type="primary"):
    if not coordinates_valid:
        st.warning("Enter valid incident latitude and longitude before simulating a crash.")
    else:
        incident_id = "RG360-" + uuid.uuid4().hex.upper()
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

        connection = get_database_connection()
        try:
            connection.execute("""
                INSERT INTO incidents (
                    incident_id, timestamp, incident_type, severity,
                    latitude, longitude, status, demo_data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                incident_id, timestamp, "Possible pedestrian-vehicle conflict",
                severity, latitude, longitude, "Pending", 1
            ))
            connection.commit()
        finally:
            connection.close()

        st.session_state["latest_incident_id"] = incident_id
        st.success(f"DEMO incident created: {incident_id} | {timestamp}")

incidents = get_incidents()
demo_incidents = incidents[incidents["Demo Data"] == 1] if not incidents.empty else incidents
if not demo_incidents.empty:
    has_valid_location = demo_incidents.apply(
        lambda incident: valid_coordinates(
            incident["Latitude"], incident["Longitude"]
        ),
        axis=1,
    )
    demo_incidents = demo_incidents[has_valid_location]

st.subheader("Generate a Simulation SOS")
confirmed = st.checkbox("I confirm this SOS alert is for simulation only")

if demo_incidents.empty:
    st.info("Create a simulated crash with valid coordinates before generating an SOS alert.")
else:
    incident_ids = demo_incidents["Incident ID"].tolist()
    default_incident_id = st.session_state.get("latest_incident_id")
    if default_incident_id not in incident_ids:
        default_incident_id = incident_ids[0]
    incident_id = st.selectbox(
        "Incident linked to this SOS",
        incident_ids,
        index=incident_ids.index(default_incident_id),
    )

    if st.button("Generate SOS Alert"):
        if not confirmed:
            st.warning("Confirm that this SOS alert is a simulation before generating it.")
        else:
            alert = create_sos_alert(incident_id)

latest_alert = get_latest_sos_alert()
if latest_alert:
    st.divider()
    st.subheader("Latest Simulated SOS Alert")
    st.write(
        f"**Incident ID:** {latest_alert['Incident ID']}  \n"
        f"**Incident timestamp:** {latest_alert['Timestamp']}  \n"
        f"**Coordinates:** {latest_alert['Latitude']:.5f}, "
        f"{latest_alert['Longitude']:.5f}  \n"
        f"**Severity:** {latest_alert['Severity']}  \n"
        f"**Alert generated:** {latest_alert['Created At']}"
    )
    st.warning("DEMO ONLY – No emergency services have been contacted.")

if not incidents.empty:
    st.divider()
    counts = incidents["Status"].value_counts()
    metric_columns = st.columns(3)
    metric_columns[0].metric("Total Incidents", len(incidents))
    metric_columns[1].metric("Pending", int(counts.get("Pending", 0)))
    metric_columns[2].metric("Resolved", int(counts.get("Resolved", 0)))
