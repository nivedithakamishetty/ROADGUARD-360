import streamlit as st

from pages.shared import get_incidents, get_database_connection

st.title("Incident History")

incidents = get_incidents()

if incidents.empty:
    st.info("No saved incidents are available yet.")
else:
    display = incidents.copy()
    display["Demo Data"] = display["Demo Data"].apply(
        lambda value: "DEMO DATA" if value == 1 else "LIVE"
    )

    st.dataframe(display, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Update Incident Status")

    incident_id = st.selectbox("Incident", incidents["Incident ID"].tolist())
    status = st.selectbox("Status", ["Pending", "Responding", "Resolved"])

    if st.button("Update Status", type="primary"):
        connection = get_database_connection()
        connection.execute(
            "UPDATE incidents SET status = ? WHERE incident_id = ?",
            (status, incident_id),
        )
        connection.commit()
        connection.close()
        st.success(f"{incident_id} updated to {status}.")
        st.rerun()
