import streamlit as st

st.title("About ROADGUARD 360")

st.subheader("The Road Safety Problem")
st.write(
    "Road users face changing dangers from traffic density, limited visibility, "
    "pedestrian exposure and delayed emergency response. Early awareness can support "
    "faster human review and safer decisions."
)

st.subheader("Our AI-Based Solution")
st.write(
    "ROADGUARD 360 combines video object detection, a transparent proximity heuristic, "
    "simulated incident workflows, free mapping and emergency response planning in one dashboard."
)

st.subheader("Four Main Technical Modules")
module_columns = st.columns(4)
module_columns[0].markdown("**1. AI Detection**\nYOLO and OpenCV detect road users in uploaded video.")
module_columns[1].markdown("**2. Danger Intelligence**\nBounding-box proximity contributes to a prototype risk estimate.")
module_columns[2].markdown("**3. Crash & SOS**\nSQLite stores clearly labelled simulated incidents and SOS actions.")
module_columns[3].markdown("**4. Response Map**\nOpenStreetMap, Overpass and OSRM support hospital and route assistance.")

st.subheader("Technologies Used")
st.write("Python, Streamlit, Ultralytics YOLO, OpenCV, SQLite, Pandas, OpenStreetMap, Overpass and OSRM.")

st.subheader("Expected Social Impact")
st.write(
    "The project can demonstrate how road-safety awareness tools may improve situational "
    "review, incident coordination and emergency planning. It does not replace validated "
    "traffic analytics or professional emergency services."
)

st.warning("Prototype notice: Crash, risk and SOS features are demonstrations and are not validated for real-world emergency decisions.")
