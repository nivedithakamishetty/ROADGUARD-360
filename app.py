import streamlit as st

st.set_page_config(
    page_title="ROADGUARD 360",
    page_icon="traffic_light",
    layout="wide",
)

# Shared visual style for the final integrated dashboard.
st.markdown("""
<style>
:root {
  --navy: #0B1F33;
  --orange: #F97316;
  --red: #DC2626;
  --white: #FFFFFF;
}
[data-testid="stSidebar"] {
  background: #0B1F33;
}
[data-testid="stSidebar"] * { color: #FFFFFF; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  background: rgba(255,255,255,0.05);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 8px;
  margin-bottom: 6px;
  padding: 8px;
}
[data-testid="stMetric"] {
  background: #FFFFFF;
  border: 1px solid #E5E7EB;
  border-left: 4px solid #F97316;
  border-radius: 8px;
  padding: 14px;
}
.block-container { max-width: 1200px; padding-top: 2rem; }
h1, h2, h3 { color: #0B1F33; }
[data-testid="stAlert"] { border-radius: 8px; }
@media (max-width: 768px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  [data-testid="stMetric"] { margin-bottom: 8px; }
}
</style>
""", unsafe_allow_html=True)

home = st.Page("pages/home.py", title="Home", icon=":material/home:", default=True)
detection = st.Page("pages/detection.py", title="AI Road Detection", icon=":material/videocam:")
intelligence = st.Page("pages/intelligence.py", title="Road Danger Intelligence", icon=":material/shield:")
sos = st.Page("pages/sos.py", title="Crash Detection & SOS", icon=":material/emergency:")
hospitals = st.Page("pages/hospitals.py", title="Hospital Finder & Emergency Map", icon=":material/local_hospital:")
history = st.Page("pages/history.py", title="Incident History", icon=":material/history:")
about = st.Page("pages/about.py", title="About Project", icon=":material/info:")

navigation = st.navigation([
    home,
    detection,
    intelligence,
    sos,
    hospitals,
    history,
    about,
])

with st.sidebar:
    st.markdown("## ROADGUARD 360")
    st.caption("Predict the danger. Prevent the crash. Save the life.")

navigation.run()
