import streamlit as st

st.title("Road Danger Intelligence")
st.caption("Transparent prototype proximity and risk analysis")

risk_score = st.session_state.get("risk_score")
close_frames = st.session_state.get("close_proximity_frames", 0)
overlap_frames = st.session_state.get("overlap_frames", 0)
two_wheeler_frames = st.session_state.get("two_wheeler_person_frames", 0)

if risk_score is None:
    st.info("Run AI Road Detection first. The page will retain the latest result for this session.")
else:
    risk_level = st.session_state.get("risk_level", "LOW")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Prototype Risk Score", f"{risk_score} / 100")
    metric_columns[1].metric("Close-proximity Frames", close_frames)
    metric_columns[2].metric("Overlapping-box Frames", overlap_frames)

    if risk_level == "HIGH":
        st.error(f"HIGH RISK - Prototype score: {risk_score}/100")
    elif risk_level == "MEDIUM":
        st.warning(f"MEDIUM RISK - Prototype score: {risk_score}/100")
    else:
        st.success(f"LOW RISK - Prototype score: {risk_score}/100")

st.subheader("Risk Heuristic")
st.write("- Person/vehicle frames: 10% weight")
st.write("- Close proximity: 35% weight")
st.write("- Overlapping boxes: 55% weight")
st.write("- Close two-wheeler/person frames: 20% weight")
st.caption("Close is below 0.15 normalized frame-diagonal distance; medium is below 0.25.")
st.caption("This is not a validated crash prediction or proof that a collision occurred.")
