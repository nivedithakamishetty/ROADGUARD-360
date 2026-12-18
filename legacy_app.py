
import streamlit as st
import cv2
import tempfile
import os
import subprocess
import sqlite3
import uuid
import requests
import time
import math
from datetime import datetime
from collections import Counter
from ultralytics import YOLO
import imageio_ffmpeg
from pages.video_processing import (
    DEFAULT_FRAME_STRIDE,
    INFERENCE_IMAGE_SIZE,
    MAX_INFERENCE_WIDTH,
    estimate_remaining_seconds,
    format_duration,
    resized_dimensions,
    should_process_frame,
)
from pages.hospital_search import (
    HospitalSearchUnavailable,
    find_hospitals as request_hospital_search,
)
from pages.shared import valid_coordinates

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="ROADGUARD 360",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 ROADGUARD 360")
st.subheader("AI-Powered Road Safety Intelligence")

st.write(
    "Upload a road video to detect pedestrians, "
    "cars, motorcycles and other road users."
)

# -----------------------------
# LOAD AI MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


# -----------------------------
# MODULE 2: DANGER HELPERS
# -----------------------------
def get_box_center(box):
    """Return the centre of an xyxy bounding box."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def boxes_overlap(box_a, box_b):
    """Check whether two bounding boxes overlap."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    overlap_width = min(ax2, bx2) - max(ax1, bx1)
    overlap_height = min(ay2, by2) - max(ay1, by1)

    return overlap_width > 0 and overlap_height > 0


def get_normalized_distance(box_a, box_b, frame_width, frame_height):
    """Return centre distance normalized by the frame diagonal."""
    center_a = get_box_center(box_a)
    center_b = get_box_center(box_b)

    dx = center_a[0] - center_b[0]
    dy = center_a[1] - center_b[1]

    frame_diagonal = (frame_width ** 2 + frame_height ** 2) ** 0.5
    if frame_diagonal == 0:
        return 1.0

    return ((dx ** 2 + dy ** 2) ** 0.5) / frame_diagonal

# -----------------------------
# VIDEO UPLOAD
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload a road video",
    type=["mp4", "avi", "mov"]
)

# -----------------------------
# PROCESS VIDEO
# -----------------------------
if uploaded_file is not None:

    st.video(uploaded_file)
    frame_stride = st.selectbox(
        "Analyze every Nth frame",
        options=[1, 3, 5, 10],
        index=[1, 3, 5, 10].index(DEFAULT_FRAME_STRIDE),
        format_func=lambda stride: f"Every {stride} frame{'s' if stride != 1 else ''}",
    )
    st.caption(
        f"Offline analysis samples one frame every {frame_stride} frames from the "
        "first 20 seconds of the uploaded recording. This is not real-time; only "
        "sampled frames receive detections. The annotated output contains sampled "
        "frames at an adjusted playback rate to preserve clip duration."
    )

    if st.button("Start AI Detection"):
        processing_start_time = time.perf_counter()
        model = load_model()

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_video:
            temp_video.write(uploaded_file.getbuffer())
            input_path = temp_video.name

        output_path = None
        cap = cv2.VideoCapture(input_path)

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 20

        source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if source_width <= 1 or source_height <= 1:
            st.error("Unable to read this video.")
            cap.release()
            os.remove(input_path)
            st.stop()

        width, height = resized_dimensions(
            source_width,
            source_height,
            MAX_INFERENCE_WIDTH,
        )

        # Limit processing to 20 seconds for the demo
        if not math.isfinite(fps) or fps <= 0:
            fps = 20
        if total_frames <= 0:
            max_frames = int(fps * 20)
        else:
            max_frames = min(total_frames, int(fps * 20))
        max_frames = max(1, max_frames)

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as output_video:
            output_path = output_video.name

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps / frame_stride,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            os.remove(input_path)
            os.remove(output_path)
            st.error("Could not create output video.")
            st.stop()

        object_counts = Counter()
        frames_with_people_and_vehicles = 0

        close_proximity_frames = 0
        medium_proximity_frames = 0
        overlap_frames = 0
        two_wheeler_person_frames = 0

        progress = st.progress(0)

        frame_number = 0
        source_frame_number = 0
        loop_start_time = time.perf_counter()

        while source_frame_number < max_frames:

            source_frame_number += 1
            if not should_process_frame(source_frame_number, frame_stride):
                if not cap.grab():
                    source_frame_number -= 1
                    break
                continue

            success, frame = cap.read()
            if not success:
                source_frame_number -= 1
                break

            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(
                    frame,
                    (width, height),
                    interpolation=cv2.INTER_AREA,
                )

            # AI object detection
            results = model.predict(
                frame,
                conf=0.35,
                imgsz=INFERENCE_IMAGE_SIZE,
                verbose=False
            )

            result = results[0]

            annotated_frame = result.plot()

            detected_classes = []
            person_boxes = []
            vehicle_boxes = []
            two_wheeler_boxes = []

            if result.boxes is not None:
                for box, class_id in zip(
                    result.boxes.xyxy.tolist(),
                    result.boxes.cls.tolist()
                ):
                    class_name = model.names[int(class_id)]

                    detected_classes.append(class_name)
                    object_counts[class_name] += 1

                    if class_name == "person":
                        person_boxes.append(box)

                    if class_name in {"car", "bus", "truck", "motorcycle", "bicycle"}:
                        vehicle_boxes.append(box)

                    if class_name in {"motorcycle", "bicycle"}:
                        two_wheeler_boxes.append(box)

            # Flag co-occurrence for human review.
            # This does NOT confirm a collision or traffic movement.
            has_person = len(person_boxes) > 0
            has_vehicle = len(vehicle_boxes) > 0

            if has_person and has_vehicle:
                frames_with_people_and_vehicles += 1

            # Compare every pedestrian with every detected vehicle.
            close_pair_found = False
            medium_pair_found = False
            overlap_pair_found = False

            for person_box in person_boxes:
                for vehicle_box in vehicle_boxes:
                    normalized_distance = get_normalized_distance(
                        person_box,
                        vehicle_box,
                        width,
                        height
                    )

                    if boxes_overlap(person_box, vehicle_box):
                        overlap_pair_found = True
                        close_pair_found = True
                    elif normalized_distance < 0.15:
                        close_pair_found = True
                    elif normalized_distance < 0.25:
                        medium_pair_found = True

            if close_pair_found:
                close_proximity_frames += 1

            if medium_pair_found:
                medium_proximity_frames += 1

            if overlap_pair_found:
                overlap_frames += 1

            # Alert when a detected pedestrian and two-wheeler are close.
            for person_box in person_boxes:
                for two_wheeler_box in two_wheeler_boxes:
                    normalized_distance = get_normalized_distance(
                        person_box,
                        two_wheeler_box,
                        width,
                        height
                    )

                    if (
                        boxes_overlap(person_box, two_wheeler_box)
                        or normalized_distance < 0.20
                    ):
                        two_wheeler_person_frames += 1
                        break
                else:
                    continue
                break

            writer.write(annotated_frame)

            frame_number += 1

            elapsed = time.perf_counter() - loop_start_time
            remaining = estimate_remaining_seconds(
                elapsed,
                source_frame_number,
                max_frames,
            )
            if remaining is None or frame_number < 2:
                progress_text = (
                    f"Read {source_frame_number}/{max_frames} source frames; "
                    f"processed {frame_number} sampled frames. Estimating remaining time..."
                )
            else:
                progress_text = (
                    f"Read {source_frame_number}/{max_frames} source frames; "
                    f"processed {frame_number} sampled frames. Estimated remaining: "
                    f"{format_duration(remaining)}."
                )
            progress.progress(
                min(source_frame_number / max_frames * 0.9, 0.9),
                text=progress_text,
            )

        progress.progress(0.9, text="Preparing the sampled annotated video...")
        cap.release()
        writer.release()

        # Convert to browser-compatible H264 video.
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as browser_video:
            browser_output_path = browser_video.name

        ffmpeg_executable = imageio_ffmpeg.get_ffmpeg_exe()

        conversion = subprocess.run(
            [
                ffmpeg_executable,
                "-y",
                "-i", output_path,
                "-an",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-preset", "ultrafast",
                "-movflags", "+faststart",
                browser_output_path
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True
        )

        if conversion.returncode == 0:
            os.remove(output_path)
            output_path = browser_output_path
        else:
            os.remove(browser_output_path)
            st.error("Could not prepare the annotated video for browser playback.")

        progress.progress(1.0, text="Video processing complete.")
        processing_seconds = time.perf_counter() - processing_start_time

        # -----------------------------
        # DISPLAY RESULTS
        # -----------------------------
        st.success("AI detection completed!")
        st.caption(
            f"Sampled offline analysis: {frame_number} of {source_frame_number} source "
            f"frames were processed. The annotated output contains these sampled frames only."
        )

        st.subheader("Detection Results")

        total_detections = sum(object_counts.values())

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total detections", total_detections)
        col2.metric("Sampled frames processed", frame_number)
        col3.metric(
            "Person + vehicle frames",
            frames_with_people_and_vehicles
        )
        col4.metric("Total processing time", f"{processing_seconds:.1f} s")

        st.subheader("Road User Classification")

        category_columns = st.columns(6)
        category_columns[0].metric("Pedestrians", object_counts["person"])
        category_columns[1].metric("Motorcycles", object_counts["motorcycle"])
        category_columns[2].metric("Bicycles", object_counts["bicycle"])
        category_columns[3].metric("Cars", object_counts["car"])
        category_columns[4].metric("Buses", object_counts["bus"])
        category_columns[5].metric("Trucks", object_counts["truck"])

        st.subheader("Detected Road Users")

        if object_counts:
            st.bar_chart(
                dict(object_counts),
                horizontal=True
            )

            st.dataframe(
                {
                    "Object": list(object_counts.keys()),
                    "Detections": list(object_counts.values())
                },
                width="stretch"
            )
        else:
            st.warning("No supported road users detected.")

        st.subheader("AI Annotated Video")

        with open(output_path, "rb") as video:
            video_bytes = video.read()

        st.video(video_bytes)

        st.divider()

        # -----------------------------
        # MODULE 2: ROAD DANGER INTELLIGENCE
        # -----------------------------
        st.subheader("Road Danger Intelligence")
        st.caption("Prototype risk estimate - not a validated crash prediction system")

        if frame_number > 0:
            # Transparent weighted heuristic:
            # person/vehicle co-occurrence 10%, close proximity 35%,
            # overlapping boxes 55%, and close two-wheelers 20%.
            risk_score = round(min(100, (
                (frames_with_people_and_vehicles / frame_number) * 10
                + (close_proximity_frames / frame_number) * 35
                + (overlap_frames / frame_number) * 55
                + (two_wheeler_person_frames / frame_number) * 20
            )))
        else:
            risk_score = 0

        if risk_score >= 60:
            risk_level = "HIGH"
            risk_color = "inverse"
        elif risk_score >= 30:
            risk_level = "MEDIUM"
            risk_color = "off"
        else:
            risk_level = "LOW"
            risk_color = "normal"

        risk_column, close_column, overlap_column = st.columns(3)
        risk_column.metric("Prototype Risk Score", f"{risk_score} / 100")
        close_column.metric("Close-proximity frames", close_proximity_frames)
        overlap_column.metric("Overlapping-box frames", overlap_frames)

        if risk_level == "HIGH":
            st.error(f"HIGH RISK - Prototype score: {risk_score}/100")
        elif risk_level == "MEDIUM":
            st.warning(f"MEDIUM RISK - Prototype score: {risk_score}/100")
        else:
            st.success(f"LOW RISK - Prototype score: {risk_score}/100")

        alert_messages = []

        if close_proximity_frames > 0:
            alert_messages.append("Pedestrian detected near moving traffic")

        if overlap_frames > 0:
            alert_messages.append("Possible pedestrian–vehicle conflict")

        if two_wheeler_person_frames > 0:
            alert_messages.append("Two-wheeler detected near pedestrian")

        if alert_messages:
            st.subheader("Prototype Alerts")
            for alert in alert_messages:
                st.warning(alert)
        else:
            st.info("No close pedestrian–vehicle situations were detected.")

        st.caption(
            "Risk heuristic: frame co-occurrence contributes 10%, close proximity "
            "contributes 35%, overlapping boxes contribute 55%, and close two-wheelers "
            "contribute 20%. Scores are capped at 100. This estimate is not a collision prediction."
        )

        st.caption(
            "Distance is normalized by frame diagonal. A close pair is below 0.15, "
            "a medium pair is below 0.25, and overlapping boxes are treated as high risk."
        )

        st.caption(
            "Prototype note: Detection counts are frame-level "
            "observations, not unique vehicle counts. "
            "Co-occurrence is not proof of collision risk."
        )

        os.remove(input_path)
        os.remove(output_path)

else:
    st.info("Please upload a road video to begin.")


# -----------------------------
# MODULE 3: CRASH & EMERGENCY SOS
# -----------------------------
DATABASE_PATH = os.path.join(os.path.dirname(__file__), "roadguard360.db")


def get_database_connection():
    """Open a SQLite connection and create the incident table if needed."""
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            incident_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            incident_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            latitude REAL,
            longitude REAL,
            status TEXT NOT NULL,
            demo_data INTEGER NOT NULL
        )
    """)
    connection.commit()

    # Add Module 4 fields to databases created by earlier versions.
    existing_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(incidents)").fetchall()
    }

    if "selected_hospital" not in existing_columns:
        connection.execute("ALTER TABLE incidents ADD COLUMN selected_hospital TEXT")

    if "route_distance_meters" not in existing_columns:
        connection.execute("ALTER TABLE incidents ADD COLUMN route_distance_meters REAL")

    if "route_duration_seconds" not in existing_columns:
        connection.execute("ALTER TABLE incidents ADD COLUMN route_duration_seconds REAL")

    connection.commit()
    return connection


def create_demo_incident(latitude, longitude, severity):
    """Create one simulated incident and save it locally."""
    incident_id = "RG360-" + uuid.uuid4().hex[:8].upper()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    connection = get_database_connection()
    connection.execute("""
        INSERT INTO incidents (
            incident_id, timestamp, incident_type, severity,
            latitude, longitude, status, demo_data
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        incident_id,
        timestamp,
        "Possible pedestrian–vehicle conflict",
        severity,
        latitude,
        longitude,
        "Pending",
        1
    ))
    connection.commit()
    connection.close()

    return incident_id, timestamp


def get_incidents():
    """Read saved incidents from SQLite."""
    connection = get_database_connection()
    rows = connection.execute("""
        SELECT incident_id, timestamp, incident_type, severity,
               latitude, longitude, status, demo_data,
               selected_hospital, route_distance_meters, route_duration_seconds
        FROM incidents
        ORDER BY timestamp DESC
    """).fetchall()
    connection.close()

    if not rows:
        return []

    import pandas as pd

    return pd.DataFrame(
        rows,
        columns=[
            "Incident ID", "Timestamp", "Incident Type", "Severity",
            "Latitude", "Longitude", "Status", "Demo Data",
            "Selected Hospital", "Route Distance (m)", "Route Duration (s)"
        ]
    )


def update_incident_status(incident_id, new_status):
    """Update the response status of an incident."""
    connection = get_database_connection()
    connection.execute(
        "UPDATE incidents SET status = ? WHERE incident_id = ?",
        (new_status, incident_id)
    )
    connection.commit()
    connection.close()


st.divider()
st.subheader("Crash Detection and Emergency SOS")
st.caption("DEMO DATA - Simulated incident and SOS workflow. No emergency services are contacted.")

incident_tab, dashboard_tab = st.tabs(["Crash & SOS", "Incident Dashboard"])

with incident_tab:
    location_column, incident_column = st.columns(2)

    with location_column:
        st.markdown("**GPS Location**")
        latitude = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=12.9716,
            step=0.0001,
            format="%.4f"
        )
        longitude = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=77.5946,
            step=0.0001,
            format="%.4f"
        )

        st.write(f"Coordinates: **{latitude:.4f}, {longitude:.4f}**")

        map_data = {
            "lat": [latitude],
            "lon": [longitude]
        }

        try:
            st.map(map_data, zoom=12)
        except Exception:
            st.info("Map preview unavailable. The coordinates above are shown as fallback.")

    with incident_column:
        st.markdown("**Simulated Crash Incident**")
        severity = st.selectbox("Severity", ["Low", "Medium", "High", "Critical"])

        if st.button("Simulate Crash", type="primary"):
            incident_id, timestamp = create_demo_incident(
                latitude,
                longitude,
                severity
            )
            st.session_state["latest_incident_id"] = incident_id
            st.success(
                f"DEMO incident created: {incident_id}\n"
                f"Time: {timestamp}"
            )

        st.markdown("**Emergency SOS Confirmation**")
        confirm_sos = st.checkbox(
            "I confirm that this SOS alert is for simulation only"
        )

        if st.button("Generate SOS Alert"):
            if not confirm_sos:
                st.warning("Please confirm the simulation checkbox before generating SOS.")
            else:
                incident_id = st.session_state.get("latest_incident_id")

                if incident_id is None:
                    st.warning("Create a simulated crash before generating SOS.")
                else:
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.error(
                        "SIMULATED EMERGENCY SOS ALERT\n\n"
                        f"Incident ID: {incident_id}\n"
                        f"Location: {latitude:.4f}, {longitude:.4f}\n"
                        f"Timestamp: {timestamp}\n"
                        f"Severity: {severity}\n\n"
                        "No emergency services or ambulance has been contacted."
                    )

with dashboard_tab:
    incident_data = get_incidents()

    if incident_data is None or len(incident_data) == 0:
        total_incidents = 0
        pending_incidents = 0
        resolved_incidents = 0
    else:
        total_incidents = len(incident_data)
        pending_incidents = len(
            incident_data[incident_data["Status"] == "Pending"]
        )
        resolved_incidents = len(
            incident_data[incident_data["Status"] == "Resolved"]
        )

    metric_column, pending_column, resolved_column = st.columns(3)
    metric_column.metric("Total Incidents", total_incidents)
    pending_column.metric("Pending Incidents", pending_incidents)
    resolved_column.metric("Resolved Incidents", resolved_incidents)

    if incident_data is None or len(incident_data) == 0:
        st.info("No incident records are available yet.")
    else:
        st.subheader("Incident Records")

        display_data = incident_data.copy()
        display_data["Demo Data"] = display_data["Demo Data"].apply(
            lambda value: "DEMO DATA" if value == 1 else "LIVE"
        )

        st.dataframe(display_data, width="stretch", hide_index=True)

        st.subheader("Update Incident Status")
        selected_incident = st.selectbox(
            "Incident",
            incident_data["Incident ID"].tolist()
        )
        selected_status = st.selectbox(
            "Status",
            ["Pending", "Responding", "Resolved"]
        )

        if st.button("Update Status"):
            update_incident_status(selected_incident, selected_status)
            st.success(
                f"{selected_incident} updated to {selected_status}."
            )
            st.rerun()


# -----------------------------
# MODULE 4: HOSPITAL FINDER & RESPONSE MAP
# -----------------------------


def format_address(tags):
    """Build a simple address from available OpenStreetMap tags."""
    parts = []

    house_number = tags.get("addr:housenumber")
    street = tags.get("addr:street")
    suburb = tags.get("addr:suburb")
    city = tags.get("addr:city")

    if house_number:
        parts.append(house_number)

    if street:
        parts.append(street)

    if suburb:
        parts.append(suburb)

    if city:
        parts.append(city)

    return ", ".join(parts) if parts else "Address not available"


@st.cache_data(ttl=600)
def find_nearby_hospitals(latitude, longitude, radius_meters=5000):
    """Cache successful nearby-hospital results; errors remain retryable."""
    return request_hospital_search(latitude, longitude, radius_meters)


@st.cache_data(ttl=600)
def get_osrm_route(start_latitude, start_longitude, end_latitude, end_longitude):
    """Request a free estimated route from public OSRM."""
    url = (
        "https://router.project-osrm.org/route/v1/driving/"
        f"{start_longitude},{start_latitude};{end_longitude},{end_latitude}"
        "?overview=full&geometries=geojson"
    )

    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        data = response.json()

        if data.get("code") != "Ok" or not data.get("routes"):
            return None, None, None, "OSRM returned no route for these coordinates."

        route = data["routes"][0]
        distance_meters = float(route["distance"])
        duration_seconds = float(route["duration"])

        coordinates = route["geometry"]["coordinates"]
        route_points = [
            {"lat": point[1], "lon": point[0]}
            for point in coordinates
        ]

        return distance_meters, duration_seconds, route_points, None

    except requests.RequestException as error:
        return None, None, None, "Route service unavailable: " + str(error)
    except (KeyError, TypeError, ValueError) as error:
        return None, None, None, "Route data could not be read: " + str(error)


def save_hospital_response(incident_id, hospital_name, distance_meters, duration_seconds):
    """Save the selected hospital and route estimate for an incident."""
    connection = get_database_connection()
    connection.execute("""
        UPDATE incidents
        SET selected_hospital = ?,
            route_distance_meters = ?,
            route_duration_seconds = ?,
            status = 'Responding'
        WHERE incident_id = ?
    """, (
        hospital_name,
        distance_meters,
        duration_seconds,
        incident_id
    ))
    connection.commit()
    connection.close()


st.divider()
st.subheader("Hospital Finder and Emergency Response Map")
st.caption("Uses free OpenStreetMap and OSRM services. This is a prototype response map, not live ambulance navigation.")

module4_incidents = get_incidents()

if module4_incidents is None or len(module4_incidents) == 0:
    st.info("Create a simulated incident first to find nearby hospitals.")
else:
    module4_incident_ids = module4_incidents["Incident ID"].tolist()

    default_incident_id = st.session_state.get("latest_incident_id")
    if default_incident_id not in module4_incident_ids:
        default_incident_id = module4_incident_ids[0]

    selected_response_incident = st.selectbox(
        "Incident for hospital response",
        module4_incident_ids,
        index=module4_incident_ids.index(default_incident_id)
    )

    incident_row = module4_incidents[
        module4_incidents["Incident ID"] == selected_response_incident
    ].iloc[0]

    incident_latitude = incident_row["Latitude"]
    incident_longitude = incident_row["Longitude"]
    incident_severity = incident_row["Severity"]
    incident_status = incident_row["Status"]

    if not valid_coordinates(incident_latitude, incident_longitude):
        st.warning("This incident does not contain valid coordinates.")
    else:
        incident_latitude = float(incident_latitude)
        incident_longitude = float(incident_longitude)

        summary_columns = st.columns(4)
        summary_columns[0].metric("Incident ID", selected_response_incident)
        summary_columns[1].metric("Severity", incident_severity)
        summary_columns[2].metric("Response Status", incident_status)
        summary_columns[3].metric(
            "Incident Location",
            f"{incident_latitude:.4f}, {incident_longitude:.4f}"
        )

        search_radius = st.select_slider(
            "Hospital search radius",
            options=[3000, 5000, 10000, 20000],
            value=5000,
            format_func=lambda meters: f"{meters // 1000} km"
        )

        with st.spinner("Searching OpenStreetMap for nearby hospitals..."):
            try:
                hospitals = find_nearby_hospitals(
                    incident_latitude,
                    incident_longitude,
                    search_radius
                )
            except HospitalSearchUnavailable as error:
                st.error(
                    "Hospital search is temporarily unavailable. The public Overpass "
                    "services may be rate-limited or unreachable."
                )
                st.caption(str(error))
                if st.button(
                    "Retry hospital search",
                    key="retry_legacy_hospital_search",
                ):
                    st.caption(
                        "The retry was attempted. If service is still unavailable, "
                        "try again later."
                    )
                st.stop()

        if not hospitals:
            st.warning("No hospitals were found within the selected radius.")
        else:
            hospital_labels = [
                f'{hospital["Name"] or "Name not provided by OpenStreetMap"} - '
                f'{hospital["Address"] or "Address not available"} '
                f'({hospital["Latitude"]:.5f}, {hospital["Longitude"]:.5f})'
                for hospital in hospitals
            ]

            selected_hospital_label = st.selectbox(
                "Select a nearby hospital",
                hospital_labels
            )

            selected_hospital_index = hospital_labels.index(selected_hospital_label)
            selected_hospital = hospitals[selected_hospital_index]

            route_distance = None
            route_duration = None
            route_points = None
            route_error = None

            with st.spinner("Requesting an estimated route from OSRM..."):
                route_distance, route_duration, route_points, route_error = get_osrm_route(
                    incident_latitude,
                    incident_longitude,
                    selected_hospital["Latitude"],
                    selected_hospital["Longitude"]
                )

            map_rows = [{
                "lat": incident_latitude,
                "lon": incident_longitude,
                "Type": "Incident"
            }]

            map_rows.extend([
                {
                    "lat": hospital["Latitude"],
                    "lon": hospital["Longitude"],
                    "Type": "Hospital"
                }
                for hospital in hospitals
            ])

            import pandas as pd

            map_data = pd.DataFrame(map_rows)

            st.subheader("Emergency Response Map")

            try:
                import pydeck as pdk

                incident_points = map_data[map_data["Type"] == "Incident"]
                hospital_points = map_data[map_data["Type"] == "Hospital"]

                layers = []

                layers.append(pdk.Layer(
                    "ScatterplotLayer",
                    incident_points,
                    get_position="[lon, lat]",
                    get_color=[220, 38, 38, 255],
                    get_radius=180,
                    pickable=True
                ))

                layers.append(pdk.Layer(
                    "ScatterplotLayer",
                    hospital_points,
                    get_position="[lon, lat]",
                    get_color=[37, 99, 235, 255],
                    get_radius=150,
                    pickable=True
                ))

                if route_points:
                    route_dataframe = pd.DataFrame(route_points)
                    route_line = [{
                        "name": "Estimated route",
                        "path": [
                            [point["lon"], point["lat"]]
                            for point in route_points
                        ]
                    }]

                    layers.append(pdk.Layer(
                        "PathLayer",
                        route_line,
                        get_path="path",
                        get_color=[37, 99, 235, 230],
                        width_min_pixels=4
                    ))

                map_view = pdk.ViewState(
                    latitude=incident_latitude,
                    longitude=incident_longitude,
                    zoom=12,
                    pitch=0
                )

                st.pydeck_chart(pdk.Deck(
                    layers=layers,
                    initial_view_state=map_view,
                    tooltip={"text": "Type: {Type}"}
                ))

            except ImportError:
                st.map(map_data, latitude="lat", longitude="lon", zoom=12)

            st.markdown("**Selected Hospital**")
            hospital_detail_columns = st.columns(2)
            hospital_detail_columns[0].write(
                f"**Name:** {selected_hospital['Name'] or 'Name not provided by OpenStreetMap'}"
            )
            hospital_detail_columns[1].write(
                f"**Address:** {selected_hospital['Address'] or 'Address not available'}"
            )

            st.write(
                f"Coordinates: **{selected_hospital['Latitude']:.5f}, "
                f"{selected_hospital['Longitude']:.5f}**"
            )

            route_columns = st.columns(2)

            if route_distance is not None and route_duration is not None:
                route_columns[0].metric(
                    "Estimated Distance",
                    f"{route_distance / 1000:.2f} km"
                )

                route_minutes = route_duration / 60
                route_columns[1].metric(
                    "Estimated Travel Time",
                    f"{route_minutes:.1f} min"
                )
            else:
                route_columns[0].info("Distance unavailable")
                route_columns[1].info("Travel time unavailable")

                if route_error:
                    st.warning(route_error)

            st.caption(
                "Distance and travel time are estimates returned by OSRM. "
                "They are not live ambulance navigation or guaranteed arrival times."
            )

            if st.button("Mark Hospital as Selected for Simulated Response", type="primary"):
                save_hospital_response(
                    selected_response_incident,
                    selected_hospital["Name"] or None,
                    route_distance,
                    route_duration
                )
                hospital_name = selected_hospital["Name"] or (
                    "Selected hospital (name not listed in OpenStreetMap)"
                )
                st.success(
                    f"{hospital_name} was selected for a simulated response."
                )
                st.rerun()
