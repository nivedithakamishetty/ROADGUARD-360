import math
import os
import subprocess
import tempfile
import time
from collections import Counter

import cv2
import imageio_ffmpeg
import streamlit as st
from ultralytics import YOLO

from pages.video_processing import (
    DEFAULT_FRAME_STRIDE,
    INFERENCE_IMAGE_SIZE,
    MAX_INFERENCE_WIDTH,
    estimate_remaining_seconds,
    format_duration,
    resized_dimensions,
    should_process_frame,
    tracking_dependency_available,
)


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


st.title("AI Road Detection")
st.caption("YOLO object detection with annotated video output")

st.divider()
st.subheader("Vehicle Tracking & Speed Calibration")
st.caption(
    "Experimental estimates require a known real-world distance and two distinct pixel points "
    "from the same processed frame and resolution."
)

calibration_columns = st.columns(3)
known_distance_meters = calibration_columns[0].number_input(
    "Known real-world distance (metres)",
    min_value=0.0,
    max_value=10000.0,
    value=0.0,
    step=1.0,
)
road_speed_limit = calibration_columns[1].number_input(
    "Road speed limit (km/h)",
    min_value=0,
    max_value=300,
    value=50,
    step=5,
)
tracking_confidence = calibration_columns[2].slider(
    "Tracking confidence",
    min_value=0.20,
    max_value=0.80,
    value=0.35,
    step=0.05,
)

point_columns = st.columns(4)
point1_x = point_columns[0].number_input("Point 1 X (pixels)", min_value=0, value=0, step=1)
point1_y = point_columns[1].number_input("Point 1 Y (pixels)", min_value=0, value=0, step=1)
point2_x = point_columns[2].number_input("Point 2 X (pixels)", min_value=0, value=0, step=1)
point2_y = point_columns[3].number_input("Point 2 Y (pixels)", min_value=0, value=0, step=1)

reference_pixel_distance = (
    ((point2_x - point1_x) ** 2 + (point2_y - point1_y) ** 2) ** 0.5
)
calibration_ready = (
    math.isfinite(known_distance_meters)
    and known_distance_meters > 0
    and math.isfinite(reference_pixel_distance)
    and reference_pixel_distance > 0
)
if calibration_ready:
    metres_per_pixel = known_distance_meters / reference_pixel_distance
    st.success(
        f"Calibration ready: 1 pixel represents {metres_per_pixel:.4f} metres. Experimental estimate only."
    )
else:
    metres_per_pixel = None
    st.warning("Speed unavailable – camera calibration required")

mode = st.radio(
    "Operating Mode",
    ["Demo Mode", "Live Monitoring Mode"],
    horizontal=True,
)

if mode == "Live Monitoring Mode":
    st.subheader("Live Road Monitoring")
    st.warning(
        "PROTOTYPE LIVE MONITORING - This mode uses the server/laptop camera. "
        "It does not guarantee accident prevention or detection."
    )
    st.caption(
        "Compatibility fallback: this implementation uses OpenCV and Streamlit on the local server. "
        "streamlit-webrtc was not added because this environment uses Python 3.15 and no compatible package is installed."
    )
    st.caption(
        "For live estimates, calibration coordinates must match the processed camera frame "
        "(frames wider than 640 px are resized)."
    )

    if "live_monitoring_active" not in st.session_state:
        st.session_state["live_monitoring_active"] = False
    if "live_camera_released" not in st.session_state:
        st.session_state["live_camera_released"] = False
    if "live_close_frames" not in st.session_state:
        st.session_state["live_close_frames"] = 0
    if "live_overlap_frames" not in st.session_state:
        st.session_state["live_overlap_frames"] = 0

    control_columns = st.columns(2)

    if control_columns[0].button("Start Monitoring", type="primary"):
        st.session_state["live_monitoring_active"] = True
        st.session_state["live_camera_released"] = False

    if control_columns[1].button("Stop Monitoring"):
        was_monitoring = st.session_state["live_monitoring_active"]
        st.session_state["live_monitoring_active"] = False
        if was_monitoring:
            st.session_state["live_camera_released"] = True

    status_placeholder = st.empty()
    video_placeholder = st.empty()
    alert_placeholder = st.empty()

    metric_placeholders = st.columns(6)
    people_metric = metric_placeholders[0].empty()
    cars_metric = metric_placeholders[1].empty()
    motorcycles_metric = metric_placeholders[2].empty()
    bicycles_metric = metric_placeholders[3].empty()
    buses_metric = metric_placeholders[4].empty()
    trucks_metric = metric_placeholders[5].empty()
    risk_placeholder = st.empty()
    live_speed_placeholder = st.empty()

    if not st.session_state["live_monitoring_active"]:
        if st.session_state["live_camera_released"]:
            status_placeholder.success("Camera stopped and released.")
        else:
            status_placeholder.info("Camera is stopped. Select Start Monitoring to activate it.")
        st.stop()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        status_placeholder.error(
            "Webcam unavailable. Check camera permissions, device connection and that another app is not using it."
        )
        st.session_state["live_monitoring_active"] = False
        camera.release()
        st.session_state["live_camera_released"] = True
        st.stop()

    status_placeholder.success("Camera active - prototype monitoring running")
    st.caption(
        "Counts below are detections in the latest inference frame, not unique road users."
    )

    try:
        model = load_model()
    except Exception as error:
        camera.release()
        st.session_state["live_monitoring_active"] = False
        st.session_state["live_camera_released"] = True
        status_placeholder.error(f"Could not load the YOLO model for live monitoring: {error}")
        st.stop()

    live_counts = Counter()
    close_proximity_frames = 0
    overlap_frames = 0
    consecutive_danger_frames = 0
    live_risk = 0
    overlap_pair_found = False
    live_tracked_ids = set()
    live_previous_positions = {}
    live_vehicle_speeds = {}
    live_overspeed_ids = set()
    live_relative_movement = {}
    frame_number = 0

    try:
        while st.session_state["live_monitoring_active"]:
            success, frame = camera.read()

            if not success:
                status_placeholder.error("Could not read frames from the webcam.")
                break

            frame_number += 1

            height, width = frame.shape[:2]
            if width > 640:
                scale = 640 / width
                frame = cv2.resize(frame, (640, int(height * scale)))

            height, width = frame.shape[:2]
            live_calibration_ready = (
                calibration_ready
                and 0 <= point1_x < width
                and 0 <= point1_y < height
                and 0 <= point2_x < width
                and 0 <= point2_y < height
            )

            if frame_number % 3 == 0:
                live_counts = Counter()
                try:
                    result = model.track(
                        frame,
                        conf=tracking_confidence,
                        persist=True,
                        verbose=False,
                        tracker="botsort.yaml",
                    )[0]
                except Exception:
                    result = model.predict(
                        frame,
                        conf=tracking_confidence,
                        verbose=False,
                    )[0]

                annotated_frame = result.plot()

                person_boxes = []
                vehicle_boxes = []

                if result.boxes is not None:
                    tracking_ids = result.boxes.id
                    for box_index, (box, class_id) in enumerate(zip(
                        result.boxes.xyxy.tolist(),
                        result.boxes.cls.tolist()
                    )):
                        class_name = model.names[int(class_id)]
                        live_counts[class_name] += 1

                        if class_name == "person":
                            person_boxes.append(box)
                        if class_name in {"car", "motorcycle", "bicycle", "bus", "truck"}:
                            vehicle_boxes.append(box)

                        if class_name in {"car", "motorcycle", "bicycle", "bus", "truck"}:
                            tracking_id = None
                            if tracking_ids is not None and len(tracking_ids) > box_index:
                                tracking_id = int(tracking_ids[box_index].item())
                                live_tracked_ids.add(tracking_id)

                            if tracking_id is not None:
                                x1, y1, x2, y2 = box
                                center_x = (x1 + x2) / 2
                                center_y = (y1 + y2) / 2
                                current_time = time.monotonic()

                                if tracking_id in live_previous_positions:
                                    previous_x, previous_y, previous_time = live_previous_positions[tracking_id]
                                    relative_pixels = (
                                        (center_x - previous_x) ** 2
                                        + (center_y - previous_y) ** 2
                                    ) ** 0.5
                                    live_relative_movement[tracking_id] = relative_pixels

                                    elapsed_seconds = current_time - previous_time
                                    if live_calibration_ready and elapsed_seconds > 0:
                                        metres_moved = relative_pixels * metres_per_pixel
                                        speed_kmh = metres_moved / elapsed_seconds * 3.6
                                        live_vehicle_speeds[tracking_id] = round(max(speed_kmh, 0.0), 1)
                                        if speed_kmh > road_speed_limit:
                                            live_overspeed_ids.add(tracking_id)
                                        else:
                                            live_overspeed_ids.discard(tracking_id)

                                live_previous_positions[tracking_id] = (center_x, center_y, current_time)

                                speed_label = f"ID {tracking_id}"
                                if tracking_id in live_vehicle_speeds:
                                    speed_label += f" | {live_vehicle_speeds[tracking_id]:.1f} km/h"
                                elif tracking_id in live_relative_movement:
                                    speed_label += f" | {live_relative_movement[tracking_id]:.1f} px/sample"

                                cv2.putText(
                                    annotated_frame,
                                    speed_label,
                                    (int(x1), max(int(y1) - 8, 18)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.45,
                                    (0, 165, 255),
                                    2,
                                )

                close_pair_found = False
                overlap_pair_found = False

                for person_box in person_boxes:
                    px1, py1, px2, py2 = person_box
                    person_center = ((px1 + px2) / 2, (py1 + py2) / 2)

                    for vehicle_box in vehicle_boxes:
                        vx1, vy1, vx2, vy2 = vehicle_box
                        vehicle_center = ((vx1 + vx2) / 2, (vy1 + vy2) / 2)

                        dx = person_center[0] - vehicle_center[0]
                        dy = person_center[1] - vehicle_center[1]
                        normalized_distance = (
                            (dx ** 2 + dy ** 2) ** 0.5
                            / ((width ** 2 + height ** 2) ** 0.5)
                        )

                        overlap_width = min(px2, vx2) - max(px1, vx1)
                        overlap_height = min(py2, vy2) - max(py1, vy1)

                        if overlap_width > 0 and overlap_height > 0:
                            overlap_pair_found = True
                            close_pair_found = True
                        elif normalized_distance < 0.15:
                            close_pair_found = True

                if close_pair_found:
                    close_proximity_frames += 1
                    consecutive_danger_frames += 1
                else:
                    consecutive_danger_frames = 0

                if overlap_pair_found:
                    overlap_frames += 1

                live_risk = round(min(100, (
                    (consecutive_danger_frames * 4)
                    + (close_proximity_frames * 0.8)
                    + (overlap_frames * 12)
                )))

                st.session_state["live_close_frames"] = close_proximity_frames
                st.session_state["live_overlap_frames"] = overlap_frames
            else:
                annotated_frame = frame

            success, encoded_frame = cv2.imencode(".jpg", annotated_frame)
            if success:
                video_placeholder.image(
                    encoded_frame.tobytes(),
                    channels="BGR",
                    use_container_width=True,
                )

            people_metric.metric("Person detections (frame)", live_counts["person"])
            cars_metric.metric("Car detections (frame)", live_counts["car"])
            motorcycles_metric.metric("Motorcycle detections (frame)", live_counts["motorcycle"])
            bicycles_metric.metric("Bicycle detections (frame)", live_counts["bicycle"])
            buses_metric.metric("Bus detections (frame)", live_counts["bus"])
            trucks_metric.metric("Truck detections (frame)", live_counts["truck"])

            risk_placeholder.metric("Current Prototype Risk", f"{live_risk}/100")

            with live_speed_placeholder.container():
                st.subheader("Live Speed Estimation")
                speed_columns = st.columns(3)
                speed_columns[0].metric("Distinct vehicle tracking IDs observed", len(live_tracked_ids))
                speed_columns[1].metric("Configured Limit", f"{road_speed_limit} km/h")
                speed_columns[2].metric("Overspeed Vehicles", len(live_overspeed_ids))

                if not live_calibration_ready:
                    st.warning(
                        "Speed unavailable – valid calibration points must be inside the processed camera frame."
                    )
                elif live_vehicle_speeds:
                    live_speed_rows = [
                        {
                            "Tracking ID": vehicle_id,
                            "Experimental Speed (km/h)": speed,
                            "Limit Status": "OVERSPEED" if vehicle_id in live_overspeed_ids else "Within limit",
                        }
                        for vehicle_id, speed in sorted(live_vehicle_speeds.items())
                    ]
                    st.dataframe(live_speed_rows, width="stretch", hide_index=True)

                    if live_overspeed_ids:
                        st.error("EXPERIMENTAL OVERSPEED WARNING - One or more vehicles exceed the configured limit.")
                else:
                    st.info("Waiting for consecutive tracked frames to calculate experimental speed.")

            if live_overspeed_ids:
                alert_placeholder.error(
                    "PROTOTYPE ALERT: Experimental estimated vehicle speed exceeds the configured road limit."
                )
            elif overlap_pair_found:
                alert_placeholder.error(
                    "PROTOTYPE ALERT: Possible pedestrian-vehicle conflict; bounding boxes overlap."
                )
            elif consecutive_danger_frames >= 2:
                alert_placeholder.warning(
                    "PROTOTYPE ALERT: Pedestrian detected near vehicle traffic across consecutive frames."
                )
            else:
                alert_placeholder.info("No close pedestrian-vehicle situation detected in the latest frames.")

    finally:
        camera.release()
        st.session_state["live_monitoring_active"] = False
        st.session_state["live_camera_released"] = True
        status_placeholder.info("Camera stopped and released.")

    st.stop()

st.subheader("Speed Estimation Panel")
pre_run_speed_columns = st.columns(3)
pre_run_speed_columns[0].metric("Configured Limit", f"{road_speed_limit} km/h")
pre_run_speed_columns[1].metric("Distinct vehicle tracking IDs observed", 0)
pre_run_speed_columns[2].metric("Experimental Speed", "Unavailable" if not calibration_ready else "Waiting for tracked vehicles")

if st.button("Test YOLO Model", type="secondary"):
    test_model = load_model()
    st.success(f"YOLO model loaded successfully: {test_model.names.get(0, 'model ready')}")

uploaded_file = st.file_uploader("Upload a road video", type=["mp4", "avi", "mov"])

if uploaded_file is None:
    st.info("Please upload an MP4, AVI or MOV video to begin.")
else:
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
    tracker_available = tracking_dependency_available()
    if not tracker_available:
        st.warning(
            "Vehicle tracking is unavailable because the `lap` dependency is missing "
            "from this Python environment. Object detection will continue without "
            "tracking IDs or speed estimates. Install the project dependencies from "
            "`requirement.txt` in the active environment and restart Streamlit to "
            "restore tracking."
        )

    if st.button("Start AI Detection", type="primary"):
        processing_start_time = time.perf_counter()
        model = load_model()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as input_video:
            input_video.write(uploaded_file.getbuffer())
            input_path = input_video.name

        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps > 0 else 20
        source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if source_width <= 1 or source_height <= 1:
            cap.release()
            os.remove(input_path)
            st.error("Unable to read this video.")
            st.stop()

        video_calibration_ready = (
            calibration_ready
            and 0 <= point1_x < source_width
            and 0 <= point1_y < source_height
            and 0 <= point2_x < source_width
            and 0 <= point2_y < source_height
        )
        if calibration_ready and not video_calibration_ready:
            st.warning(
                "Speed unavailable – calibration points must be inside the uploaded video's frame."
            )

        width, height = resized_dimensions(
            source_width,
            source_height,
            MAX_INFERENCE_WIDTH,
        )
        scale_x = width / source_width
        scale_y = height / source_height
        video_metres_per_pixel = None
        if video_calibration_ready:
            resized_reference_distance = math.hypot(
                (point2_x - point1_x) * scale_x,
                (point2_y - point1_y) * scale_y,
            )
            if resized_reference_distance > 0:
                video_metres_per_pixel = (
                    known_distance_meters / resized_reference_distance
                )
            else:
                video_calibration_ready = False

        if not math.isfinite(fps) or fps <= 0:
            fps = 20

        if total_frames <= 0:
            max_frames = int(fps * 20)
        else:
            max_frames = min(total_frames, int(fps * 20))

        if max_frames <= 0:
            max_frames = 1

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as output_video:
            output_path = output_video.name

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps / frame_stride,
            (width, height),
        )

        if not writer.isOpened():
            cap.release()
            if os.path.exists(input_path):
                os.remove(input_path)
            if os.path.exists(output_path):
                os.remove(output_path)
            st.error("Could not create the annotated output video.")
            st.stop()

        counts = Counter()
        tracked_vehicle_ids = set()
        tracked_vehicle_speeds = {}
        overspeed_ids = set()
        relative_movement = {}
        previous_vehicle_positions = {}
        frame_number = 0
        source_frame_number = 0
        person_vehicle_frames = 0
        close_proximity_frames = 0
        overlap_frames = 0
        two_wheeler_person_frames = 0
        progress = st.progress(0)
        tracking_used = False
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

            if tracker_available:
                result = model.track(
                    frame,
                    conf=tracking_confidence,
                    imgsz=INFERENCE_IMAGE_SIZE,
                    persist=True,
                    verbose=False,
                    tracker="botsort.yaml",
                )[0]
                if result.boxes is not None and result.boxes.id is not None:
                    tracking_used = True
            else:
                result = model.predict(
                    frame,
                    conf=tracking_confidence,
                    imgsz=INFERENCE_IMAGE_SIZE,
                    verbose=False,
                )[0]

            annotated_frame = result.plot()
            detected_classes = []
            person_boxes = []
            vehicle_boxes = []
            two_wheeler_boxes = []

            if result.boxes is not None:
                tracking_ids = result.boxes.id
                for box_index, (box, class_id) in enumerate(zip(
                    result.boxes.xyxy.tolist(),
                    result.boxes.cls.tolist()
                )):
                    class_name = model.names[int(class_id)]
                    detected_classes.append(class_name)
                    counts[class_name] += 1

                    if class_name == "person":
                        person_boxes.append(box)
                    if class_name in {"car", "motorcycle", "bicycle", "bus", "truck"}:
                        vehicle_boxes.append(box)
                    if class_name in {"motorcycle", "bicycle"}:
                        two_wheeler_boxes.append(box)

                    if class_name in {"car", "motorcycle", "bicycle", "bus", "truck"}:
                        tracking_id = None
                        if tracking_ids is not None and len(tracking_ids) > box_index:
                            tracking_id = int(tracking_ids[box_index].item())
                            tracked_vehicle_ids.add(tracking_id)

                        x1, y1, x2, y2 = box
                        center_x = (x1 + x2) / 2
                        center_y = (y1 + y2) / 2

                        if tracking_id is not None:
                            relative_pixels = 0.0
                            if tracking_id in previous_vehicle_positions:
                                previous_x, previous_y, previous_frame = previous_vehicle_positions[tracking_id]
                                relative_pixels = ((center_x - previous_x) ** 2 + (center_y - previous_y) ** 2) ** 0.5
                                relative_movement[tracking_id] = relative_pixels

                                elapsed_frames = source_frame_number - previous_frame
                                if video_metres_per_pixel is not None and elapsed_frames > 0:
                                    elapsed_seconds = elapsed_frames / fps
                                    metres_moved = relative_pixels * video_metres_per_pixel
                                    speed_kmh = metres_moved / elapsed_seconds * 3.6
                                    tracked_vehicle_speeds[tracking_id] = round(max(speed_kmh, 0.0), 1)

                                    if speed_kmh > road_speed_limit:
                                        overspeed_ids.add(tracking_id)
                                    else:
                                        overspeed_ids.discard(tracking_id)

                            previous_vehicle_positions[tracking_id] = (
                                center_x,
                                center_y,
                                source_frame_number,
                            )

                            label = f"ID {tracking_id}"
                            if tracking_id in tracked_vehicle_speeds:
                                label += f" | {tracked_vehicle_speeds[tracking_id]:.1f} km/h"
                            elif tracking_id in relative_movement:
                                label += f" | {relative_movement[tracking_id]:.1f} px/sample"

                            cv2.putText(
                                annotated_frame,
                                label,
                                (int(x1), max(int(y1) - 8, 18)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45,
                                (0, 165, 255),
                                2,
                            )

            vehicle_names = {"car", "motorcycle", "bicycle", "bus", "truck"}
            has_person = "person" in detected_classes
            has_vehicle = any(name in vehicle_names for name in detected_classes)

            if has_person and has_vehicle:
                person_vehicle_frames += 1

            close_pair_found = False
            overlap_pair_found = False

            for person_box in person_boxes:
                for vehicle_box in vehicle_boxes:
                    x1, y1, x2, y2 = person_box
                    vx1, vy1, vx2, vy2 = vehicle_box
                    person_center = ((x1 + x2) / 2, (y1 + y2) / 2)
                    vehicle_center = ((vx1 + vx2) / 2, (vy1 + vy2) / 2)

                    dx = person_center[0] - vehicle_center[0]
                    dy = person_center[1] - vehicle_center[1]
                    normalized_distance = (
                        (dx ** 2 + dy ** 2) ** 0.5
                        / ((width ** 2 + height ** 2) ** 0.5)
                    )

                    overlap_width = min(x2, vx2) - max(x1, vx1)
                    overlap_height = min(y2, vy2) - max(y1, vy1)

                    if overlap_width > 0 and overlap_height > 0:
                        overlap_pair_found = True
                        close_pair_found = True
                    elif normalized_distance < 0.15:
                        close_pair_found = True

                for two_wheeler_box in two_wheeler_boxes:
                    x1, y1, x2, y2 = person_box
                    wx1, wy1, wx2, wy2 = two_wheeler_box
                    dx = ((x1 + x2) / 2) - ((wx1 + wx2) / 2)
                    dy = ((y1 + y2) / 2) - ((wy1 + wy2) / 2)
                    normalized_distance = (
                        (dx ** 2 + dy ** 2) ** 0.5
                        / ((width ** 2 + height ** 2) ** 0.5)
                    )

                    overlap_width = min(x2, wx2) - max(x1, wx1)
                    overlap_height = min(y2, wy2) - max(y1, wy1)
                    if (overlap_width > 0 and overlap_height > 0) or normalized_distance < 0.20:
                        two_wheeler_person_frames += 1
                        break

            if close_pair_found:
                close_proximity_frames += 1
            if overlap_pair_found:
                overlap_frames += 1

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

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as browser_video:
            browser_output = browser_video.name

        conversion = subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", output_path,
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "ultrafast", "-movflags", "+faststart", browser_output
        ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

        if conversion.returncode == 0:
            if os.path.exists(output_path):
                os.remove(output_path)
            output_path = browser_output
        else:
            if os.path.exists(browser_output):
                os.remove(browser_output)
            st.warning("Browser-compatible conversion failed. Showing the original annotated output if supported.")

        progress.progress(1.0, text="Video processing complete.")
        processing_seconds = time.perf_counter() - processing_start_time
        st.success("AI detection completed!")
        st.caption(
            f"Sampled offline analysis: {frame_number} of {source_frame_number} source "
            f"frames were processed. The annotated output contains these sampled frames only."
        )

        if not tracking_used:
            st.info(
                "YOLO detection completed successfully. Tracking IDs may be unavailable for this video, "
                "so relative movement is shown where possible."
            )

        total_detections = sum(counts.values())
        st.session_state["total_detections"] = total_detections

        if frame_number > 0:
            risk_score = round(min(100, (
                (person_vehicle_frames / frame_number) * 10
                + (close_proximity_frames / frame_number) * 35
                + (overlap_frames / frame_number) * 55
                + (two_wheeler_person_frames / frame_number) * 20
            )))
        else:
            risk_score = 0

        if risk_score >= 60:
            risk_level = "HIGH"
        elif risk_score >= 30:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        st.session_state["risk_score"] = risk_score
        st.session_state["risk_level"] = risk_level
        st.session_state["close_proximity_frames"] = close_proximity_frames
        st.session_state["overlap_frames"] = overlap_frames
        st.session_state["two_wheeler_person_frames"] = two_wheeler_person_frames
        st.session_state["tracked_vehicle_count"] = len(tracked_vehicle_ids)
        st.session_state["tracked_vehicle_speeds"] = tracked_vehicle_speeds
        st.session_state["overspeed_vehicle_count"] = len(overspeed_ids)
        st.session_state["configured_speed_limit"] = road_speed_limit

        st.subheader("Vehicle Tracking & Speed")

        tracked_columns = st.columns(4)
        tracked_columns[0].metric("Distinct vehicle tracking IDs observed", len(tracked_vehicle_ids))
        tracked_columns[1].metric("Configured Limit", f"{road_speed_limit} km/h")
        tracked_columns[2].metric("Overspeed Vehicles", len(overspeed_ids))
        tracked_columns[3].metric("Experimental Speed Samples", len(tracked_vehicle_speeds))

        if tracked_vehicle_speeds:
            speed_rows = [
                {
                    "Tracking ID": vehicle_id,
                    "Experimental Speed (km/h)": speed,
                    "Limit Status": "OVERSPEED" if vehicle_id in overspeed_ids else "Within limit",
                }
                for vehicle_id, speed in sorted(tracked_vehicle_speeds.items())
            ]
            st.dataframe(speed_rows, width="stretch", hide_index=True)

            if overspeed_ids:
                overspeed_text = ", ".join(str(vehicle_id) for vehicle_id in sorted(overspeed_ids))
                st.error(f"EXPERIMENTAL OVERSPEED WARNING - Tracking ID(s): {overspeed_text}")
        elif relative_movement:
            relative_rows = [
                {"Tracking ID": vehicle_id, "Relative Movement (px/sample)": round(pixels, 1)}
                for vehicle_id, pixels in sorted(relative_movement.items())
            ]
            st.dataframe(relative_rows, width="stretch", hide_index=True)
            st.info("Reliable km/h estimates are unavailable without camera calibration. Relative movement is shown instead.")
        else:
            st.info("No vehicle movement samples were available for this processed video.")

        columns = st.columns(4)
        columns[0].metric("Detections across sampled frames", total_detections)
        columns[1].metric("Sampled frames processed", frame_number)
        columns[2].metric("Person + vehicle frames", person_vehicle_frames)
        columns[3].metric("Total processing time", f"{processing_seconds:.1f} s")

        category_columns = st.columns(6)
        category_columns[0].metric("Person detections", counts["person"])
        category_columns[1].metric("Motorcycle detections", counts["motorcycle"])
        category_columns[2].metric("Bicycle detections", counts["bicycle"])
        category_columns[3].metric("Car detections", counts["car"])
        category_columns[4].metric("Bus detections", counts["bus"])
        category_columns[5].metric("Truck detections", counts["truck"])

        if counts:
            st.bar_chart(dict(counts), horizontal=True)
            st.dataframe({
                "Object": list(counts.keys()),
                "Detections": list(counts.values()),
            }, width="stretch")
        else:
            st.warning("No supported road users detected.")

        st.subheader("AI Annotated Video")
        with open(output_path, "rb") as video:
            st.video(video.read())

        st.caption(
            "Detection totals count observations across frames. Tracking IDs are distinct IDs observed, "
            "not guaranteed unique real-world vehicles."
        )
        if os.path.exists(input_path):
            os.remove(input_path)
        if os.path.exists(output_path):
            os.remove(output_path)
