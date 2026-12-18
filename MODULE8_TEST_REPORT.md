# ROADGUARD 360 - Module 8 Test Report

## Status

Final integration and bug-fixing checks completed without deleting existing project data.

## Working Features

- Unified Streamlit sidebar navigation across all modules
- YOLO model loading
- MP4, AVI and MOV upload handling
- OpenCV synthetic video reading
- YOLO prediction and annotated-frame generation
- Ultralytics tracking API with LAP support
- Person, vehicle and road-safety proximity logic
- Prototype risk score and alert display
- Demo and live monitoring mode controls
- Webcam open and release test
- SQLite incident storage and status records
- Simulated crash and confirmed SOS workflow
- OpenStreetMap map display
- Hospital search with unavailable-service handling
- OSRM route handling with estimated distance/time fallback
- Incident history and status updates
- Mobile-responsive CSS adjustments
- Shared dark navy, white and orange/red styling

## Validated Environment

- Python 3.15.2
- Streamlit 1.68.0
- Ultralytics 8.4.239
- OpenCV 5.1.0
- LAP 0.5.14

## Known Limitations

- YOLO counts are frame-level detections, not unique people or vehicles.
- The prototype risk score is not a validated crash prediction.
- SOS and crash features are simulated and do not contact emergency services.
- Speed estimates require known camera calibration and reliable vehicle tracking.
- Missing calibration displays `Speed unavailable - camera calibration required`.
- Public Overpass API access can return HTTP 429 rate-limit responses.
- OSRM is an estimate, not live ambulance routing or guaranteed travel time.
- The OpenCV live mode uses the server/laptop camera and is not a browser webcam SDK.

## Data Preservation

- Existing SQLite database preserved.
- Existing incident records and statuses were not deleted.
- Existing user videos were not deleted.
