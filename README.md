🚦 ROADGUARD 360

AI-Powered Road Safety and Emergency Response System

Tagline: Predict the Danger. Prevent the Crash. Save the Life.

📌 Project Overview

ROADGUARD 360 is an AI-powered road safety prototype designed to improve road awareness, identify potential dangers, protect vulnerable road users, and support emergency response.

The system uses computer vision and intelligent monitoring to analyze traffic videos, identify road users, highlight potential road risks, and provide emergency incident management features.

It aims to address three major road safety challenges:

- Safer speeds on rural roads and highways.
- Protection of two-wheeler riders and pedestrians.
- Faster emergency response after road accidents.

🎯 Problem Statement

Road accidents are a major public safety concern. Over-speeding, unsafe interactions between vehicles and pedestrians, and delays in emergency response can increase the risk and consequences of road crashes.

Traditional road safety systems may not provide an integrated approach to identifying potential hazards and organizing emergency incident information.

ROADGUARD 360 explores an integrated, AI-assisted approach to these challenges.

💡 Proposed Solution

ROADGUARD 360 combines AI-based object detection, road danger analysis, speed estimation, and emergency response features in a single web application.

✨ Key Features

1. AI Road Object Detection

- Upload recorded traffic videos.
- Detect road objects using YOLO.
- Display detected objects with bounding boxes.
- Analyze traffic scenes.

2. Road Danger Intelligence

- Analyze detected road users.
- Identify potential proximity-related risks.
- Generate road safety warnings and risk indicators.

3. Crash Detection & Emergency SOS

- Simulate crash incidents.
- Generate incident information and severity details.
- Provide an SOS interface.
- Store incident records for review.

4. Hospital Finder & Emergency Map

- Search for nearby hospitals using OpenStreetMap-based services.
- Display available hospital locations on a map.
- Support emergency location awareness.

Hospital availability depends on external map services and internet connectivity.

5. Live Road Monitoring

- Provide a webcam-based monitoring interface.
- Support live object detection where the camera and required dependencies are available.

6. Smart Speed & Road Safety

- Provide a framework for vehicle speed estimation.
- Support speed-related warnings when camera calibration is available.

7. Incident History

- Maintain incident records.
- Review previously recorded incidents.

🛠️ Technology Stack

Technology| Purpose
Python| Main programming language
Streamlit| Web application interface
YOLOv8n| Object detection
OpenCV| Video processing
SQLite| Incident data storage
Pandas| Data processing
Pillow| Image processing
OpenStreetMap| Map and hospital data

🏗️ Project Structure

ROADGUARD360/
│
├── app.py
├── legacy_app.py
├── requirement.txt
├── yolov8n.pt
├── .gitignore
├── README.md
│
├── pages/
│   ├── __init__.py
│   ├── about.py
│   ├── detection.py
│   ├── history.py
│   ├── home.py
│   ├── hospital_search.py
│   ├── hospitals.py
│   ├── intelligence.py
│   ├── shared.py
│   ├── sos.py
│   └── video_processing.py
│
└── tests/
    ├── test_hospital_search.py
    ├── test_sos_storage.py
    └── test_video_processing.py

⚙️ Installation & Setup

Step 1: Clone the repository

git clone https://github.com/nivedithakamishetty/ROADGUARD-360.git

Step 2: Navigate to the project directory

cd ROADGUARD-360

Step 3: Install dependencies

pip install -r requirement.txt

Step 4: Run the application

python -m streamlit run app.py

Step 5: Open the application

Streamlit will provide a local URL in the terminal. Open that URL in your browser.

🚀 How to Use

1. Launch the ROADGUARD 360 application.
2. Open the AI detection section.
3. Upload a recorded traffic video.
4. Run object detection and view the results.
5. Explore road danger intelligence and safety warnings.
6. Test the crash simulation and SOS interface.
7. Explore hospital search and emergency map features.
8. Review incident history.

🧪 Testing

The project includes test files for:

- Video processing.
- Hospital search.
- SOS incident storage.

Run tests using:

python -m pytest tests/

⚠️ Current Prototype Limitations

- Uploaded-video analysis is retrospective and does not itself prevent an accident in real time.
- Speed estimation requires suitable camera calibration.
- Proximity-based risk analysis is an indicator, not a confirmed collision prediction.
- Crash detection and SOS functionality are prototype/simulation features and do not automatically contact emergency services.
- Hospital information depends on external map services and may be temporarily unavailable.
- The system requires further real-world testing and validation before deployment.

🔮 Future Enhancements

- Real-time roadside camera integration.
- Improved vehicle tracking and speed estimation.
- More reliable crash detection using real-world data.
- Integration with authorized emergency response services.
- Improved hospital routing and location services.
- Mobile application support.
- Advanced AI-based road risk prediction.

🌍 Social Impact

ROADGUARD 360 aims to contribute towards:

- Safer roads and highways.
- Better protection for pedestrians and two-wheeler riders.
- Improved road hazard awareness.
- More organized emergency incident information.
- A safer transportation ecosystem.

👩‍💻 Project Information

Project Name: ROADGUARD 360

Domain: Artificial Intelligence | Road Safety | Computer Vision

Project Type: AI-Powered Web Application Prototype

Repository: "ROADGUARD 360 on GitHub" (https://github.com/nivedithakamishetty/ROADGUARD-360)

---

ROADGUARD 360 — Predict the Danger. Prevent the Crash. Save the Life. 🚦