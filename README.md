# AI Object Detection & Monitoring System

An intelligent computer vision application built using Python, YOLO11, OpenCV and Streamlit.

The system detects and tracks objects in images and videos and provides monitoring and analytics features through an interactive dashboard.

## Features

- **Live Webcam Detection:** Detect objects through a webcam.
- **Image Detection:** Upload images and identify objects.
- **Video Detection:** Process videos and detect objects frame by frame.
- **Object Tracking:** Track detected objects using unique IDs.
- **Restricted Area Detection:** Monitor objects entering a defined restricted zone.
- **Entry & Exit Monitoring:** Track people crossing a virtual line.
- **Object Analytics:** View object detection statistics and analytics.
- **Detection History:** Store and review detection records.

## Technologies Used

- Python
- YOLO11
- OpenCV
- Streamlit
- SQLite
- Pandas
- Plotly
- ByteTrack

## Project Structure

```text
AI_Object_Detection_System/
│
├── app.py
├── database.py
├── requirements.txt
├── yolo11n.pt
├── README.md
├── .gitignore
│
├── scripts/
│   ├── main.py
│   ├── image_detection.py
│   ├── video_detection.py
│   ├── object_tracking.py
│   ├── restricted_area.py
│   └── entry_exit.py
│
└── screenshots/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd AI_Object_Detection_System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

## Machine Learning Model

This project uses the YOLO11 Nano model (`yolo11n.pt`) for object detection.

## Future Improvements

- FastAPI backend integration.
- Cloud-based deployment.
- Advanced monitoring and reporting.
- Real-time notification system.
- Improved analytics dashboard.

## Author

**Bhavika Naranje**

BE – Artificial Intelligence and Machine Learning