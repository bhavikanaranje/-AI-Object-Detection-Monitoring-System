import tempfile
import os
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av
import threading
import streamlit as st
import cv2
import pandas as pd
import plotly.express as px
from datetime import datetime
from ultralytics import YOLO
from PIL import Image
from collections import Counter
from io import BytesIO
from database import (
    save_detection,
    get_all_detections,
    save_monitoring_event,
    get_monitoring_events
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Object Detection System",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# LOAD YOLO MODEL
# ==========================================

@st.cache_resource
def load_model():

    try:
        model = YOLO("yolo11n.pt")
        return model

    except Exception as error:

        st.error(f"Unable to load YOLO model: {error}")

        st.stop()


model = load_model()


model = load_model()
class ObjectDetectionProcessor(VideoProcessorBase):

    def __init__(self):
        self.model = model
        self.lock = threading.Lock()
        self.object_counts = {}

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        with self.lock:

            results = self.model(
                img,
                conf=0.5,
                verbose=False
            )

            result = results[0]

            output = result.plot()

            counts = {}

            for box in result.boxes:

                class_id = int(box.cls[0])
                name = self.model.names[class_id]

                counts[name] = counts.get(name, 0) + 1

            self.object_counts = counts

        return av.VideoFrame.from_ndarray(
            output,
            format="bgr24"
        )


# ==========================================
# CUSTOM DASHBOARD DESIGN
# ==========================================

st.title("🤖 AI Object Detection & Monitoring System")

st.markdown(
    "An intelligent computer vision application powered by YOLO11."
)

st.divider()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🤖 AI Vision System")

st.sidebar.markdown("Computer Vision Dashboard")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Live Webcam Detection",
        "Image Detection",
        "Video Detection",
        "Object Tracking",
        "Restricted Area Detection",
        "Entry & Exit Monitoring",
        "Monitoring Event History",
        "Monitoring Analytics",
        "Object Analytics",
        "Detection History",
        "About Project"
    ]
)


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.header("System Overview")

    data = get_all_detections()

    total_detections = len(data)

    unique_objects = len(set(row[3] for row in data)) if data else 0

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Detections",
        total_detections
    )

    col2.metric(
        "Unique Objects",
        unique_objects
    )

    col3.metric(
        "AI Model",
        "YOLO11n"
    )

    st.divider()

    st.subheader("Available Features")

    col1, col2 = st.columns(2)

    with col1:

        st.info("📷 Image Object Detection")

        st.info("📊 Object Analytics")

        st.info("📁 Detection History")

    with col2:

        st.info("🎯 Confidence Score Analysis")

        st.info("📈 Data Visualization")

        st.info("💾 Database Integration")

    st.divider()

    st.subheader("Recent Detection Records")

    if data:

        recent_df = pd.DataFrame(
            data,
            columns=[
                "ID",
                "Image Name",
                "Object",
                "Confidence",
                "Detection Time"
            ]
        )

        st.dataframe(
            recent_df.head(10),
            use_container_width=True
        )

    else:

        st.info(
            "No detection records available. "
            "Start by uploading an image."
        )


# ==========================================
# LIVE WEBCAM DETECTION
# ==========================================

elif page == "Live Webcam Detection":

    st.header("Live Webcam Object Detection")

    st.write(
        "Real-time object detection using YOLO11 and OpenCV."
    )

    webrtc_ctx = webrtc_streamer(
        key="object-detection",
        video_processor_factory=ObjectDetectionProcessor,
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]}
            ]
        },
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    if webrtc_ctx.video_processor:

        counts = webrtc_ctx.video_processor.object_counts

        st.subheader("Live Object Statistics")

        if counts:

            cols = st.columns(min(len(counts), 4))

            for index, (name, count) in enumerate(counts.items()):

                with cols[index % len(cols)]:

                    st.metric(name, count)

        else:

            st.info("Waiting for object detection...")

# ==========================================
# VIDEO DETECTION PAGE
# ==========================================

elif page == "Video Detection":

    st.header("🎬 Video Object Detection")

    st.write(
        "Upload a video and detect objects using YOLO11."
    )

    uploaded_video = st.file_uploader(
        "Upload your video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button("🚀 Start Video Detection"):

            with st.spinner("Processing video..."):

                # Save uploaded video temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_input:

                    temp_input.write(
                        uploaded_video.getvalue()
                    )

                    input_path = temp_input.name

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():

                    st.error("Unable to open video.")

                    os.remove(input_path)

                    st.stop()

                # Get video properties
                fps = cap.get(cv2.CAP_PROP_FPS)

                width = int(
                    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                )

                height = int(
                    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if fps <= 0:
                    fps = 25

                # Create output video
                output_path = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ).name

                fourcc = cv2.VideoWriter_fourcc(
                    *"mp4v"
                )

                out = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )

                object_counts = Counter()

                progress_bar = st.progress(0)

                status_text = st.empty()

                frame_number = 0

                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    # YOLO detection
                    results = model.predict(
                        frame,
                        conf=0.5,
                        verbose=False
                    )

                    result = results[0]

                    # Draw bounding boxes
                    annotated = result.plot()

                    # Count detected objects
                    for box in result.boxes:

                        class_id = int(box.cls[0])

                        name = model.names[class_id]

                        object_counts[name] += 1

                    # Save processed frame
                    out.write(annotated)

                    frame_number += 1

                    if total_frames > 0:

                        progress = min(
                            frame_number / total_frames,
                            1.0
                        )

                        progress_bar.progress(progress)

                    status_text.write(
                        f"Processing frame {frame_number}"
                    )

                cap.release()
                out.release()

                os.remove(input_path)

                progress_bar.progress(1.0)

                status_text.success(
                    "Video processing completed!"
                )

                # Display results
                st.subheader("Detection Statistics")

                total_objects = sum(
                    object_counts.values()
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Total Detections Across Frames",
                    total_objects
                )

                col2.metric(
                    "Unique Object Classes",
                    len(object_counts)
                )

                if object_counts:

                    count_df = pd.DataFrame(
                        list(object_counts.items()),
                        columns=["Object", "Count"]
                    )

                    st.dataframe(
                        count_df,
                        use_container_width=True
                    )

                    fig = px.bar(
                        count_df,
                        x="Object",
                        y="Count",
                        title="Object Detection Frequency"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                else:

                    st.warning("No objects detected.")

                # Display processed video
                st.subheader("Processed Video")

                with open(output_path, "rb") as video_file:

                    video_bytes = video_file.read()

                st.video(video_bytes)

                st.download_button(
                    "⬇️ Download Processed Video",
                    data=video_bytes,
                    file_name="detected_video.mp4",
                    mime="video/mp4"
                )

                os.remove(output_path)  

# ==========================================
# OBJECT TRACKING PAGE
# ==========================================

elif page == "Object Tracking":

    st.header("🎯 AI Object Tracking System")

    st.write(
        "Track individual objects across video frames "
        "using YOLO11 and ByteTrack."
    )

    uploaded_video = st.file_uploader(
        "Upload a video for object tracking",
        type=["mp4", "avi", "mov", "mkv"],
        key="tracking_video"
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button("🚀 Start Object Tracking"):

            with st.spinner("Tracking objects..."):

                # Save uploaded video
                extension = os.path.splitext(
                    uploaded_video.name
                )[1]

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=extension
                ) as temp_file:

                    temp_file.write(
                        uploaded_video.getvalue()
                    )

                    input_path = temp_file.name

                # Open video
                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():

                    st.error("Unable to open video.")

                    os.remove(input_path)

                    st.stop()

                # Video properties
                fps = cap.get(cv2.CAP_PROP_FPS)

                width = int(
                    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                )

                height = int(
                    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if fps <= 0:
                    fps = 25

                # Output video
                output_path = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ).name

                fourcc = cv2.VideoWriter_fourcc(
                    *"mp4v"
                )

                out = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )

                # Tracking statistics
                unique_ids = set()
                object_types = Counter()

                progress_bar = st.progress(0)

                status_text = st.empty()

                frame_number = 0

                # Process frames
                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    # YOLO + ByteTrack
                    results = model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        conf=0.5,
                        verbose=False
                    )

                    result = results[0]

                    # Draw tracking boxes and IDs
                    annotated = result.plot()

                    # Extract tracking information
                    if (
                        result.boxes is not None
                        and result.boxes.id is not None
                    ):

                        track_ids = (
                            result.boxes.id
                            .int()
                            .cpu()
                            .tolist()
                        )

                        classes = (
                            result.boxes.cls
                            .int()
                            .cpu()
                            .tolist()
                        )

                        for track_id, class_id in zip(
                            track_ids, classes
                        ):

                            unique_ids.add(track_id)

                            object_name = model.names[class_id]

                            object_types[object_name] += 1

                    # Save frame
                    out.write(annotated)

                    frame_number += 1

                    if total_frames > 0:

                        progress = min(
                            frame_number / total_frames,
                            1.0
                        )

                        progress_bar.progress(progress)

                    status_text.write(
                        f"Processing frame: {frame_number}"
                    )

                cap.release()
                out.release()

                os.remove(input_path)

                progress_bar.progress(1.0)

                status_text.success(
                    "Object tracking completed!"
                )

                # Tracking statistics
                st.subheader("Tracking Statistics")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Unique Tracking IDs",
                    len(unique_ids)
                )

                col2.metric(
                    "Object Classes",
                    len(object_types)
                )

                col3.metric(
                    "Frames Processed",
                    frame_number
                )

                # Object distribution
                if object_types:

                    st.subheader("Object Tracking Distribution")

                    tracking_df = pd.DataFrame(
                        list(object_types.items()),
                        columns=["Object", "Frame Detections"]
                    )

                    st.dataframe(
                        tracking_df,
                        use_container_width=True
                    )

                    fig = px.bar(
                        tracking_df,
                        x="Object",
                        y="Frame Detections",
                        title="Object Detection Frequency"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                # Display processed video
                st.subheader("Processed Tracking Video")

                with open(output_path, "rb") as video_file:

                    video_bytes = video_file.read()

                st.video(video_bytes)

                st.download_button(
                    "⬇️ Download Tracking Video",
                    data=video_bytes,
                    file_name="object_tracking.mp4",
                    mime="video/mp4"
                )

                os.remove(output_path)  

# ==========================================
# RESTRICTED AREA DETECTION PAGE
# ==========================================

elif page == "Restricted Area Detection":

    st.header("🚨 Restricted Area Monitoring")

    st.write(
        "Detect people entering a restricted area "
        "using YOLO11 and ByteTrack."
    )

    uploaded_video = st.file_uploader(
        "Upload a video for restricted area monitoring",
        type=["mp4", "avi", "mov", "mkv"],
        key="restricted_video"
    )

    if uploaded_video:

        st.video(uploaded_video)

        st.subheader("Restricted Zone Settings")

        zone_position = st.slider(
            "Restricted zone horizontal position (%)",
            min_value=10,
            max_value=70,
            value=35
        )

        zone_width = st.slider(
            "Restricted zone width (%)",
            min_value=10,
            max_value=60,
            value=30
        )

        zone_top = st.slider(
            "Restricted zone top (%)",
            min_value=0,
            max_value=70,
            value=20
        )

        zone_height = st.slider(
            "Restricted zone height (%)",
            min_value=10,
            max_value=70,
            value=50
        )

        if st.button(
            "🚀 Start Restricted Area Monitoring",
            type="primary"
        ):

            with st.spinner(
                "Analysing video for restricted-area entry..."
            ):

                # Save uploaded video

                extension = os.path.splitext(
                    uploaded_video.name
                )[1]

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=extension
                ) as temp_file:

                    temp_file.write(
                        uploaded_video.getvalue()
                    )

                    input_path = temp_file.name

                # Initialize monitoring variables

                total_intrusions = 0
                intrusion_logs = []
                active_intrusions = set()
                frame_number = 0

                # Open uploaded video   

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():

                    st.error("Unable to open video."
                             " Please upload a valid video file.")
                    cap.release()
                    if os.path.exists(input_path):
                        os.remove(input_path)
                    st.stop()

                # Video properties

                fps = cap.get(cv2.CAP_PROP_FPS)

                width = int(
                    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                )

                height = int(
                    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )
                if width <= 0 or height <= 0:

                 st.error("Invalid video dimensions.")
                 cap.release()

                if os.path.exists(input_path):
                  os.remove(input_path) 
                  st.stop()

                if total_frames <= 0:
                    st.error("The uploaded video contains no readable frames.")
                    cap.release()

                if os.path.exists(input_path):
                    os.remove(input_path)
                    st.stop()
                
                if fps <= 0:
                    fps = 25

                # Define restricted zone

                x1 = int(width * zone_position / 100)

                x2 = int(
                    width * (zone_position + zone_width) / 100
                )

                y1 = int(height * zone_top / 100)

                y2 = int(
                    height * (zone_top + zone_height) / 100
                )

                x2 = min(x2, width - 1)
                y2 = min(y2, height - 1)

                # Output video

                output_path = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ).name

                fourcc = cv2.VideoWriter_fourcc(
                    *"mp4v"
                )

                out = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )

                

                # Process video

                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    results = model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        conf=0.5,
                        verbose=False
                    )

                    result = results[0]

                    # Draw restricted zone

                    overlay = frame.copy()

                    cv2.rectangle(
                        overlay,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        -1
                    )

                    frame = cv2.addWeighted(
                        overlay,
                        0.15,
                        frame,
                        0.85,
                        0
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        3
                    )

                    cv2.putText(
                        frame,
                        "RESTRICTED AREA",
                        (x1, max(y1 - 10, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                    current_intrusions = set()

                    # Process tracked people

                    if (
                        result.boxes is not None
                        and result.boxes.id is not None
                    ):

                        boxes = result.boxes.xyxy.cpu().numpy()

                        track_ids = (
                            result.boxes.id
                            .int()
                            .cpu()
                            .tolist()
                        )

                        classes = (
                            result.boxes.cls
                            .int()
                            .cpu()
                            .tolist()
                        )

                        for box, track_id, class_id in zip(
                            boxes, track_ids, classes
                        ):

                            # Only detect people

                            if model.names[class_id] != "person":
                                continue

                            center_x = int(
                                (box[0] + box[2]) / 2
                            )

                            center_y = int(
                                (box[1] + box[3]) / 2
                            )

                            # Check restricted zone

                            inside = (
                                x1 <= center_x <= x2
                                and y1 <= center_y <= y2
                            )

                            color = (
                                (0, 0, 255)
                                if inside
                                else (0, 255, 0)
                            )

                            cv2.rectangle(
                                frame,
                                (
                                    int(box[0]),
                                    int(box[1])
                                ),
                                (
                                    int(box[2]),
                                    int(box[3])
                                ),
                                color,
                                2
                            )

                            cv2.putText(
                                frame,
                                f"Person ID: {track_id}",
                                (
                                    int(box[0]),
                                    max(int(box[1]) - 10, 20)
                                ),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                color,
                                2
                            )

                            if inside:

                                current_intrusions.add(track_id)

                                cv2.putText(
                                    frame,
                                    "INTRUSION ALERT!",
                                    (
                                        center_x,
                                        max(center_y - 20, 20)
                                    ),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7,
                                    (0, 0, 255),
                                    2
                                )

                                # Record new entry only once

                                if track_id not in active_intrusions:

                                    total_intrusions += 1

                                    timestamp = datetime.now().strftime(
                                        "%Y-%m-%d %H:%M:%S"
                                    )

                                    intrusion_logs.append({
                                        "Time": timestamp,
                                        "Tracking ID": track_id,
                                        "Event": "Restricted Area Entry"
                                    })

                                    # Save intrusion event in SQLite

                                    save_monitoring_event(
                                        event_type="Restricted Area Entry",
                                        object_id=track_id,
                                        object_name="person",
                                        details="Person entered the restricted zone"
                                    )

                    # Update active IDs
                    active_intrusions = current_intrusions

                    # Display intrusion count
                    cv2.putText(
                        frame,
                        f"Total Intrusions: {total_intrusions}",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                    # Save processed frame
                    out.write(frame)

                    frame_number += 1

                    if total_frames > 0:
                        progress_bar.progress(
                            min(frame_number / total_frames, 1.0)
                        )

                    status_text.write(
                        f"Processing frame {frame_number}"
                    )


                # Release video resources

                cap.release()
                out.release()

                if os.path.exists(input_path):
                    os.remove(input_path)

                progress_bar.progress(1.0)

                status_text.success(
                    "Restricted area monitoring completed!"
                )
                # Display results
                st.subheader("Monitoring Statistics")
                col1, col2 = st.columns(2)
                col1.metric(
                        "Total Intrusion Events",
                            total_intrusions )
                col2.metric(
                        "Frames Processed",
                            frame_number )



               

# ==========================================
# ENTRY & EXIT MONITORING PAGE
# ==========================================
  # ==========================================
# ENTRY & EXIT MONITORING PAGE
# ==========================================

elif page == "Entry & Exit Monitoring":

    import cv2
    import tempfile
    import os
    import streamlit as st
    from ultralytics import YOLO

    st.header("🚶 Entry & Exit Monitoring")

    st.write(
        "Monitor people entering and leaving an area "
        "using YOLO11 object detection and tracking."
    )

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov"]
    )

    line_position = st.slider(
        "Adjust Virtual Line Position",
        min_value=10,
        max_value=90,
        value=50
    )

    if uploaded_video is not None:

        if st.button("Start Entry & Exit Monitoring"):

            temp_input = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            )

            temp_input.write(uploaded_video.read())
            temp_input.close()

            cap = cv2.VideoCapture(temp_input.name)

            model = YOLO("yolo11n.pt")

            previous_positions = {}
            counted_ids = set()

            entry_count = 0
            exit_count = 0

            frame_placeholder = st.empty()

            entry_placeholder = st.empty()
            exit_placeholder = st.empty()

            progress = st.progress(0)

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_number = 0

            while cap.isOpened():

                ret, frame = cap.read()

                if not ret:
                    break

                frame_number += 1

                height, width = frame.shape[:2]

                line_y = int(height * line_position / 100)

                results = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    verbose=False
                )

                cv2.line(
                    frame,
                    (0, line_y),
                    (width, line_y),
                    (0, 255, 255),
                    3
                )

                if results[0].boxes is not None:

                    boxes = results[0].boxes

                    if boxes.id is not None:

                        ids = boxes.id.cpu().numpy().astype(int)
                        coordinates = boxes.xyxy.cpu().numpy()

                        for track_id, box in zip(ids, coordinates):

                            x1, y1, x2, y2 = map(int, box)

                            center_y = (y1 + y2) // 2

                            cv2.rectangle(
                                frame,
                                (x1, y1),
                                (x2, y2),
                                (0, 255, 0),
                                2
                            )

                            cv2.putText(
                                frame,
                                f"Person ID: {track_id}",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 0),
                                2
                            )

                            if track_id in previous_positions:

                                previous_y = previous_positions[track_id]

                                if track_id not in counted_ids:

                                    if previous_y > line_y and center_y <= line_y:
                                        entry_count += 1
                                        counted_ids.add(track_id)

                                    elif previous_y < line_y and center_y >= line_y:
                                        exit_count += 1
                                        counted_ids.add(track_id)

                            previous_positions[track_id] = center_y

                cv2.putText(
                    frame,
                    f"Entries: {entry_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Exits: {exit_count}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

                frame_placeholder.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    channels="RGB"
                )

                entry_placeholder.metric("Total Entries", entry_count)
                exit_placeholder.metric("Total Exits", exit_count)

                if total_frames > 0:
                    progress.progress(
                        min(frame_number / total_frames, 1.0)
                    )

            cap.release()
            os.remove(temp_input.name)

            st.success("Entry & Exit Monitoring Completed!")

            st.metric("Final Entry Count", entry_count)
            st.metric("Final Exit Count", exit_count)                           
# 
# IMAGE DETECTION PAGE
# ==========================================

elif page == "Image Detection":

    st.header("📷 Image Object Detection")

    st.write(
        "Upload an image and let YOLO11 identify objects."
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file:

        image = Image.open(
            BytesIO(uploaded_file.getvalue())
        ).convert("RGB")

        st.subheader("Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

        if st.button(
            "🚀 Detect Objects",
            type="primary"
        ):

            with st.spinner("Analysing image..."):

                results = model.predict(
                    image,
                    conf=0.5,
                    verbose=False
                )

                result = results[0]

                # Draw bounding boxes

                annotated = result.plot()

                annotated = cv2.cvtColor(
                    annotated,
                    cv2.COLOR_BGR2RGB
                )

                st.success("Object detection completed!")

                st.subheader("Detection Results")

                st.image(
                    annotated,
                    use_container_width=True
                )

                # Count objects

                object_counts = Counter()

                detection_data = []

                for box in result.boxes:

                    class_id = int(box.cls[0])

                    confidence = float(box.conf[0])

                    object_name = model.names[class_id]

                    confidence_percent = round(
                        confidence * 100, 2
                    )

                    object_counts[object_name] += 1

                    detection_data.append({

                        "Object": object_name,

                        "Confidence (%)": confidence_percent

                    })

                    # Save in SQLite database

                    save_detection(
                        uploaded_file.name,
                        object_name,
                        confidence_percent
                    )

                # Display statistics

                total_objects = sum(
                    object_counts.values()
                )

                unique_classes = len(object_counts)

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Objects",
                    total_objects
                )

                col2.metric(
                    "Unique Classes",
                    unique_classes
                )

                col3.metric(
                    "Model",
                    "YOLO11n"
                )

                st.divider()

                # Object count table

                st.subheader("Object Counts")

                if object_counts:

                    count_df = pd.DataFrame(
                        list(object_counts.items()),
                        columns=["Object", "Count"]
                    )

                    st.dataframe(
                        count_df,
                        use_container_width=True
                    )

                    # Object distribution chart

                    st.subheader("Object Distribution")

                    fig = px.bar(
                        count_df,
                        x="Object",
                        y="Count",
                        title="Detected Objects",
                        text="Count"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    # Confidence score table

                    st.subheader("Confidence Scores")

                    confidence_df = pd.DataFrame(
                        detection_data
                    )

                    st.dataframe(
                        confidence_df,
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "No objects detected in this image."
                    )

                # Download processed image

                output_image = Image.fromarray(annotated)

                image_buffer = BytesIO()

                output_image.save(
                    image_buffer,
                    format="JPEG"
                )

                st.download_button(
                    label="Download Detected Image",
                    data=image_buffer.getvalue(),
                    file_name="detected_image.jpg",
                    mime="image/jpeg"
                )


# ==========================================
# OBJECT ANALYTICS PAGE
# ==========================================

# ==========================================
# ADVANCED OBJECT ANALYTICS
# ==========================================

elif page == "Object Analytics":

    st.header("📊 Advanced AI Analytics Dashboard")

    st.write(
        "Analyse object detection patterns, "
        "confidence scores and detection trends."
    )

    # Fetch database records
    data = get_all_detections()

    if data:

        df = pd.DataFrame(
            data,
            columns=[
                "ID",
                "Image Name",
                "Object",
                "Confidence",
                "Detection Time"
            ]
        )

        # Convert timestamp
        df["Detection Time"] = pd.to_datetime(
            df["Detection Time"],
            errors="coerce"
        )

        # ==================================
        # MAIN STATISTICS
        # ==================================

        st.subheader("Detection Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Detections",
            len(df)
        )

        col2.metric(
            "Unique Objects",
            df["Object"].nunique()
        )

        col3.metric(
            "Images Analysed",
            df["Image Name"].nunique()
        )

        col4.metric(
            "Average Confidence",
            f"{df['Confidence'].mean():.2f}%"
        )

        st.divider()

        # ==================================
        # OBJECT DISTRIBUTION
        # ==================================

        st.subheader("Object Distribution")

        object_frequency = (
            df["Object"]
            .value_counts()
            .reset_index()
        )

        object_frequency.columns = [
            "Object",
            "Count"
        ]

        fig1 = px.pie(
            object_frequency,
            names="Object",
            values="Count",
            title="Distribution of Detected Objects",
            hole=0.4
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

        # ==================================
        # OBJECT FREQUENCY
        # ==================================

        st.subheader("Most Frequently Detected Objects")

        fig2 = px.bar(
            object_frequency,
            x="Object",
            y="Count",
            color="Object",
            text="Count",
            title="Object Detection Frequency"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        # ==================================
        # CONFIDENCE ANALYSIS
        # ==================================

        st.subheader("Confidence Score Analysis")

        fig3 = px.histogram(
            df,
            x="Confidence",
            nbins=15,
            title="Confidence Score Distribution",
            labels={
                "Confidence": "Confidence Percentage"
            }
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )

        # ==================================
        # DAILY DETECTION TRENDS
        # ==================================

        st.subheader("Daily Detection Trends")

        trend_df = df.dropna(
            subset=["Detection Time"]
        ).copy()

        if not trend_df.empty:

            trend_df["Date"] = (
                trend_df["Detection Time"].dt.date
            )

            daily_stats = (
                trend_df.groupby("Date")
                .size()
                .reset_index(name="Detections")
            )

            fig4 = px.line(
                daily_stats,
                x="Date",
                y="Detections",
                markers=True,
                title="Daily Object Detection Activity"
            )

            st.plotly_chart(
                fig4,
                use_container_width=True
            )

        else:

            st.info("No valid timestamps available.")

        # ==================================
        # IMAGE-WISE ANALYSIS
        # ==================================

        st.subheader("Image-wise Detection Analysis")

        image_stats = (
            df.groupby("Image Name")
            .agg(
                Total_Objects=("Object", "count"),
                Average_Confidence=("Confidence", "mean")
            )
            .reset_index()
        )

        image_stats["Average_Confidence"] = (
            image_stats["Average_Confidence"].round(2)
        )

        st.dataframe(
            image_stats,
            use_container_width=True
        )

        # ==================================
        # FILTER DATA
        # ==================================

        st.subheader("Filter Detection Records")

        selected_objects = st.multiselect(
            "Select Object Categories",
            options=sorted(df["Object"].unique()),
            default=sorted(df["Object"].unique())
        )

        filtered_df = df[
            df["Object"].isin(selected_objects)
        ]

        st.write(
            f"Showing {len(filtered_df)} detection records."
        )

        st.dataframe(
            filtered_df,
            use_container_width=True
        )

        # ==================================
        # DOWNLOAD REPORT
        # ==================================

        st.subheader("Download Analytics Report")

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Analytics CSV",
            data=csv_data,
            file_name="AI_Analytics_Report.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "No detection records found. "
            "Upload images and perform object detection first."
        )


# ==========================================
# MONITORING EVENT HISTORY PAGE
# ==========================================

elif page == "Monitoring Event History":

    st.header("🚨 Monitoring Event History")

    st.write(
        "View all permanently stored monitoring "
        "and restricted-area events."
    )

    events = get_monitoring_events()

    if events:

        columns = [
            "ID",
            "Event Type",
            "Object ID",
            "Object Name",
            "Details",
            "Event Time"
        ]

        event_df = pd.DataFrame(
            events,
            columns=columns
        )

        # Metrics
        col1, col2 = st.columns(2)

        col1.metric(
            "Total Monitoring Events",
            len(event_df)
        )

        col2.metric(
            "Restricted Area Entries",
            len(
                event_df[
                    event_df["Event Type"]
                    == "Restricted Area Entry"
                ]
            )
        )

        st.subheader("All Recorded Events")

        st.dataframe(
            event_df,
            use_container_width=True
        )

        # Event type filter
        event_types = event_df["Event Type"].unique()

        selected_type = st.selectbox(
            "Filter by Event Type",
            ["All"] + list(event_types)
        )

        if selected_type != "All":

            filtered_df = event_df[
                event_df["Event Type"] == selected_type
            ]

        else:

            filtered_df = event_df

        st.subheader("Filtered Events")

        st.dataframe(
            filtered_df,
            use_container_width=True
        )

        # Download CSV
        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Event History",
            csv_data,
            "monitoring_event_history.csv",
            "text/csv"
        )

        # Clear history
        if st.button(
            "Clear Monitoring Event History",
            type="secondary"
        ):

            from database import clear_monitoring_events

            clear_monitoring_events()

            st.success("Monitoring history cleared!")

            st.rerun()

    else:

        st.info(
            "No monitoring events recorded yet. "
            "Run Restricted Area Detection first."
        )

# ==========================================
# MONITORING ANALYTICS
# ==========================================

elif page == "Monitoring Analytics":

    st.header("📊 Monitoring Analytics Dashboard")

    events = get_monitoring_events()

    if events:

        columns = [
            "ID",
            "Event Type",
            "Object ID",
            "Object Name",
            "Details",
            "Event Time"
        ]

        df = pd.DataFrame(events, columns=columns)

        # Convert timestamps
        df["Event Time"] = pd.to_datetime(
            df["Event Time"],
            errors="coerce"
        )

        # Metrics
        total_events = len(df)

        total_entries = len(
            df[df["Event Type"] == "ENTRY"]
        )

        total_exits = len(
            df[df["Event Type"] == "EXIT"]
        )

        total_intrusions = len(
            df[
                df["Event Type"]
                .str.contains("Restricted Area", case=False, na=False)
            ]
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Events", total_events)
        col2.metric("Entries", total_entries)
        col3.metric("Exits", total_exits)
        col4.metric("Intrusions", total_intrusions)

        # Entry vs Exit chart
        st.subheader("Entry vs Exit Analysis")

        movement_df = pd.DataFrame({
            "Movement": ["ENTRY", "EXIT"],
            "Count": [total_entries, total_exits]
        })

        fig1 = px.bar(
            movement_df,
            x="Movement",
            y="Count",
            color="Movement",
            title="People Entry and Exit Comparison"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

        # Event distribution
        st.subheader("Event Distribution")

        event_counts = df["Event Type"].value_counts().reset_index()

        event_counts.columns = ["Event Type", "Count"]

        fig2 = px.pie(
            event_counts,
            names="Event Type",
            values="Count",
            title="Monitoring Event Distribution"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        # Activity over time
        st.subheader("Monitoring Activity Over Time")

        time_df = df.dropna(subset=["Event Time"]).copy()

        if not time_df.empty:

            time_df["Date"] = (
                time_df["Event Time"].dt.date
            )

            daily_counts = (
                time_df.groupby("Date")
                .size()
                .reset_index(name="Events")
            )

            fig3 = px.line(
                daily_counts,
                x="Date",
                y="Events",
                markers=True,
                title="Daily Monitoring Events"
            )

            st.plotly_chart(
                fig3,
                use_container_width=True
            )

        else:

            st.info("No valid timestamps available.")

    else:

        st.info(
            "No monitoring data available. "
            "Run your monitoring modules first."
        )        

# ==========================================
# DETECTION HISTORY PAGE
# ==========================================

elif page == "Detection History":

    st.header("📁 Detection History")

    data = get_all_detections()

    if data:

        df = pd.DataFrame(
            data,
            columns=[
                "ID",
                "Image Name",
                "Object",
                "Confidence",
                "Detection Time"
            ]
        )

        st.metric(
            "Total Recorded Detections",
            len(df)
        )

        st.divider()

        st.subheader("All Detection Records")

        st.dataframe(
            df,
            use_container_width=True
        )

        # Download CSV

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Detection History",
            data=csv_data,
            file_name="detection_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No detection records available yet."
        )


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.header("ℹ️ About This Project")

    st.write("""
    ## Real-Time Object Detection & Monitoring System

    This project uses Artificial Intelligence and Computer Vision
    to identify and analyse objects in images and videos.

    ### Technologies Used

    - Python
    - YOLO11
    - OpenCV
    - PyTorch
    - Streamlit
    - Pandas
    - Plotly
    - SQLite
    - NumPy

    ### Main Features

    - Object Detection
    - Object Counting
    - Confidence Score Analysis
    - Image Processing
    - Video Processing
    - Object Tracking
    - Restricted Area Detection
    - Entry and Exit Monitoring
    - Detection History
    - Data Analytics

    ### Project Objective

    To develop an intelligent computer vision system
    capable of detecting, tracking and analysing objects
    through AI-powered technologies.
    """)

    st.success(
        "Developed as an Artificial Intelligence "
        "& Machine Learning engineering project."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "AI Object Detection & Monitoring System | "
    "Powered by YOLO11 and Streamlit"
)