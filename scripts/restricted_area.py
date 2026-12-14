import cv2
import csv
import os
import time
from datetime import datetime
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam not found!")
    exit()

# Define restricted rectangular area
x1, y1 = 150, 100
x2, y2 = 500, 400

# Create event log
csv_file = "intrusion_logs.csv"

if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Time", "Tracking ID", "Event"])

# Store previously detected IDs
active_intrusions = set()

# Store total intrusion events
total_intrusions = 0

print("Restricted Area Monitoring Started!")
print("Press Q to exit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Perform object tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.5,
        verbose=False
    )

    result = results[0]

    # Draw restricted area
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        "RESTRICTED AREA",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    current_intrusions = set()

    if result.boxes is not None and result.boxes.id is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()

        for box, track_id, class_id in zip(boxes, ids, classes):

            # Only detect people
            if model.names[class_id] != "person":
                continue

            # Calculate center of bounding box
            center_x = int((box[0] + box[2]) / 2)
            center_y = int((box[1] + box[3]) / 2)

            # Check if center is inside restricted area
            inside = (
                x1 <= center_x <= x2 and
                y1 <= center_y <= y2
            )

            if inside:

                current_intrusions.add(track_id)

                cv2.putText(
                    frame,
                    "INTRUSION ALERT!",
                    (center_x, center_y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

                if track_id not in active_intrusions:

                    total_intrusions += 1

                    timestamp = datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )

                    with open(csv_file, "a", newline="") as file:

                        writer = csv.writer(file)

                        writer.writerow([
                            timestamp,
                            track_id,
                            "Restricted Area Entry"
                        ])

            # Draw object box
            color = (0, 0, 255) if inside else (0, 255, 0)

            cv2.rectangle(
                frame,
                (int(box[0]), int(box[1])),
                (int(box[2]), int(box[3])),
                color,
                2
            )

            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                color,
                -1
            )

            cv2.putText(
                frame,
                f"Person ID: {track_id}",
                (int(box[0]), int(box[1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    active_intrusions = current_intrusions

    # Display total events
    cv2.putText(
        frame,
        f"Total Intrusions: {total_intrusions}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    # Display warning
    if current_intrusions:

        cv2.putText(
            frame,
            "WARNING: RESTRICTED ENTRY",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow("Restricted Area Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Monitoring stopped!")
print("Total intrusion events:", total_intrusions)
print("Logs saved in:", csv_file)