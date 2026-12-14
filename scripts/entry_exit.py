import cv2
import csv
import os
from datetime import datetime
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam not found!")
    exit()

# Entry and exit counters
total_entries = 0
total_exits = 0

# Store previous positions of people
previous_positions = {}

# CSV file
csv_file = "entry_exit_logs.csv"

# Create CSV if it doesn't exist
if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Timestamp",
            "Tracking ID",
            "Movement"
        ])

print("Entry Exit Monitoring Started!")
print("Press Q to exit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    height, width = frame.shape[:2]

    # Vertical counting line
    line_x = width // 2

    # Track objects
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.5,
        verbose=False
    )

    result = results[0]

    # Draw counting line
    cv2.line(
        frame,
        (line_x, 0),
        (line_x, height),
        (0, 255, 255),
        3
    )

    # Process detected objects
    if result.boxes is not None and result.boxes.id is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        track_ids = result.boxes.id.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()

        for box, track_id, class_id in zip(
            boxes, track_ids, classes
        ):

            # Only track people
            if model.names[class_id] != "person":
                continue

            # Calculate centre of bounding box
            center_x = int((box[0] + box[2]) / 2)
            center_y = int((box[1] + box[3]) / 2)

            # Draw bounding box
            cv2.rectangle(
                frame,
                (int(box[0]), int(box[1])),
                (int(box[2]), int(box[3])),
                (0, 255, 0),
                2
            )

            # Display tracking ID
            cv2.putText(
                frame,
                f"Person ID: {track_id}",
                (int(box[0]), int(box[1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # Draw centre point
            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

            # Check previous position
            if track_id in previous_positions:

                previous_x = previous_positions[track_id]

                movement = None

                # Left to right = Entry
                if previous_x < line_x <= center_x:

                    total_entries += 1
                    movement = "ENTRY"

                # Right to left = Exit
                elif previous_x > line_x >= center_x:

                    total_exits += 1
                    movement = "EXIT"

                # Save event
                if movement:

                    timestamp = datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )

                    with open(
                        csv_file, "a", newline=""
                    ) as file:

                        writer = csv.writer(file)

                        writer.writerow([
                            timestamp,
                            track_id,
                            movement
                        ])

                    print(
                        f"Person {track_id}: {movement}"
                    )

            # Update previous position
            previous_positions[track_id] = center_x

    # Calculate occupancy
    occupancy = max(0, total_entries - total_exits)

    # Display statistics
    cv2.putText(
        frame,
        f"ENTRIES: {total_entries}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"EXITS: {total_exits}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"OCCUPANCY: {occupancy}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # Display output
    cv2.imshow(
        "AI People Entry Exit Monitoring",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("\nMonitoring Completed!")
print("Total Entries:", total_entries)
print("Total Exits:", total_exits)
print("Final Occupancy:", max(0, total_entries - total_exits))
print("Records saved in:", csv_file)