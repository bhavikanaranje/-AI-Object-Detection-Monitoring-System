import cv2
from ultralytics import YOLO
from collections import Counter
from tkinter import Tk, filedialog
import os

# Load YOLO model
model = YOLO("yolo11n.pt")

# Select video
root = Tk()
root.withdraw()

video_path = filedialog.askopenfilename(
    title="Select Video",
    filetypes=[
        ("Video Files", "*.mp4 *.avi *.mov *.mkv")
    ]
)

root.destroy()

if not video_path:
    print("No video selected!")
    exit()

# Open video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Unable to open video!")
    exit()

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25

# Create output video
filename = os.path.basename(video_path)
name, ext = os.path.splitext(filename)

output_path = f"{name}_detected.mp4"

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (width, height)
)

print("Video detection started!")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Detect objects
    results = model(frame, conf=0.5)
    result = results[0]

    # Draw bounding boxes
    output = result.plot()

    # Count objects in current frame
    object_counts = Counter()

    for box in result.boxes:

        class_id = int(box.cls[0])
        object_name = model.names[class_id]

        object_counts[object_name] += 1

    # Display object counts
    y_position = 30

    cv2.putText(
        output,
        "VIDEO OBJECT DETECTION",
        (10, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    y_position += 30

    for name, count in object_counts.items():

        text = f"{name}: {count}"

        cv2.putText(
            output,
            text,
            (10, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        y_position += 25

    # Save processed frame
    out.write(output)

    # Display video
    cv2.imshow("Video Object Detection", output)

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()

print("Video processing completed!")
print("Saved output:", output_path)