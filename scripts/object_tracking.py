import cv2
from ultralytics import YOLO
from tkinter import Tk, filedialog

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

# Store unique tracking IDs
unique_ids = set()

print("Object Tracking Started!")
print("Press Q to exit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Perform object tracking using ByteTrack
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.5,
        verbose=False
    )

    result = results[0]

    # Draw tracking boxes and IDs
    output = result.plot()

    # Get tracking IDs
    if result.boxes is not None and result.boxes.id is not None:

        track_ids = result.boxes.id.int().cpu().tolist()

        for track_id in track_ids:
            unique_ids.add(track_id)

    # Display unique tracked objects
    cv2.putText(
        output,
        f"Unique IDs: {len(unique_ids)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Display output
    cv2.imshow("YOLO Object Tracking - ByteTrack", output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Tracking Completed!")
print("Unique tracking IDs:", len(unique_ids))