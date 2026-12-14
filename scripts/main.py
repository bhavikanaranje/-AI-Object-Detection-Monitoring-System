import cv2
from ultralytics import YOLO
from collections import Counter

# Load YOLO model
model = YOLO("yolo11n.pt")

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not found!")
    exit()

print("================================")
print(" REAL-TIME OBJECT DETECTION")
print("================================")
print("Press Q to exit")

while True:

    # Capture webcam frame
    ret, frame = cap.read()

    if not ret:
        print("Unable to read camera")
        break

    # Perform object detection
    results = model(frame, conf=0.5)
    result = results[0]

    # Draw bounding boxes and labels
    output = result.plot()

    # Count detected objects
    object_counts = Counter()

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        object_name = model.names[class_id]

        object_counts[object_name] += 1

    # Display heading
    cv2.putText(
        output,
        "OBJECT DETECTION SYSTEM",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Display object counts
    y_position = 65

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

        y_position += 30

    # Display total objects
    total_objects = sum(object_counts.values())

    cv2.putText(
        output,
        f"Total Objects: {total_objects}",
        (10, output.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    # Display webcam output
    cv2.imshow("Real-Time Object Detection", output)

    # Exit using Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam
cap.release()
cv2.destroyAllWindows()

print("Object Detection Stopped!")