import cv2
from ultralytics import YOLO
from collections import Counter
from tkinter import Tk, filedialog
import os

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open file selection window
root = Tk()
root.withdraw()

print("Select an image for object detection")

image_path = filedialog.askopenfilename(
    title="Select an Image",
    filetypes=[
        ("Image Files", "*.jpg *.jpeg *.png *.webp")
    ]
)

root.destroy()

# Check image selection
if not image_path:
    print("No image selected!")
    exit()

# Read image
image = cv2.imread(image_path)

if image is None:
    print("Unable to read image!")
    exit()

# Perform object detection
results = model(image, conf=0.5)

result = results[0]

# Draw bounding boxes
output = result.plot()

# Count detected objects
object_counts = Counter()

print("\nOBJECT DETECTION RESULTS")
print("------------------------")

for box in result.boxes:

    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    name = model.names[class_id]

    object_counts[name] += 1

    detection_data.append({
        "Object": name,
        "Confidence": round(
            confidence * 100, 2
        )
    })

    # Save detection in SQLite
    save_detection(
        uploaded_file.name,
        name,
        round(confidence * 100, 2)
    )

# Display object counts
print("\nOBJECT COUNTS")

for name, count in object_counts.items():
    print(f"{name}: {count}")

print("\nTotal Objects:", sum(object_counts.values()))

# Save detected image
filename = os.path.basename(image_path)
name, extension = os.path.splitext(filename)

output_path = f"{name}_detected.jpg"

cv2.imwrite(output_path, output)

print("\nProcessed image saved at:", output_path)

# Display result
cv2.imshow("YOLO Image Detection", output)

cv2.waitKey(0)
cv2.destroyAllWindows()