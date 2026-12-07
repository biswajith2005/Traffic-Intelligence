
from pathlib import Path
import cv2
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = PROJECT_DIR / "data" / "videos" / "4K camera example for Traffic Monitoring Road.mp4"

OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load the same YOLO model
model = YOLO("yolo11n.pt")

# Read the exact problematic frame
cap = cv2.VideoCapture(str(VIDEO_PATH))
cap.set(cv2.CAP_PROP_POS_FRAMES, 1201)

success, frame = cap.read()
cap.release()

if not success:
    raise RuntimeError("Could not read frame 1201")

# Detect vehicles
results = model.predict(
    source=frame,
    conf=0.25,
    verbose=False
)

vehicle_classes = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

counts = {name: 0 for name in vehicle_classes.values()}

for box in results[0].boxes:
    class_id = int(box.cls[0])

    if class_id in vehicle_classes:
        counts[vehicle_classes[class_id]] += 1

print("\n========== FRAME 1201 DIAGNOSTIC ==========")

for name, count in counts.items():
    print(f"{name}: {count}")

print("Total vehicles:", sum(counts.values()))

# Save annotated image
annotated = results[0].plot()

output_path = OUTPUT_DIR / "diagnostic_frame_1201.jpg"
cv2.imwrite(str(output_path), annotated)

print("\nAnnotated image saved to:", output_path)
print("==========================================")
