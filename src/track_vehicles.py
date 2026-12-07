
from pathlib import Path
from collections import defaultdict

import cv2
from ultralytics import YOLO

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = PROJECT_DIR / "data" / "videos" / "4K camera example for Traffic Monitoring Road.mp4"

OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "tracked_traffic.mp4"

# Load YOLO model
model = YOLO("yolo11n.pt")

# Vehicle classes
vehicle_classes = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Store unique vehicle IDs
tracked_vehicles = defaultdict(set)

# Open video
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create output video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    str(OUTPUT_PATH), fourcc, fps, (width, height)
)

print("Starting vehicle tracking...")

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    # Detect and track vehicles
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=list(vehicle_classes.keys()),
        conf=0.25,
        verbose=False
    )

    result = results[0]

    if result.boxes is not None and result.boxes.id is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        track_ids = result.boxes.id.cpu().numpy().astype(int)

        for box, class_id, track_id in zip(
            boxes, class_ids, track_ids
        ):

            if class_id not in vehicle_classes:
                continue

            vehicle_name = vehicle_classes[class_id]

            tracked_vehicles[vehicle_name].add(track_id)

            x1, y1, x2, y2 = map(int, box)

            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"{vehicle_name} ID:{track_id}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    writer.write(frame)

# Release resources
cap.release()
writer.release()

# Print unique vehicle counts
print("\n========== UNIQUE VEHICLE COUNT ==========")

for name in vehicle_classes.values():
    print(f"{name}: {len(tracked_vehicles[name])}")

total = sum(len(ids) for ids in tracked_vehicles.values())

print("------------------------------------------")
print("TOTAL UNIQUE VEHICLES:", total)
print("==========================================")

print("\nTracked video saved to:", OUTPUT_PATH)
