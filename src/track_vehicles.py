
from pathlib import Path
from collections import defaultdict
import csv

import cv2
from ultralytics import YOLO

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = (
    PROJECT_DIR / "data" / "videos" /
    "4K camera example for Traffic Monitoring Road.mp4"
)

OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "tracked_traffic.mp4"
CSV_PATH = OUTPUT_DIR / "line_crossing_counts.csv"

# NEW: Vehicle position history output
POSITION_CSV_PATH = OUTPUT_DIR / "vehicle_position_history.csv"

# Virtual counting line
LINE_Y = 450

# --------------------------------------------------
# 2. LOAD YOLO MODEL
# --------------------------------------------------

model = YOLO("yolo11n.pt")

vehicle_classes = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# --------------------------------------------------
# 3. INITIALIZATION
# --------------------------------------------------

tracked_vehicles = defaultdict(set)

previous_positions = {}

crossed_vehicle_ids = set()

crossing_counts = defaultdict(int)

crossing_events = []

# NEW: Store vehicle positions across frames
vehicle_position_records = []

# --------------------------------------------------
# 4. OPEN VIDEO
# --------------------------------------------------

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    raise RuntimeError("Invalid video FPS")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(OUTPUT_PATH), fourcc, fps, (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video")

frame_number = 0

print("Starting vehicle tracking and line crossing detection...")

# --------------------------------------------------
# 5. PROCESS VIDEO
# --------------------------------------------------

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame_number += 1
    video_time = frame_number / fps

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=list(vehicle_classes.keys()),
        conf=0.25,
        verbose=False
    )

    result = results[0]

    # Draw virtual counting line
    cv2.line(
        frame,
        (0, LINE_Y),
        (width, LINE_Y),
        (0, 0, 255),
        3
    )

    cv2.putText(
        frame,
        "VIRTUAL COUNTING LINE",
        (20, LINE_Y - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    if result.boxes is not None and result.boxes.id is not None:

        boxes = result.boxes.xyxy.cpu().numpy()

        class_ids = (
            result.boxes.cls.cpu().numpy().astype(int)
        )

        track_ids = (
            result.boxes.id.cpu().numpy().astype(int)
        )

        for box, class_id, track_id in zip(
            boxes, class_ids, track_ids
        ):

            if class_id not in vehicle_classes:
                continue

            vehicle_name = vehicle_classes[class_id]

            tracked_vehicles[vehicle_name].add(track_id)

            x1, y1, x2, y2 = map(int, box)

            # Bottom-center point of vehicle
            center_x = int((x1 + x2) / 2)
            bottom_y = int(y2)

            # --------------------------------------
            # NEW: RECORD VEHICLE POSITION
            # --------------------------------------

            vehicle_position_records.append({
                "frame": frame_number,
                "time_seconds": round(video_time, 3),
                "vehicle_id": track_id,
                "vehicle_type": vehicle_name,
                "center_x": center_x,
                "bottom_y": bottom_y
            })

            # --------------------------------------
            # EXISTING: LINE CROSSING DETECTION
            # --------------------------------------

            if track_id in previous_positions:

                previous_y = previous_positions[track_id]

                if track_id not in crossed_vehicle_ids:

                    direction = None

                    if previous_y < LINE_Y <= bottom_y:
                        direction = "Downward"

                    elif previous_y > LINE_Y >= bottom_y:
                        direction = "Upward"

                    if direction is not None:

                        crossed_vehicle_ids.add(track_id)

                        crossing_counts[
                            (vehicle_name, direction)
                        ] += 1

                        crossing_events.append({
                            "frame": frame_number,
                            "time_seconds": round(video_time, 2),
                            "vehicle_id": track_id,
                            "vehicle_type": vehicle_name,
                            "direction": direction
                        })

                        print(
                            f"{vehicle_name} ID:{track_id} "
                            f"crossed {direction}"
                        )

            previous_positions[track_id] = bottom_y

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (center_x, bottom_y),
                5,
                (255, 0, 0),
                -1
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

    # Display crossing count
    total_crossings = len(crossed_vehicle_ids)

    cv2.putText(
        frame,
        f"Total Crossings: {total_crossings}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    writer.write(frame)

# --------------------------------------------------
# 6. RELEASE RESOURCES
# --------------------------------------------------

cap.release()
writer.release()

# --------------------------------------------------
# 7. SAVE LINE CROSSING CSV
# --------------------------------------------------

with open(
    CSV_PATH, "w", newline="", encoding="utf-8"
) as file:

    fieldnames = [
        "frame",
        "time_seconds",
        "vehicle_id",
        "vehicle_type",
        "direction"
    ]

    csv_writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    csv_writer.writeheader()
    csv_writer.writerows(crossing_events)

# --------------------------------------------------
# 8. NEW: SAVE VEHICLE POSITION HISTORY
# --------------------------------------------------

with open(
    POSITION_CSV_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "frame",
        "time_seconds",
        "vehicle_id",
        "vehicle_type",
        "center_x",
        "bottom_y"
    ]

    csv_writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    csv_writer.writeheader()
    csv_writer.writerows(vehicle_position_records)

# --------------------------------------------------
# 9. PRINT UNIQUE VEHICLE COUNTS
# --------------------------------------------------

print("\n========== UNIQUE VEHICLE COUNT ==========")

for name in vehicle_classes.values():
    print(f"{name}: {len(tracked_vehicles[name])}")

total = sum(
    len(ids) for ids in tracked_vehicles.values()
)

print("TOTAL UNIQUE TRACKED VEHICLES:", total)

# --------------------------------------------------
# 10. PRINT LINE CROSSING COUNTS
# --------------------------------------------------

print("\n========== LINE CROSSING COUNTS ==========")

for name in vehicle_classes.values():

    downward = crossing_counts[(name, "Downward")]
    upward = crossing_counts[(name, "Upward")]

    print(
        f"{name}: Downward={downward}, "
        f"Upward={upward}, Total={downward + upward}"
    )

print("------------------------------------------")
print("TOTAL LINE CROSSINGS:", len(crossed_vehicle_ids))

print("Tracked video saved to:", OUTPUT_PATH)
print("Crossing CSV saved to:", CSV_PATH)

print(
    "Vehicle position history saved to:",
    POSITION_CSV_PATH
)

print(
    "Total position records:",
    len(vehicle_position_records)
)

print("==========================================")
