
from pathlib import Path
import csv
import cv2
import numpy as np
from ultralytics import YOLO

# Project paths
video_path = "data/videos/4K camera example for Traffic Monitoring Road.mp4"
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)
csv_path = output_dir / "traffic_features.csv"

# Load YOLO model
model = YOLO("yolo11n.pt")

vehicle_classes = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Confirmed road regions for the 1280 x 720 video
left_roi = np.array([
    [0, 42], [390, 38], [724, 720], [0, 720]
], dtype=np.int32)

right_roi = np.array([
    [390, 38], [890, 0], [1280, 255],
    [1280, 720], [724, 720]
], dtype=np.int32)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Could not open video")

fps = cap.get(cv2.CAP_PROP_FPS)

# Create ROI masks
ret, first_frame = cap.read()
if not ret:
    raise RuntimeError("Could not read video")

height, width = first_frame.shape[:2]

left_mask = np.zeros((height, width), dtype=np.uint8)
right_mask = np.zeros((height, width), dtype=np.uint8)

cv2.fillPoly(left_mask, [left_roi], 255)
cv2.fillPoly(right_mask, [right_roi], 255)

combined_mask = cv2.bitwise_or(left_mask, right_mask)

left_area = cv2.countNonZero(left_mask)
right_area = cv2.countNonZero(right_mask)
combined_area = cv2.countNonZero(combined_mask)

# Return occupancy percentage without double-counting overlaps
def occupancy_percent(vehicle_mask, road_mask, road_area):
    clipped = cv2.bitwise_and(vehicle_mask, road_mask)
    occupied = cv2.countNonZero(clipped)
    return round((occupied / road_area) * 100, 2) if road_area else 0

# CSV columns
fieldnames = [
    "Frame", "Time_Seconds",
    "Cars", "Motorcycles", "Buses", "Trucks",
    "Total_Vehicles", "Vehicle_Occupancy_Percent",
    "Left_Cars", "Left_Motorcycles", "Left_Buses",
    "Left_Trucks", "Left_Total_Vehicles",
    "Left_Occupancy_Percent",
    "Right_Cars", "Right_Motorcycles", "Right_Buses",
    "Right_Trucks", "Right_Total_Vehicles",
    "Right_Occupancy_Percent"
]

frame_number = 0

with open(csv_path, "w", newline="") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()

    while True:
        if frame_number == 0:
            frame = first_frame
            ret = True
        else:
            ret, frame = cap.read()

        if not ret:
            break

        left_counts = {name: 0 for name in vehicle_classes.values()}
        right_counts = {name: 0 for name in vehicle_classes.values()}

        left_vehicles = np.zeros((height, width), dtype=np.uint8)
        right_vehicles = np.zeros((height, width), dtype=np.uint8)

        results = model.predict(
            source=frame,
            classes=list(vehicle_classes.keys()),
            conf=0.25,
            verbose=False
        )

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0].item())
                vehicle_name = vehicle_classes[class_id]

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                left_check = cv2.pointPolygonTest(
                    left_roi, (center_x, center_y), False
                )

                right_check = cv2.pointPolygonTest(
                    right_roi, (center_x, center_y), False
                )

                if left_check >= 0:
                    left_counts[vehicle_name] += 1
                    cv2.rectangle(
                        left_vehicles,
                        (x1, y1), (x2, y2), 255, -1
                    )

                elif right_check >= 0:
                    right_counts[vehicle_name] += 1
                    cv2.rectangle(
                        right_vehicles,
                        (x1, y1), (x2, y2), 255, -1
                    )

        left_total = sum(left_counts.values())
        right_total = sum(right_counts.values())
        total_vehicles = left_total + right_total

        combined_vehicles = cv2.bitwise_or(
            left_vehicles, right_vehicles
        )

        left_occupancy = occupancy_percent(
            left_vehicles, left_mask, left_area
        )

        right_occupancy = occupancy_percent(
            right_vehicles, right_mask, right_area
        )

        total_occupancy = occupancy_percent(
            combined_vehicles, combined_mask, combined_area
        )

        row = {
            "Frame": frame_number,
            "Time_Seconds": round(frame_number / fps, 2),
            "Cars": left_counts["Car"] + right_counts["Car"],
            "Motorcycles": left_counts["Motorcycle"] + right_counts["Motorcycle"],
            "Buses": left_counts["Bus"] + right_counts["Bus"],
            "Trucks": left_counts["Truck"] + right_counts["Truck"],
            "Total_Vehicles": total_vehicles,
            "Vehicle_Occupancy_Percent": total_occupancy,
            "Left_Cars": left_counts["Car"],
            "Left_Motorcycles": left_counts["Motorcycle"],
            "Left_Buses": left_counts["Bus"],
            "Left_Trucks": left_counts["Truck"],
            "Left_Total_Vehicles": left_total,
            "Left_Occupancy_Percent": left_occupancy,
            "Right_Cars": right_counts["Car"],
            "Right_Motorcycles": right_counts["Motorcycle"],
            "Right_Buses": right_counts["Bus"],
            "Right_Trucks": right_counts["Truck"],
            "Right_Total_Vehicles": right_total,
            "Right_Occupancy_Percent": right_occupancy
        }

        writer.writerow(row)
        frame_number += 1

        if frame_number % 100 == 0:
            print(f"Processed {frame_number} frames")

cap.release()

print("\nTraffic feature extraction completed!")
print(f"Total frames processed: {frame_number}")
print(f"CSV saved at: {csv_path}")
