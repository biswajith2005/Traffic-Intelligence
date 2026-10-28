
from pathlib import Path
from collections import Counter

import cv2
from ultralytics import YOLO

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_DIR / "data" / "images" / "traffic image 2.jpg"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load the pretrained YOLO model
model = YOLO("yolo11n.pt")

# Vehicle classes in the COCO dataset
vehicle_classes = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Detect objects
results = model.predict(
    source=str(IMAGE_PATH),
    conf=0.25,
    verbose=False
)

vehicle_counts = Counter()
annotated_image = results[0].plot()

# Count only vehicles
for box in results[0].boxes:
    class_id = int(box.cls[0])

    if class_id in vehicle_classes:
        vehicle_name = vehicle_classes[class_id]
        vehicle_counts[vehicle_name] += 1

# Print counts in the terminal
print("\n========== VEHICLE COUNT ==========")

for vehicle_name in vehicle_classes.values():
    print(f"{vehicle_name}: {vehicle_counts[vehicle_name]}")

total_vehicles = sum(vehicle_counts.values())
print("-----------------------------------")
print(f"TOTAL VEHICLES: {total_vehicles}")
print("===================================")

# Display vehicle counts on the image
lines = [
    f"Total Vehicles: {total_vehicles}",
    f"Cars: {vehicle_counts['Car']}",
    f"Motorcycles: {vehicle_counts['Motorcycle']}",
    f"Buses: {vehicle_counts['Bus']}",
    f"Trucks: {vehicle_counts['Truck']}"
]

y_position = 35

for line in lines:
    cv2.putText(
        annotated_image,
        line,
        (15, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )
    y_position += 35

# Save output image
output_path = OUTPUT_DIR / "vehicle_count.jpg"
cv2.imwrite(str(output_path), annotated_image)

print(f"\nOutput image saved to: {output_path}")

# Display the result
cv2.imshow("Traffic Vehicle Counter", annotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
