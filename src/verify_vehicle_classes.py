
import cv2
import csv
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

VIDEO = "data/videos/4K camera example for Traffic Monitoring Road.mp4"
MODEL = "yolo11n.pt"

OUTPUT = Path("outputs/class_verification")
OUTPUT.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL)
cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Could not open primary video.")

fps = cap.get(cv2.CAP_PROP_FPS)
counts = Counter()
records = []

sample_frames = 0
frame_number = 0
last_sample_time = -10

print("Starting vehicle class verification...")

while True:
    success, frame = cap.read()

    if not success:
        break

    current_time = frame_number / fps

    # Skip the opening 10 seconds and inspect every 10th frame.
    if current_time >= 10 and frame_number % 10 == 0:

        result = model.predict(
            frame,
            classes=[2, 3, 5, 7],
            conf=0.25,
            verbose=False
        )[0]

        if result.boxes is not None and len(result.boxes) > 0:

            for box in result.boxes:
                class_id = int(box.cls.item())
                class_name = model.names[class_id]
                confidence = float(box.conf.item())

                counts[class_name] += 1

                records.append({
                    "frame": frame_number,
                    "time_seconds": round(current_time, 2),
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 3)
                })

            # Save vehicle-containing frames at least 10 seconds apart.
            if current_time - last_sample_time >= 10 and sample_frames < 5:

                sample_path = OUTPUT / f"sample_{sample_frames + 1}.jpg"

                cv2.imwrite(str(sample_path), result.plot())

                sample_frames += 1
                last_sample_time = current_time

                print(f"Saved sample {sample_frames} at {current_time:.2f}s")

    frame_number += 1

cap.release()

with open(
    OUTPUT / "vehicle_class_report.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "frame",
            "time_seconds",
            "class_id",
            "class_name",
            "confidence"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

print("\nVEHICLE CLASS VERIFICATION")
print("=" * 40)

for name, count in counts.most_common():
    print(f"{name}: {count} detections")

print("Total detections:", sum(counts.values()))
print("Frames inspected:", (frame_number + 9) // 10)
print("Visual samples saved:", sample_frames)
print("Report:", OUTPUT / "vehicle_class_report.csv")
print("VERIFICATION COMPLETED")
