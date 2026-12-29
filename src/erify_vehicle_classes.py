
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

print("Starting vehicle class verification...")

while True:
    success, frame = cap.read()
    if not success:
        break

    if frame_number % 10 == 0:
        result = model.predict(
            frame,
            classes=[2, 3, 5, 7],
            conf=0.25,
            verbose=False
        )[0]

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                class_name = model.names[class_id]
                confidence = float(box.conf.item())

                counts[class_name] += 1
                records.append({
                    "frame": frame_number,
                    "time_seconds": round(frame_number / fps, 2),
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 3)
                })

        if sample_frames < 5:
            cv2.imwrite(
                str(OUTPUT / f"sample_{sample_frames + 1}.jpg"),
                result.plot()
            )
            sample_frames += 1

    frame_number += 1

cap.release()

with open(OUTPUT / "vehicle_class_report.csv", "w",
          newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "frame", "time_seconds", "class_id",
            "class_name", "confidence"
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
print("Report:", OUTPUT / "vehicle_class_report.csv")
print("VERIFICATION COMPLETED")
