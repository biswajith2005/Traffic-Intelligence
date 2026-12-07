
from pathlib import Path
import cv2

PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = PROJECT_DIR / "data" / "videos" / "4K camera example for Traffic Monitoring Road.mp4"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "inspection_frames"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

timestamps = [17.48, 40.07]

for seconds in timestamps:

    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)

    success, frame = cap.read()

    if success:
        filename = f"frame_{seconds}s.jpg"
        output_path = OUTPUT_DIR / filename

        cv2.imwrite(str(output_path), frame)

        print("Saved:", output_path)

cap.release()

print("Inspection completed.")
