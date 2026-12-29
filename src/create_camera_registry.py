import cv2
import csv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_DIR / "data" / "videos"
OUTPUT_FILE = PROJECT_DIR / "outputs" / "camera_registry.csv"

video_files = sorted(
    p for p in VIDEO_DIR.iterdir()
    if p.suffix.lower() in [".mp4", ".avi", ".mov"]
)

registry = []
camera_number = 0

for video_path in video_files:
    if video_path.stat().st_size == 0:
        registry.append({
            "camera_id": "",
            "video_filename": video_path.name,
            "fps": "",
            "total_frames": "",
            "duration_seconds": "",
            "width": "",
            "height": "",
            "status": "INVALID_EMPTY"
        })
        continue

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        registry.append({
            "camera_id": "",
            "video_filename": video_path.name,
            "fps": "",
            "total_frames": "",
            "duration_seconds": "",
            "width": "",
            "height": "",
            "status": "INVALID_UNREADABLE"
        })
        cap.release()
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frames / fps if fps > 0 else 0

    camera_number += 1
    camera_id = f"Road_{camera_number:02d}"

    registry.append({
        "camera_id": camera_id,
        "video_filename": video_path.name,
        "fps": round(fps, 2),
        "total_frames": frames,
        "duration_seconds": round(duration, 2),
        "width": width,
        "height": height,
        "status": "READABLE"
    })

    cap.release()

fields = [
    "camera_id",
    "video_filename",
    "fps",
    "total_frames",
    "duration_seconds",
    "width",
    "height",
    "status"
]

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(registry)

print("\nCAMERA REGISTRY CREATED")
print("=" * 65)

for row in registry:
    print(
        f"{row['camera_id'] or 'NO_ID':8} | "
        f"{row['video_filename']} | "
        f"{row['status']}"
    )

print(f"\nTotal video files: {len(registry)}")
print(f"Readable cameras: {camera_number}")
print(f"Registry saved: {OUTPUT_FILE}")
