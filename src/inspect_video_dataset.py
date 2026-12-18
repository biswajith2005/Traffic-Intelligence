
from pathlib import Path
import cv2

VIDEO_DIR = Path("data/videos")

print("\nVIDEO DATASET INSPECTION")
print("=" * 65)

for video_path in sorted(VIDEO_DIR.glob("*")):

    if video_path.suffix.lower() not in [".mp4", ".avi", ".mov"]:
        continue

    print(f"\nVideo: {video_path.name}")
    print(f"File size: {video_path.stat().st_size:,} bytes")

    if video_path.stat().st_size == 0:
        print("STATUS: INVALID - Empty video file")
        continue

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("STATUS: INVALID - Cannot open video")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = frames / fps if fps > 0 else 0

    print(f"Resolution: {width} x {height}")
    print(f"FPS: {fps:.2f}")
    print(f"Total frames: {frames}")
    print(f"Duration: {duration:.2f} seconds")
    print("STATUS: READABLE")

    cap.release()

print("\nVIDEO INSPECTION COMPLETED")
