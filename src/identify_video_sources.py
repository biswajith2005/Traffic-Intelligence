
import cv2
import os
from pathlib import Path

video_dir = Path("data/videos")
output_dir = Path("outputs/video_samples")

output_dir.mkdir(parents=True, exist_ok=True)

for video_path in sorted(video_dir.glob("*.mp4")):

    if video_path.stat().st_size == 0:
        print(f"Skipped empty file: {video_path.name}")
        continue

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Cannot open: {video_path.name}")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Capture a frame around the middle of the video
    middle_frame = total_frames // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)

    success, frame = cap.read()

    if success:
        output_path = output_dir / f"{video_path.stem}_sample.jpg"
        cv2.imwrite(str(output_path), frame)
        print(f"Saved: {output_path}")

    cap.release()

print("\nVIDEO SAMPLE GENERATION COMPLETED")
