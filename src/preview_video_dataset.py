from pathlib import Path
import cv2
import math

VIDEO_DIR = Path("data/videos")
OUTPUT_DIR = Path("outputs/video_previews")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

video_files = sorted(VIDEO_DIR.glob("*.mp4"))
previews = []

for video_path in video_files:
    if video_path.stat().st_size == 0:
        continue

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        continue

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_positions = [0.1, 0.5, 0.9]

    for position in sample_positions:
        frame_number = int(total_frames * position)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        success, frame = cap.read()

        if not success:
            continue

        frame = cv2.resize(frame, (320, 180))

        label = f"{video_path.name} - {int(position * 100)}%"
        cv2.putText(
            frame, label, (5, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
            (0, 255, 0), 1
        )

        previews.append(frame)

    cap.release()

columns = 3
rows = math.ceil(len(previews) / columns)

contact_sheet = cv2.vconcat([
    cv2.hconcat(
        previews[i:i + columns]
        + [previews[0] * 0] * (columns - len(previews[i:i + columns]))
    )
    for i in range(0, len(previews), columns)
])

output_path = OUTPUT_DIR / "video_contact_sheet.jpg"
cv2.imwrite(str(output_path), contact_sheet)

print("Video preview created:", output_path)
print("Total preview frames:", len(previews))