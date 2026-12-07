
import cv2
from pathlib import Path

# Get project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Define video path
VIDEO_PATH = PROJECT_DIR / "data" / "videos" / "traffic.mp4"

# Open video
video = cv2.VideoCapture(str(VIDEO_PATH))

# Check whether video opened
if not video.isOpened():
    print("Error: Could not open video")

else:
    print("Video opened successfully!")

    # Get video information
    fps = video.get(cv2.CAP_PROP_FPS)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    print("FPS:", fps)
    print("Width:", width)
    print("Height:", height)
    print("Total Frames:", total_frames)

    # Read frames
    frame_number = 0

    while True:
        ret, frame = video.read()

        if not ret:
            break

        frame_number += 1

        # Display frame
        cv2.imshow("Traffic Video", frame)

        # Press q to stop
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    print("Frames processed:", frame_number)

# Release resources
video.release()
cv2.destroyAllWindows()
