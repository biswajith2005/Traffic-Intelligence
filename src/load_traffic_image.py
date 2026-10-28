
import cv2
from pathlib import Path

# Locate the project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_DIR / "data" / "images" / "bus.jpg"

# Load the image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    print("Error: Image could not be loaded.")
else:
    height, width, channels = image.shape

    print("Image loaded successfully!")
    print(f"Width: {width} pixels")
    print(f"Height: {height} pixels")
    print(f"Channels: {channels}")

    cv2.imshow("Traffic Image", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
