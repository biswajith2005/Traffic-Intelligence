
from pathlib import Path
import csv
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = PROJECT_DIR / "outputs" / "camera_motion_diagnostics.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

times = []
dx_values = []
dy_values = []
inliers_values = []

cumulative_dx = 0.0
cumulative_dy = 0.0

with open(INPUT_PATH, "r", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        cumulative_dx += float(row["dx_pixels"])
        cumulative_dy += float(row["dy_pixels"])

        times.append(float(row["time_seconds"]))
        dx_values.append(cumulative_dx)
        dy_values.append(cumulative_dy)
        inliers_values.append(int(row["inliers"]))

if not times:
    raise RuntimeError("No camera-motion estimates found.")

print("\nCUMULATIVE CAMERA MOVEMENT")
print("--------------------------")
print("Horizontal:", round(cumulative_dx, 2), "pixels")
print("Vertical:", round(cumulative_dy, 2), "pixels")

print("\nMovement checkpoints:")

step = max(1, len(times) // 10)

for i in range(0, len(times), step):
    print(
        f"Time: {times[i]:6.2f}s | "
        f"X: {dx_values[i]:8.2f}px | "
        f"Y: {dy_values[i]:8.2f}px | "
        f"Inliers: {inliers_values[i]}"
    )

plt.figure(figsize=(12, 5))

plt.plot(times, dx_values, label="Horizontal movement")
plt.plot(times, dy_values, label="Vertical movement")

plt.xlabel("Time (seconds)")
plt.ylabel("Cumulative movement (pixels)")
plt.title("Estimated Cumulative Camera Movement")
plt.legend()
plt.grid(True)
plt.tight_layout()

graph_path = OUTPUT_DIR / "cumulative_camera_motion.png"
plt.savefig(graph_path)

print("\nGraph saved:", graph_path)
