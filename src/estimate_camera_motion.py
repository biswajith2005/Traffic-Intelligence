
import cv2
import numpy as np
import csv
import os

# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

VIDEO_PATH = "data/videos/4K camera example for Traffic Monitoring Road.mp4"
OUTPUT_CSV = "outputs/camera_motion_diagnostics.csv"

SAMPLE_INTERVAL = 5

# --------------------------------------------------
# 2. INITIALIZATION
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    raise ValueError("Could not determine video FPS.")

orb = cv2.ORB_create(nfeatures=2000)

matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=False
)

previous_gray = None
previous_keypoints = None
previous_descriptors = None

results = []

frame_number = 0

print("Starting camera-motion analysis...")
print(f"Total video frames: {total_frames}")
print(f"Video FPS: {fps}")

# --------------------------------------------------
# 3. PROCESS VIDEO
# --------------------------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # Process every SAMPLE_INTERVAL frames
    if (frame_number - 1) % SAMPLE_INTERVAL != 0:
        continue

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    keypoints, descriptors = orb.detectAndCompute(
        gray,
        None
    )

    # --------------------------------------------------
    # 4. MATCH FEATURES BETWEEN FRAMES
    # --------------------------------------------------

    if (
        previous_gray is not None
        and descriptors is not None
        and previous_descriptors is not None
    ):

        matches = matcher.knnMatch(
            previous_descriptors,
            descriptors,
            k=2
        )

        good_matches = [
            m
            for pair in matches
            if len(pair) == 2
            for m, n in [pair]
            if m.distance < 0.75 * n.distance
        ]

        # --------------------------------------------------
        # 5. ESTIMATE CAMERA MOTION
        # --------------------------------------------------

        if len(good_matches) >= 8:

            previous_points = np.float32([
                previous_keypoints[m.queryIdx].pt
                for m in good_matches
            ])

            current_points = np.float32([
                keypoints[m.trainIdx].pt
                for m in good_matches
            ])

            matrix, inliers = cv2.estimateAffinePartial2D(
                previous_points,
                current_points,
                method=cv2.RANSAC,
                ransacReprojThreshold=3.0
            )

            # --------------------------------------------------
            # 6. CHECK ESTIMATE QUALITY
            # --------------------------------------------------

            if matrix is not None and inliers is not None:

                inlier_count = int(inliers.sum())

                inlier_ratio = (
                    inlier_count / len(good_matches)
                )

                dx = float(matrix[0, 2])
                dy = float(matrix[1, 2])

                angle = float(np.degrees(
                    np.arctan2(
                        matrix[1, 0],
                        matrix[0, 0]
                    )
                ))

                scale = float(np.sqrt(
                    matrix[0, 0] ** 2
                    + matrix[1, 0] ** 2
                ))

                # Reject unreliable estimates
                reliable = (
                    len(good_matches) >= 100
                    and inlier_count >= 50
                    and inlier_ratio >= 0.40
                    and abs(dx) <= 15
                    and abs(dy) <= 15
                    and abs(angle) <= 3
                    and 0.97 <= scale <= 1.03
                )

                if reliable:

                    results.append({
                        "frame": frame_number,
                        "time_seconds": round(
                            (frame_number - 1) / fps,
                            2
                        ),
                        "dx_pixels": round(dx, 3),
                        "dy_pixels": round(dy, 3),
                        "rotation_degrees": round(
                            angle, 4
                        ),
                        "scale": round(scale, 5),
                        "good_matches": len(good_matches),
                        "inliers": inlier_count
                    })

    # --------------------------------------------------
    # 7. UPDATE PREVIOUS FRAME
    # --------------------------------------------------

    previous_gray = gray
    previous_keypoints = keypoints
    previous_descriptors = descriptors

# --------------------------------------------------
# 8. RELEASE VIDEO
# --------------------------------------------------

cap.release()

# --------------------------------------------------
# 9. SAVE RESULTS TO CSV
# --------------------------------------------------

fieldnames = [
    "frame",
    "time_seconds",
    "dx_pixels",
    "dy_pixels",
    "rotation_degrees",
    "scale",
    "good_matches",
    "inliers"
]

with open(
    OUTPUT_CSV,
    "w",
    newline=""
) as csvfile:

    writer = csv.DictWriter(
        csvfile,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)

# --------------------------------------------------
# 10. DISPLAY SUMMARY
# --------------------------------------------------

print("\nCamera-motion analysis completed.")

print(f"Total frames processed: {frame_number}")

print(
    f"Valid motion estimates: {len(results)}"
)

print(f"Diagnostic CSV saved: {OUTPUT_CSV}")
