
import csv
import math
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


# --------------------------------------------------
# FILE PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

POSITION_FILE = OUTPUT_DIR / "vehicle_position_history.csv"
CAMERA_FILE = OUTPUT_DIR / "camera_motion_diagnostics.csv"

SPEED_OUTPUT = OUTPUT_DIR / "vehicle_speed_estimates.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "vehicle_speed_summary.csv"

# Camera estimates normally arrive about every 0.17 seconds.
# Start a new segment if a measurement gap exceeds 0.25 seconds.
MAX_CAMERA_GAP = 0.25

# Estimate movement over approximately one second.
TARGET_INTERVAL = 1.0
MIN_INTERVAL = 0.80
MAX_INTERVAL = 1.30
TARGET_TOLERANCE = 0.15


# --------------------------------------------------
# STEP 1: LOAD AND ORGANIZE CAMERA MOTION
# --------------------------------------------------

def load_camera_motion():
    camera_rows = []

    with open(CAMERA_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            camera_rows.append({
                "time": float(row["time_seconds"]),
                "dx": float(row["dx_pixels"]),
                "dy": float(row["dy_pixels"])
            })

    camera_rows.sort(key=lambda row: row["time"])

    camera_times = []
    cumulative_x = []
    cumulative_y = []
    segment_ids = []

    current_segment = 0
    current_x = 0.0
    current_y = 0.0

    for index, row in enumerate(camera_rows):

        if index == 0:
            current_x = 0.0
            current_y = 0.0

        else:
            gap = row["time"] - camera_rows[index - 1]["time"]

            if gap > MAX_CAMERA_GAP:
                # Do not estimate camera movement across a large gap.
                current_segment += 1
                current_x = 0.0
                current_y = 0.0
            else:
                current_x += row["dx"]
                current_y += row["dy"]

        camera_times.append(row["time"])
        cumulative_x.append(current_x)
        cumulative_y.append(current_y)
        segment_ids.append(current_segment)

    return camera_times, cumulative_x, cumulative_y, segment_ids


# --------------------------------------------------
# STEP 2: INTERPOLATE CAMERA POSITION
# --------------------------------------------------

def get_camera_position(
    vehicle_time,
    camera_times,
    cumulative_x,
    cumulative_y,
    segment_ids
):
    index = bisect_left(camera_times, vehicle_time)

    # Exact timestamp match
    if index < len(camera_times):
        if abs(camera_times[index] - vehicle_time) < 0.000001:
            return (
                segment_ids[index],
                cumulative_x[index],
                cumulative_y[index]
            )

    # No extrapolation beyond available camera measurements.
    if index == 0 or index >= len(camera_times):
        return None

    previous_index = index - 1

    gap = camera_times[index] - camera_times[previous_index]

    # Do not interpolate across missing camera measurements.
    if gap > MAX_CAMERA_GAP:
        return None

    # Both endpoints must belong to the same camera segment.
    if segment_ids[index] != segment_ids[previous_index]:
        return None

    fraction = (
        (vehicle_time - camera_times[previous_index]) / gap
    )

    camera_x = (
        cumulative_x[previous_index]
        + fraction * (
            cumulative_x[index] - cumulative_x[previous_index]
        )
    )

    camera_y = (
        cumulative_y[previous_index]
        + fraction * (
            cumulative_y[index] - cumulative_y[previous_index]
        )
    )

    return segment_ids[index], camera_x, camera_y


# --------------------------------------------------
# STEP 3: LOAD VEHICLE POSITIONS
# --------------------------------------------------

def load_vehicle_positions():
    vehicles = defaultdict(list)

    with open(POSITION_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            vehicle_type = row["vehicle_type"]
            vehicle_id = int(row["vehicle_id"])
            vehicle_time = float(row["time_seconds"])

            camera_position = get_camera_position(
                vehicle_time,
                CAMERA_TIMES,
                CAMERA_X,
                CAMERA_Y,
                CAMERA_SEGMENTS
            )

            if camera_position is None:
                continue

            segment_id, camera_x, camera_y = camera_position

            center_x = float(row["center_x"])
            bottom_y = float(row["bottom_y"])

            # Approximate camera-translation compensation.
            corrected_x = center_x - camera_x
            corrected_y = bottom_y - camera_y

            vehicle_key = (vehicle_type, vehicle_id)

            vehicles[vehicle_key].append({
                "time": vehicle_time,
                "x": corrected_x,
                "y": corrected_y,
                "camera_segment": segment_id
            })

    for observations in vehicles.values():
        observations.sort(key=lambda item: item["time"])

    return vehicles


# --------------------------------------------------
# STEP 4: ESTIMATE VEHICLE SPEED
# --------------------------------------------------

def estimate_speeds(vehicles):
    speed_records = []
    summary_data = defaultdict(list)

    for vehicle_key, observations in vehicles.items():

        vehicle_type, vehicle_id = vehicle_key

        times = [item["time"] for item in observations]

        for index, first in enumerate(observations):

            target_time = first["time"] + TARGET_INTERVAL
            candidate_index = bisect_left(times, target_time)

            candidates = []

            if candidate_index < len(observations):
                candidates.append(candidate_index)

            if candidate_index > 0:
                candidates.append(candidate_index - 1)

            if not candidates:
                continue

            best_index = min(
                candidates,
                key=lambda i: abs(times[i] - target_time)
            )

            if best_index <= index:
                continue

            second = observations[best_index]

            elapsed = second["time"] - first["time"]

            if not (MIN_INTERVAL <= elapsed <= MAX_INTERVAL):
                continue

            # Never calculate across camera-motion gaps.
            if first["camera_segment"] != second["camera_segment"]:
                continue

            dx = second["x"] - first["x"]
            dy = second["y"] - first["y"]

            distance_pixels = math.sqrt(dx ** 2 + dy ** 2)

            speed = distance_pixels / elapsed

            speed_records.append({
                "vehicle_type": vehicle_type,
                "vehicle_id": vehicle_id,
                "start_time": round(first["time"], 3),
                "end_time": round(second["time"], 3),
                "elapsed_seconds": round(elapsed, 3),
                "displacement_pixels": round(distance_pixels, 3),
                "speed_pixels_per_second": round(speed, 3)
            })

            summary_data[vehicle_key].append(speed)

    return speed_records, summary_data


# --------------------------------------------------
# STEP 5: SAVE OUTPUT FILES
# --------------------------------------------------

def save_outputs(speed_records, summary_data):

    speed_fields = [
        "vehicle_type",
        "vehicle_id",
        "start_time",
        "end_time",
        "elapsed_seconds",
        "displacement_pixels",
        "speed_pixels_per_second"
    ]

    with open(SPEED_OUTPUT, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=speed_fields)
        writer.writeheader()
        writer.writerows(speed_records)

    summary_fields = [
        "vehicle_type",
        "vehicle_id",
        "speed_estimates",
        "mean_speed_pixels_per_second",
        "median_speed_pixels_per_second",
        "minimum_speed_pixels_per_second",
        "maximum_speed_pixels_per_second"
    ]

    with open(SUMMARY_OUTPUT, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()

        for (vehicle_type, vehicle_id), speeds in sorted(
            summary_data.items()
        ):

            writer.writerow({
                "vehicle_type": vehicle_type,
                "vehicle_id": vehicle_id,
                "speed_estimates": len(speeds),
                "mean_speed_pixels_per_second": round(mean(speeds), 3),
                "median_speed_pixels_per_second": round(median(speeds), 3),
                "minimum_speed_pixels_per_second": round(min(speeds), 3),
                "maximum_speed_pixels_per_second": round(max(speeds), 3)
            })


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    print("STARTING VEHICLE SPEED ESTIMATION")
    print("=" * 50)

    for required_file in [POSITION_FILE, CAMERA_FILE]:
        if not required_file.exists():
            raise FileNotFoundError(
                f"Required file not found: {required_file}"
            )

    (
        CAMERA_TIMES,
        CAMERA_X,
        CAMERA_Y,
        CAMERA_SEGMENTS
    ) = load_camera_motion()

    print("Camera-motion records:", len(CAMERA_TIMES))
    print("Camera-motion segments:", len(set(CAMERA_SEGMENTS)))

    vehicles = load_vehicle_positions()

    print("Vehicle tracks with usable observations:", len(vehicles))

    speed_records, summary_data = estimate_speeds(vehicles)

    save_outputs(speed_records, summary_data)

    print("\nSPEED ESTIMATION COMPLETED")
    print("=" * 50)
    print("Valid speed estimates:", len(speed_records))
    print("Vehicles with speed estimates:", len(summary_data))
    print("Speed unit: pixels/second")
    print("Detailed output:", SPEED_OUTPUT)
    print("Summary output:", SUMMARY_OUTPUT)
