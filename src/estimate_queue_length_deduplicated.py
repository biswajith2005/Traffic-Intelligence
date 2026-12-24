
import csv
import math
import os
from collections import defaultdict
from statistics import median


# ============================================================
# CONFIGURATION
# ============================================================

POSITION_FILE = "outputs/vehicle_position_history.csv"
SPEED_FILE = "outputs/vehicle_speed_estimates.csv"

DUPLICATE_AUDIT_FILE = "outputs/duplicate_track_audit.csv"
OUTPUT_FILE = "outputs/queue_length_estimates_deduplicated.csv"

CAMERA_ID = "Road_01"

# Queue detection parameters
MAX_QUEUE_SPEED = 10.0
MIN_QUEUE_VEHICLES = 3
MAX_VEHICLE_GAP = 85.0

TIME_INTERVAL = 1.0
POSITION_TOLERANCE = 0.25
SPEED_TOLERANCE = 0.75

# Duplicate detection parameters
DUPLICATE_DISTANCE = 6.0
MIN_OVERLAP_RECORDS = 15
MAX_MEDIAN_DISTANCE = 3.0
MAX_DUPLICATE_DISTANCE = 6.0
MAX_TRACK_LENGTH_RATIO = 0.30

# Sampled-time duplicate filtering
SAMPLED_DUPLICATE_DISTANCE = 6.0


# ============================================================
# THREE-LANE GEOMETRY
# ============================================================

LANES = {
    "Lane_1": [
        (755, 250),
        (895, 250),
        (950, 620),
        (830, 620)
    ],

    "Lane_2": [
        (895, 250),
        (1035, 250),
        (1070, 620),
        (950, 620)
    ],

    "Lane_3": [
        (1035, 250),
        (1170, 250),
        (1195, 620),
        (1070, 620)
    ]
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def point_in_polygon(point, polygon):
    """Check whether a point is inside a polygon."""

    x, y = point
    inside = False

    j = len(polygon) - 1

    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        intersects = (
            (yi > y) != (yj > y)
            and x < (xj - xi) * (y - yi) /
            ((yj - yi) + 1e-12) + xi
        )

        if intersects:
            inside = not inside

        j = i

    return inside


def assign_lane(center_x, bottom_y):
    """Assign a vehicle to one of the three lanes."""

    point = (center_x, bottom_y)

    for lane_name, polygon in LANES.items():
        if point_in_polygon(point, polygon):
            return lane_name

    return None


def read_csv(path):
    """Read a CSV file and return its records."""

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def distance_between(point1, point2):
    """Calculate Euclidean distance between two points."""

    return math.sqrt(
        (point1[0] - point2[0]) ** 2
        + (point1[1] - point2[1]) ** 2
    )


# ============================================================
# LOAD POSITION HISTORY
# ============================================================

def load_positions():

    print("Loading vehicle position history...")

    rows = read_csv(POSITION_FILE)

    positions = []

    for row in rows:
        positions.append({
            "frame": int(row["frame"]),
            "time_seconds": float(row["time_seconds"]),
            "vehicle_id": str(row["vehicle_id"]),
            "vehicle_type": row["vehicle_type"],
            "center_x": float(row["center_x"]),
            "bottom_y": float(row["bottom_y"])
        })

    return positions


# ============================================================
# LOAD SPEED ESTIMATES
# ============================================================

def load_speeds():

    print("Loading vehicle speed estimates...")

    rows = read_csv(SPEED_FILE)

    speeds = defaultdict(list)

    for row in rows:

        vehicle_id = str(row["vehicle_id"])

        start_time = float(row["start_time"])
        end_time = float(row["end_time"])

        speed = float(row["speed_pixels_per_second"])

        midpoint = (start_time + end_time) / 2.0

        speeds[vehicle_id].append({
            "time": midpoint,
            "speed": speed
        })

    return speeds


# ============================================================
# DUPLICATE TRACK DETECTION
# ============================================================

def detect_duplicate_tracks(positions):

    print("\nChecking overlapping tracker IDs...")

    frame_groups = defaultdict(list)
    track_lengths = defaultdict(int)

    for row in positions:

        frame_groups[row["frame"]].append(row)

        track_lengths[row["vehicle_id"]] += 1

    pair_distances = defaultdict(list)

    for frame, frame_rows in frame_groups.items():

        for i in range(len(frame_rows)):

            for j in range(i + 1, len(frame_rows)):

                first = frame_rows[i]
                second = frame_rows[j]

                id1 = first["vehicle_id"]
                id2 = second["vehicle_id"]

                if id1 == id2:
                    continue

                distance = distance_between(
                    (first["center_x"], first["bottom_y"]),
                    (second["center_x"], second["bottom_y"])
                )

                if distance <= DUPLICATE_DISTANCE:

                    pair = tuple(sorted((id1, id2)))

                    pair_distances[pair].append({
                        "frame": frame,
                        "distance": distance
                    })

    duplicate_pairs = []
    audit_rows = []
    suppressed_records = set()

    for pair, observations in pair_distances.items():

        id1, id2 = pair

        distances = [
            item["distance"]
            for item in observations
        ]

        overlap_count = len(observations)

        median_distance = median(distances)
        maximum_distance = max(distances)

        length1 = track_lengths[id1]
        length2 = track_lengths[id2]

        if length1 >= length2:
            long_id = id1
            short_id = id2
            long_length = length1
            short_length = length2
        else:
            long_id = id2
            short_id = id1
            long_length = length2
            short_length = length1

        track_length_ratio = short_length / max(long_length, 1)

        is_duplicate = (
            overlap_count >= MIN_OVERLAP_RECORDS
            and median_distance <= MAX_MEDIAN_DISTANCE
            and maximum_distance <= MAX_DUPLICATE_DISTANCE
            and track_length_ratio <= MAX_TRACK_LENGTH_RATIO
        )

        audit_rows.append({
            "short_vehicle_id": short_id,
            "long_vehicle_id": long_id,
            "overlap_records": overlap_count,
            "median_distance_pixels": round(median_distance, 2),
            "maximum_distance_pixels": round(maximum_distance, 2),
            "short_track_records": short_length,
            "long_track_records": long_length,
            "track_length_ratio": round(track_length_ratio, 3),
            "selected_for_suppression": is_duplicate
        })

        if is_duplicate:

            duplicate_pairs.append((short_id, long_id))

            # Suppress the shorter track only at overlapping frames.
            for observation in observations:

                suppressed_records.add((
                    short_id,
                    observation["frame"]
                ))

    # Save duplicate audit.
    with open(
        DUPLICATE_AUDIT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "short_vehicle_id",
            "long_vehicle_id",
            "overlap_records",
            "median_distance_pixels",
            "maximum_distance_pixels",
            "short_track_records",
            "long_track_records",
            "track_length_ratio",
            "selected_for_suppression"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(audit_rows)

    # Remove only overlapping records of likely duplicate tracks.
    clean_positions = []

    for row in positions:

        key = (
            row["vehicle_id"],
            row["frame"]
        )

        if key not in suppressed_records:
            clean_positions.append(row)

    print("\nDUPLICATE FILTER RESULTS")
    print("------------------------")
    print("Candidate pairs:", len(pair_distances))
    print("Likely duplicate pairs:", len(duplicate_pairs))
    print("Position records before:", len(positions))
    print("Position records after:", len(clean_positions))
    print("Records suppressed:", len(suppressed_records))
    print("Audit saved:", DUPLICATE_AUDIT_FILE)

    return clean_positions, duplicate_pairs


# ============================================================
# FIND NEAREST VEHICLE POSITION
# ============================================================

def get_vehicle_position(vehicle_rows, current_time):

    best = None
    best_difference = float("inf")

    for row in vehicle_rows:

        difference = abs(
            row["time_seconds"] - current_time
        )

        if (
            difference <= POSITION_TOLERANCE
            and difference < best_difference
        ):

            best = row
            best_difference = difference

    return best


# ============================================================
# FIND NEAREST SPEED ESTIMATE
# ============================================================

def get_vehicle_speed(vehicle_speeds, current_time):

    best = None
    best_difference = float("inf")

    for row in vehicle_speeds:

        difference = abs(
            row["time"] - current_time
        )

        if (
            difference <= SPEED_TOLERANCE
            and difference < best_difference
        ):

            best = row
            best_difference = difference

    if best is None:
        return None

    return best["speed"]


# ============================================================
# FILTER DUPLICATES AT SAMPLED TIME
# ============================================================

def remove_sampled_duplicates(vehicles, duplicate_pairs):

    vehicles_by_id = {
        str(vehicle["vehicle_id"]): vehicle
        for vehicle in vehicles
    }

    suppress_ids = set()

    for short_id, long_id in duplicate_pairs:

        short_id = str(short_id)
        long_id = str(long_id)

        short_vehicle = vehicles_by_id.get(short_id)
        long_vehicle = vehicles_by_id.get(long_id)

        if short_vehicle is None or long_vehicle is None:
            continue

        distance = distance_between(
            (
                short_vehicle["center_x"],
                short_vehicle["bottom_y"]
            ),
            (
                long_vehicle["center_x"],
                long_vehicle["bottom_y"]
            )
        )

        if distance <= SAMPLED_DUPLICATE_DISTANCE:
            suppress_ids.add(short_id)

    filtered_vehicles = [
        vehicle
        for vehicle in vehicles
        if str(vehicle["vehicle_id"]) not in suppress_ids
    ]

    return filtered_vehicles


# ============================================================
# GROUP QUEUE VEHICLES
# ============================================================

def find_queue_groups(vehicles):

    sorted_vehicles = sorted(
        vehicles,
        key=lambda item: item["bottom_y"],
        reverse=True
    )

    groups = []
    current_group = []

    for vehicle in sorted_vehicles:

        if not current_group:

            current_group.append(vehicle)
            continue

        previous = current_group[-1]

        vertical_gap = abs(
            vehicle["bottom_y"] - previous["bottom_y"]
        )

        if vertical_gap <= MAX_VEHICLE_GAP:

            current_group.append(vehicle)

        else:

            if len(current_group) >= MIN_QUEUE_VEHICLES:
                groups.append(current_group)

            current_group = [vehicle]

    if len(current_group) >= MIN_QUEUE_VEHICLES:
        groups.append(current_group)

    return groups


# ============================================================
# CALCULATE QUEUE LENGTH
# ============================================================

def calculate_queue_length(group):

    maximum_distance = 0.0

    for i in range(len(group)):

        for j in range(i + 1, len(group)):

            distance = distance_between(
                (
                    group[i]["center_x"],
                    group[i]["bottom_y"]
                ),
                (
                    group[j]["center_x"],
                    group[j]["bottom_y"]
                )
            )

            maximum_distance = max(
                maximum_distance,
                distance
            )

    return maximum_distance


# ============================================================
# QUEUE ESTIMATION
# ============================================================

def estimate_queues(positions, speeds, duplicate_pairs):

    print("\nStarting lane-aware queue estimation...")

    vehicle_positions = defaultdict(list)

    for row in positions:
        vehicle_positions[row["vehicle_id"]].append(row)

    for vehicle_id in vehicle_positions:
        vehicle_positions[vehicle_id].sort(
            key=lambda item: item["time_seconds"]
        )

    # Match baseline sampling: 0, 1, 2, ... 88 seconds.
    start_time = 0.0

    end_time = float(
        int(max(row["time_seconds"] for row in positions))
    )

    current_time = start_time

    queue_records = []
    intervals_analyzed = 0

    sampled_duplicates_removed = 0

    while current_time <= end_time:

        intervals_analyzed += 1

        lane_vehicles = {
            lane_name: []
            for lane_name in LANES
        }

        for vehicle_id, vehicle_rows in vehicle_positions.items():

            position = get_vehicle_position(
                vehicle_rows,
                current_time
            )

            if position is None:
                continue

            speed = get_vehicle_speed(
                speeds.get(vehicle_id, []),
                current_time
            )

            if speed is None:
                continue

            if speed > MAX_QUEUE_SPEED:
                continue

            lane = assign_lane(
                position["center_x"],
                position["bottom_y"]
            )

            if lane is None:
                continue

            lane_vehicles[lane].append({
                "vehicle_id": vehicle_id,
                "vehicle_type": position["vehicle_type"],
                "center_x": position["center_x"],
                "bottom_y": position["bottom_y"],
                "speed": speed
            })

        # ----------------------------------------------------
        # NEW: Remove sampled-time duplicate detections.
        # Only remove the shorter track when both members of
        # an audited duplicate pair are present in the same
        # lane and their sampled positions are within 6 pixels.
        # ----------------------------------------------------

        for lane_name, vehicles in lane_vehicles.items():

            filtered_vehicles = remove_sampled_duplicates(
                vehicles,
                duplicate_pairs
            )

            sampled_duplicates_removed += (
                len(vehicles) - len(filtered_vehicles)
            )

            lane_vehicles[lane_name] = filtered_vehicles

        # Find queue groups independently in each lane.
        for lane_name, vehicles in lane_vehicles.items():

            groups = find_queue_groups(vehicles)

            for group in groups:

                queue_length = calculate_queue_length(group)

                average_speed = sum(
                    item["speed"] for item in group
                ) / len(group)

                vehicle_ids = ";".join(
                    item["vehicle_id"]
                    for item in group
                )

                queue_records.append({
                    "camera_id": CAMERA_ID,
                    "time_seconds": round(current_time, 2),
                    "lane_id": lane_name,
                    "queue_vehicle_count": len(group),
                    "queue_length_pixels": round(queue_length, 2),
                    "average_queue_speed_pixels_per_second": round(
                        average_speed, 2
                    ),
                    "queue_status": "Queue",
                    "vehicle_ids": vehicle_ids
                })

        current_time += TIME_INTERVAL

    print(
        "Additional sampled-time duplicate records removed:",
        sampled_duplicates_removed
    )

    return queue_records, intervals_analyzed


# ============================================================
# SAVE QUEUE RESULTS
# ============================================================

def save_queue_results(queue_records):

    fieldnames = [
        "camera_id",
        "time_seconds",
        "lane_id",
        "queue_vehicle_count",
        "queue_length_pixels",
        "average_queue_speed_pixels_per_second",
        "queue_status",
        "vehicle_ids"
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(queue_records)


# ============================================================
# MAIN
# ============================================================

def main():

    positions = load_positions()

    speeds = load_speeds()

    # Detect and filter likely duplicate tracker records.
    clean_positions, duplicate_pairs = detect_duplicate_tracks(
        positions
    )

    # Estimate queues using cleaned positions and duplicate pairs.
    queue_records, intervals_analyzed = estimate_queues(
        clean_positions,
        speeds,
        duplicate_pairs
    )

    save_queue_results(queue_records)

    lane_counts = defaultdict(int)

    for record in queue_records:
        lane_counts[record["lane_id"]] += 1

    print("\nDUPLICATE-AWARE QUEUE ESTIMATION COMPLETE")
    print("-----------------------------------------")

    print("Time intervals analyzed:", intervals_analyzed)
    print("Queue records detected:", len(queue_records))

    print("\nQueue records by lane:")

    for lane_name in LANES:
        print(
            lane_name,
            ":",
            lane_counts[lane_name]
        )

    print("\nQueue output saved:", OUTPUT_FILE)
    print("Duplicate audit saved:", DUPLICATE_AUDIT_FILE)


if __name__ == "__main__":
    main()
