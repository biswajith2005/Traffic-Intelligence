
import csv
import os
from collections import Counter

# ==========================================
# TASK 1 VALIDATION SETTINGS
# ==========================================

CSV_PATH = "outputs/line_crossing_counts.csv"
VIDEO_PATH = "outputs/tracked_traffic.mp4"

EXPECTED_TYPES = {
    "Car",
    "Motorcycle",
    "Bus",
    "Truck"
}

EXPECTED_DIRECTIONS = {
    "up",
    "down"
}

# ==========================================
# 1. CHECK OUTPUT FILES
# ==========================================

print("\nTASK 1 - VIRTUAL LINE CROSSING VALIDATION")
print("=" * 48)

for path in [CSV_PATH, VIDEO_PATH]:
    if os.path.exists(path):
        print(
            f"PASS: {path} exists "
            f"({os.path.getsize(path):,} bytes)"
        )
    else:
        print(f"FAIL: {path} is missing")

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(CSV_PATH)

# ==========================================
# 2. READ CSV
# ==========================================

with open(CSV_PATH, "r", newline="") as file:
    reader = csv.DictReader(file)

    required_columns = {
        "frame",
        "time_seconds",
        "vehicle_id",
        "vehicle_type",
        "direction"
    }

    actual_columns = set(reader.fieldnames or [])

    missing = required_columns - actual_columns

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    rows = list(reader)

print(f"\nTotal crossing records: {len(rows)}")

# ==========================================
# 3. VALIDATE EACH RECORD
# ==========================================

type_counts = Counter()
direction_counts = Counter()

vehicle_ids = []
invalid_rows = []

timestamps = []

for row_number, row in enumerate(rows, start=2):

    try:
        frame = int(row["frame"])
        timestamp = float(row["time_seconds"])
        vehicle_id = row["vehicle_id"].strip()
        vehicle_type = row["vehicle_type"].strip().title()
        direction = row["direction"].strip().lower()

        direction = {
            "upward": "up",
            "downward": "down"
        }.get(direction, direction)
        if frame <= 0:
            raise ValueError("Invalid frame")

        if timestamp < 0:
            raise ValueError("Negative timestamp")

        if not vehicle_id:
            raise ValueError("Missing vehicle ID")

        if vehicle_type not in EXPECTED_TYPES:
            raise ValueError("Unknown vehicle type")

        if direction not in EXPECTED_DIRECTIONS:
            raise ValueError("Unknown direction")

        vehicle_ids.append(vehicle_id)
        timestamps.append(timestamp)

        type_counts[vehicle_type] += 1
        direction_counts[direction] += 1

    except (ValueError, TypeError, KeyError) as error:
        invalid_rows.append((row_number, str(error)))

# ==========================================
# 4. CHECK DUPLICATE VEHICLE IDs
# ==========================================

id_counts = Counter(vehicle_ids)

duplicate_ids = {
    vehicle_id: count
    for vehicle_id, count in id_counts.items()
    if count > 1
}

unique_crossing_ids = len(set(vehicle_ids))

print("\nRECORD VALIDATION")
print("-" * 48)

print(f"Valid records: {len(rows) - len(invalid_rows)}")
print(f"Invalid records: {len(invalid_rows)}")
print(f"Unique vehicle IDs in crossing CSV: {unique_crossing_ids}")
print(f"Repeated vehicle IDs: {len(duplicate_ids)}")

if invalid_rows:
    print("\nInvalid row details:")
    for item in invalid_rows[:10]:
        print(item)

if duplicate_ids:
    print("\nRepeated ID details:")
    for vehicle_id, count in list(duplicate_ids.items())[:10]:
        print(f"ID {vehicle_id}: {count} records")

# ==========================================
# 5. DISPLAY COUNTS
# ==========================================

print("\nCROSSINGS BY VEHICLE TYPE")
print("-" * 48)

for vehicle_type in sorted(EXPECTED_TYPES):
    print(
        f"{vehicle_type:15}: "
        f"{type_counts[vehicle_type]}"
    )

print("\nCROSSINGS BY DIRECTION")
print("-" * 48)

for direction in sorted(EXPECTED_DIRECTIONS):
    print(
        f"{direction:15}: "
        f"{direction_counts[direction]}"
    )

print("\nTOTAL CROSSINGS")
print("-" * 48)

print(f"Upward crossings: {direction_counts['up']}")
print(f"Downward crossings: {direction_counts['down']}")
print(f"Total: {sum(direction_counts.values())}")

if timestamps:
    print(f"Earliest crossing: {min(timestamps):.2f} seconds")
    print(f"Latest crossing: {max(timestamps):.2f} seconds")

# ==========================================
# 6. FINAL AUTOMATED ASSESSMENT
# ==========================================

print("\nAUTOMATED VALIDATION")
print("-" * 48)

checks = {
    "CSV contains crossing records": len(rows) > 0,
    "All records are valid": len(invalid_rows) == 0,
    "No repeated tracker IDs": len(duplicate_ids) == 0,
    "Both directions recorded": (
        direction_counts["up"] > 0
        and direction_counts["down"] > 0
    ),
    "All four vehicle types recorded": (
        all(type_counts[t] > 0 for t in EXPECTED_TYPES)
    )
}

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'CHECK'}: {name}")

if all(checks.values()):
    print("\nAUTOMATED CHECKS PASSED.")
    print("Manual video verification is still required.")
else:
    print("\nSOME CHECKS NEED INVESTIGATION.")
