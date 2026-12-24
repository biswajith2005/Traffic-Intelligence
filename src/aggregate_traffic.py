
import csv
from pathlib import Path
from collections import defaultdict

INPUT_FILE = Path("outputs/line_crossing_counts.csv")
OUTPUT_FILE = Path("outputs/time_window_traffic_counts.csv")

WINDOW_SECONDS = 60

VEHICLE_TYPES = ["Car", "Motorcycle", "Bus", "Truck"]
DIRECTIONS = ["Upward", "Downward"]

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

# Store counts for each time window.
windows = defaultdict(lambda: {
    f"{vehicle}_{direction}": 0
    for vehicle in VEHICLE_TYPES
    for direction in DIRECTIONS
})

with open(INPUT_FILE, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    required_columns = {
        "time_seconds", "vehicle_type", "direction"
    }

    if not required_columns.issubset(reader.fieldnames or []):
        raise ValueError("Input CSV is missing required columns.")

    for row in reader:
        timestamp = float(row["time_seconds"])
        vehicle = row["vehicle_type"].strip()
        direction = row["direction"].strip()

        if vehicle not in VEHICLE_TYPES:
            continue

        if direction not in DIRECTIONS:
            continue

        window_start = int(timestamp // WINDOW_SECONDS) * WINDOW_SECONDS

        key = f"{vehicle}_{direction}"
        windows[window_start][key] += 1

# Prepare output columns.
fieldnames = ["window_start_seconds", "window_end_seconds"]

for vehicle in VEHICLE_TYPES:
    for direction in DIRECTIONS:
        fieldnames.append(f"{vehicle.lower()}_{direction.lower()}")

fieldnames.extend([
    "total_upward",
    "total_downward",
    "total_crossings"
])

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()

    for start in sorted(windows):
        counts = windows[start]

        output_row = {
            "window_start_seconds": start,
            "window_end_seconds": start + WINDOW_SECONDS
        }

        for vehicle in VEHICLE_TYPES:
            for direction in DIRECTIONS:
                key = f"{vehicle}_{direction}"
                output_row[key.lower()] = counts[key]

        upward = sum(
            counts[f"{vehicle}_Upward"]
            for vehicle in VEHICLE_TYPES
        )

        downward = sum(
            counts[f"{vehicle}_Downward"]
            for vehicle in VEHICLE_TYPES
        )

        output_row["total_upward"] = upward
        output_row["total_downward"] = downward
        output_row["total_crossings"] = upward + downward

        writer.writerow(output_row)

print("\nTIME-WINDOW AGGREGATION COMPLETED")
print("=" * 45)
print("Window duration:", WINDOW_SECONDS, "seconds")
print("Number of windows:", len(windows))
print("Output:", OUTPUT_FILE)
print(
    "Total aggregated crossings:",
    sum(
        sum(counts.values())
        for counts in windows.values()
    )
)
