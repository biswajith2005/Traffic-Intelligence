import csv
import statistics
from pathlib import Path
from collections import defaultdict, Counter

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs"
WINDOW_SIZE = 60

def read_csv(filename):
    with open(OUT / filename, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def write_csv(filename, rows):
    if not rows:
        print(f"No records to write: {filename}")
        return

    with open(OUT / filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

# 1. Camera metadata
cameras = read_csv("camera_registry.csv")
camera = next(r for r in cameras if r["camera_id"] == "Road_01")

duration = float(camera["duration_seconds"])
window_count = int((duration + WINDOW_SIZE - 1) // WINDOW_SIZE)

# 2. Vehicle crossing counts
crossings = read_csv("time_window_traffic_counts.csv")

# 3. Traffic density
density = read_csv("traffic_density_summary.csv")

# 4. Speed estimates grouped by midpoint
speed_groups = defaultdict(list)

for r in read_csv("vehicle_speed_estimates.csv"):
    midpoint = (
        float(r["start_time"]) + float(r["end_time"])
    ) / 2

    window = int(midpoint // WINDOW_SIZE)

    if window < window_count:
        speed_groups[window].append(float(r["speed_pixels_per_second"]))

# 5. Queue records grouped by time
queue_groups = defaultdict(list)

for r in read_csv("queue_length_estimates_deduplicated.csv"):
    if r["camera_id"] != "Road_01":
        continue

    window = int(float(r["time_seconds"]) // WINDOW_SIZE)

    if window < window_count:
        queue_groups[window].append(r)

# 6. Congestion labels grouped by time
congestion_groups = defaultdict(Counter)

for r in read_csv("traffic_congestion_classified.csv"):
    window = int(float(r["Time_Seconds"]) // WINDOW_SIZE)

    if window < window_count:
        congestion_groups[window][r["Congestion_Level"]] += 1

# 7. Build final table
final_rows = []

for window in range(window_count):
    start = window * WINDOW_SIZE
    end = min(start + WINDOW_SIZE, duration)

    count_row = next(
        (r for r in crossings if int(float(r["window_start_seconds"])) == start),
        {}
    )

    density_row = next(
        (r for r in density if int(float(r["Window_Start_Seconds"])) == start),
        {}
    )

    speeds = speed_groups.get(window, [])
    queues = queue_groups.get(window, [])
    labels = congestion_groups.get(window, Counter())

    total_labels = sum(labels.values())

    average_speed = (
        sum(speeds) / len(speeds) if speeds else ""
    )

    mean_queue_speed = (
        sum(float(q["average_queue_speed_pixels_per_second"]) for q in queues)
        / len(queues) if queues else ""
    )

    row = {
        "camera_id": "Road_01",
        "video_filename": camera["video_filename"],
        "window_start_seconds": round(start, 2),
        "window_end_seconds": round(end, 2),
        "fps": camera["fps"],
        "resolution": f'{camera["width"]}x{camera["height"]}',

        "car_upward": count_row.get("car_upward", ""),
        "car_downward": count_row.get("car_downward", ""),
        "motorcycle_upward": count_row.get("motorcycle_upward", ""),
        "motorcycle_downward": count_row.get("motorcycle_downward", ""),
        "bus_upward": count_row.get("bus_upward", ""),
        "bus_downward": count_row.get("bus_downward", ""),
        "truck_upward": count_row.get("truck_upward", ""),
        "truck_downward": count_row.get("truck_downward", ""),
        "total_crossings": count_row.get("total_crossings", ""),

        "frames_analyzed": density_row.get("Frames_Analyzed", ""),
        "average_total_vehicles": density_row.get("Average_Total_Vehicles", ""),
        "maximum_total_vehicles": density_row.get("Maximum_Total_Vehicles", ""),
        "average_occupancy_percent": density_row.get("Average_Occupancy_Percent", ""),

        "speed_estimate_count": len(speeds),
        "average_speed_pixels_per_second": round(average_speed, 3) if speeds else "",
        "median_speed_pixels_per_second": (
            round(statistics.median(speeds), 3) if speeds else ""
        ),

        "queue_observation_count": len(queues),
        "maximum_queue_vehicle_count": (
            max(int(q["queue_vehicle_count"]) for q in queues) if queues else 0
        ),
        "maximum_queue_length_pixels": (
            max(float(q["queue_length_pixels"]) for q in queues) if queues else 0
        ),
        "average_queue_speed_pixels_per_second": (
            round(mean_queue_speed, 3) if queues else ""
        ),

        "classified_frames": total_labels,
        "low_congestion_frames": labels.get("Low", 0),
        "medium_congestion_frames": labels.get("Medium", 0),
        "high_congestion_frames": labels.get("High", 0),
        "dominant_congestion_level": (
            labels.most_common(1)[0][0] if labels else ""
        )
    }

    final_rows.append(row)

output_file = "final_traffic_feature_table.csv"
write_csv(output_file, final_rows)

print("\nFINAL TRAFFIC FEATURE TABLE CREATED")
print("=" * 65)
print("Camera:", camera["camera_id"])
print("Video duration:", duration, "seconds")
print("Time windows:", len(final_rows))

for row in final_rows:
    print(
        f'{row["window_start_seconds"]}-{row["window_end_seconds"]} sec | '
        f'Crossings: {row["total_crossings"]} | '
        f'Speed records: {row["speed_estimate_count"]} | '
        f'Queue observations: {row["queue_observation_count"]} | '
        f'Congestion frames: {row["classified_frames"]}'
    )

print(f"\nSaved: outputs/{output_file}")


