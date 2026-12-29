
from pathlib import Path
import csv
from collections import defaultdict

INPUT_CSV = Path("outputs/traffic_features.csv")
OUTPUT_CSV = Path("outputs/traffic_density_summary.csv")

WINDOW_SECONDS = 60

# Features to summarize
numeric_fields = [
    "Cars", "Motorcycles", "Buses", "Trucks",
    "Total_Vehicles", "Vehicle_Occupancy_Percent",
    "Left_Total_Vehicles", "Left_Occupancy_Percent",
    "Right_Total_Vehicles", "Right_Occupancy_Percent"
]

# Store observations in time windows
windows = defaultdict(list)

with open(INPUT_CSV, "r", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        timestamp = float(row["Time_Seconds"])
        window_start = int(timestamp // WINDOW_SECONDS) * WINDOW_SECONDS

        observation = {
            field: float(row[field])
            for field in numeric_fields
        }

        windows[window_start].append(observation)

# Output columns
fieldnames = [
    "Window_Start_Seconds",
    "Window_End_Seconds",
    "Frames_Analyzed",
    "Average_Total_Vehicles",
    "Maximum_Total_Vehicles",
    "Average_Cars",
    "Average_Motorcycles",
    "Average_Buses",
    "Average_Trucks",
    "Average_Occupancy_Percent",
    "Average_Left_Vehicles",
    "Average_Left_Occupancy_Percent",
    "Average_Right_Vehicles",
    "Average_Right_Occupancy_Percent"
]

with open(OUTPUT_CSV, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()

    for window_start in sorted(windows):
        observations = windows[window_start]
        frame_count = len(observations)

        def average(field):
            return round(
                sum(item[field] for item in observations) / frame_count,
                2
            )

        maximum_vehicles = max(
            item["Total_Vehicles"] for item in observations
        )

        row = {
            "Window_Start_Seconds": window_start,
            "Window_End_Seconds": window_start + WINDOW_SECONDS,
            "Frames_Analyzed": frame_count,
            "Average_Total_Vehicles": average("Total_Vehicles"),
            "Maximum_Total_Vehicles": int(maximum_vehicles),
            "Average_Cars": average("Cars"),
            "Average_Motorcycles": average("Motorcycles"),
            "Average_Buses": average("Buses"),
            "Average_Trucks": average("Trucks"),
            "Average_Occupancy_Percent": average(
                "Vehicle_Occupancy_Percent"
            ),
            "Average_Left_Vehicles": average("Left_Total_Vehicles"),
            "Average_Left_Occupancy_Percent": average(
                "Left_Occupancy_Percent"
            ),
            "Average_Right_Vehicles": average("Right_Total_Vehicles"),
            "Average_Right_Occupancy_Percent": average(
                "Right_Occupancy_Percent"
            )
        }

        writer.writerow(row)

print("\nTRAFFIC DENSITY SUMMARY COMPLETED")
print("======================================")
print(f"Window duration: {WINDOW_SECONDS} seconds")
print(f"Number of windows: {len(windows)}")
print(f"Output saved: {OUTPUT_CSV}")
print(f"Total frames summarized: {sum(len(v) for v in windows.values())}")
