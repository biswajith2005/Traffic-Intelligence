
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "outputs" / "traffic_features.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Read traffic dataset
data = pd.read_csv(CSV_PATH)

# 1. Total vehicle count over time
plt.figure(figsize=(12, 5))
plt.plot(data["Time_Seconds"], data["Total_Vehicles"],
         label="Total Vehicles")

plt.xlabel("Time (seconds)")
plt.ylabel("Number of Vehicles")
plt.title("Traffic Vehicle Count Over Time")
plt.grid(True)
plt.legend()
plt.tight_layout()

path = OUTPUT_DIR / "traffic_count_graph.png"
plt.savefig(path, dpi=300)
plt.close()
print("Saved:", path)


# 2. Left vs Right vehicle count
plt.figure(figsize=(12, 5))
plt.plot(data["Time_Seconds"], data["Left_Total_Vehicles"],
         label="Left Carriageway")
plt.plot(data["Time_Seconds"], data["Right_Total_Vehicles"],
         label="Right Carriageway")

plt.xlabel("Time (seconds)")
plt.ylabel("Number of Vehicles")
plt.title("Vehicle Count: Left vs Right Carriageway")
plt.grid(True)
plt.legend()
plt.tight_layout()

path = OUTPUT_DIR / "traffic_side_comparison.png"
plt.savefig(path, dpi=300)
plt.close()
print("Saved:", path)


# 3. Left vs Right occupancy
plt.figure(figsize=(12, 5))
plt.plot(data["Time_Seconds"], data["Left_Occupancy_Percent"],
         label="Left Occupancy")
plt.plot(data["Time_Seconds"], data["Right_Occupancy_Percent"],
         label="Right Occupancy")

plt.xlabel("Time (seconds)")
plt.ylabel("Vehicle Bounding-Box Occupancy (%)")
plt.title("Road Occupancy: Left vs Right Carriageway")
plt.grid(True)
plt.legend()
plt.tight_layout()

path = OUTPUT_DIR / "traffic_side_occupancy.png"
plt.savefig(path, dpi=300)
plt.close()
print("Saved:", path)


# 4. Combined road occupancy
plt.figure(figsize=(12, 5))
plt.plot(data["Time_Seconds"],
         data["Vehicle_Occupancy_Percent"],
         label="Combined Road Occupancy")

plt.xlabel("Time (seconds)")
plt.ylabel("Vehicle Bounding-Box Occupancy (%)")
plt.title("Combined Road Occupancy Over Time")
plt.grid(True)
plt.legend()
plt.tight_layout()

path = OUTPUT_DIR / "traffic_occupancy_graph.png"
plt.savefig(path, dpi=300)
plt.close()
print("Saved:", path)

print("\nAll four traffic graphs generated successfully!")
