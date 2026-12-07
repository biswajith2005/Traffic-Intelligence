
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = PROJECT_DIR / "outputs" / "traffic_congestion_classified.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

data = pd.read_csv(CSV_PATH)

colors = {
    "Low": "green",
    "Medium": "orange",
    "High": "red"
}

plt.figure(figsize=(14, 6))

for level, color in colors.items():
    subset = data[data["Congestion_Level"] == level]

    plt.scatter(
        subset["Time_Seconds"],
        subset["Smoothed_Occupancy"],
        color=color,
        label=level,
        s=8
    )

plt.xlabel("Time (seconds)")
plt.ylabel("Smoothed Vehicle Occupancy (%)")
plt.title("Traffic Congestion Levels Over Time")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

graph_path = OUTPUT_DIR / "congestion_levels_graph.png"

plt.savefig(graph_path, dpi=300)
plt.close()

print("Congestion graph saved:", graph_path)
