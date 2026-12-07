
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "outputs" / "traffic_features.csv"
OUTPUT_PATH = PROJECT_DIR / "outputs" / "traffic_congestion_classified.csv"

# Read traffic data
data = pd.read_csv(CSV_PATH)

# Calculate 1-second rolling average
data["Smoothed_Occupancy"] = (
    data["Vehicle_Occupancy_Percent"]
    .rolling(window=30, min_periods=1)
    .mean()
)

# Derive thresholds from this dataset
low_threshold = data["Smoothed_Occupancy"].quantile(0.3333)
high_threshold = data["Smoothed_Occupancy"].quantile(0.6667)

# Classify congestion
def classify(value):
    if value <= low_threshold:
        return "Low"
    elif value <= high_threshold:
        return "Medium"
    else:
        return "High"

data["Congestion_Level"] = (
    data["Smoothed_Occupancy"].apply(classify)
)

# Save classified dataset
data.to_csv(OUTPUT_PATH, index=False)

print("Congestion classification completed!")
print(f"Low threshold: {low_threshold:.2f}%")
print(f"High threshold: {high_threshold:.2f}%")

print("\nCongestion distribution:")
print(data["Congestion_Level"].value_counts())

print("\nSaved:", OUTPUT_PATH)
