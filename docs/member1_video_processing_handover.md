
# Member 1 - Video Processing Handover

## 1. Purpose

This document describes the video-processing pipeline and outputs prepared by Member 1 for integration with Member 2's traffic congestion prediction module.

## 2. Pipeline Overview

1. Video inspection and metadata extraction.
2. Vehicle detection and tracking.
3. Vehicle class verification.
4. Virtual line-crossing detection.
5. Time-window aggregation.
6. Approximate vehicle speed estimation.
7. Traffic density estimation.
8. Experimental lane-aware queue estimation.
9. Camera identification.
10. Integrated feature table generation.
11. Pipeline validation.

## 3. Main Input Video

- Camera ID: Road_01
- Video: 4K camera example for Traffic Monitoring Road.mp4
- Resolution: 1280 x 720
- Frame rate: approximately 29.97 FPS
- Frames: 2,652
- Duration: approximately 88.49 seconds

Seven videos were readable and registered. The complete integrated pipeline documented here was run on Road_01 only.

## 4. Main Output Files

| File | Description |
|---|---|
| outputs/camera_registry.csv | Video-source IDs and metadata |
| outputs/tracked_traffic.mp4 | Annotated tracking video |
| outputs/line_crossing_counts.csv | Line-crossing events |
| outputs/time_window_traffic_counts.csv | Aggregated crossing counts |
| outputs/vehicle_position_history.csv | Vehicle positions across frames |
| outputs/vehicle_speed_estimates.csv | Approximate speed estimates |
| outputs/vehicle_speed_summary.csv | Per-vehicle speed summary |
| outputs/traffic_features.csv | Frame-level traffic features |
| outputs/traffic_density_summary.csv | Density summary |
| outputs/queue_length_estimates_deduplicated.csv | Experimental queue observations |
| outputs/duplicate_track_audit.csv | Potential duplicate tracker audit |
| outputs/final_traffic_feature_table.csv | Integrated time-window features |
| outputs/pipeline_validation_report.csv | Validation report |

## 5. Integrated Feature Table

Main file: `outputs/final_traffic_feature_table.csv`

It currently contains two rows, one for each 60-second window.

| Window | Crossings | Frames | Speed estimates | Queue observations |
|---|---:|---:|---:|---:|
| 0–60 seconds | 56 | 1,799 | 16,620 | 9 |
| 60–88.49 seconds | 57 | 848 | 11,839 | 1 |

Features include camera ID, timestamps, crossing counts, vehicle counts, occupancy, speed, queue measurements and congestion classifications.

## 6. Feature Units

| Feature | Unit / interpretation |
|---|---|
| total_crossings | Tracked-ID crossing events |
| average_total_vehicles | Average detected vehicles per frame |
| maximum_total_vehicles | Maximum vehicles in a frame |
| average_occupancy_percent | Image-based ROI occupancy |
| average_speed_pixels_per_second | Approximate image-plane speed |
| median_speed_pixels_per_second | Median image-plane speed |
| maximum_queue_length_pixels | Estimated queue extent in pixels |
| queue_observation_count | Positive queue observations |
| low_congestion_frames | Frames classified Low |
| medium_congestion_frames | Frames classified Medium |
| high_congestion_frames | Frames classified High |
| dominant_congestion_level | Most frequent classification |

## 7. Limitations

1. Speed is in pixels per second, not km/h. No physical camera calibration has been performed.
2. Occupancy is an image-based proxy, not vehicles/km.
3. Queue estimation is experimental and has not been validated against ground truth.
4. Congestion labels are heuristic classifications, not independently verified ground truth.
5. Camera IDs identify project video sources, not verified physical CCTV installations.
6. Tracker IDs may fragment or change and do not guarantee unique physical vehicles.
7. Missing queue records must not automatically be interpreted as no congestion.
8. Two integrated rows are insufficient for meaningful predictive model training.
9. The complete integrated pipeline has not been run across all seven readable videos.

## 8. Guidance for Member 2

Use `outputs/final_traffic_feature_table.csv` for initial interface integration and schema inspection.

Example Python loading code:

```python
import csv

file_path = "outputs/final_traffic_feature_table.csv"

with open(file_path, newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

print("Number of time windows:", len(rows))

for row in rows:
    print(
        row["camera_id"],
        row["window_start_seconds"],
        row["dominant_congestion_level"]
    )
```

Before model training:

- Process more videos and generate more time windows.
- Preserve chronological order and camera IDs.
- Define prediction targets and forecasting horizons.
- Check missing values and feature units.
- Do not treat heuristic outputs as ground-truth labels.
- Use chronological train/validation/test splits to avoid data leakage.
- Do not combine pixel-based speed values with METR-LA speeds in mph without proper calibration and conversion.

## 9. Validation Status

Validation report: `outputs/pipeline_validation_report.csv`

- 13/13 required files present.
- 11 CSV files readable.
- Seven readable videos and one invalid video identified.
- 113 line-crossing records checked.
- 28,459 speed estimates checked for numerical validity.
- 10 queue observations checked for numerical validity.
- Two integrated time windows generated.
- Integrated totals matched their source outputs.

These checks establish structural and numerical consistency, not real-world measurement accuracy or prediction accuracy.

## 10. Handover Status

Member 1 has completed the implementation and initial pipeline validation for Road_01.

The integrated feature table is ready for initial inspection and interface integration by Member 2. Additional video processing, physical calibration, ground-truth collection and validation are required before meaningful predictive model training.
