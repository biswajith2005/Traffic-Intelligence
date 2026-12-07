# Traffic Congestion Monitoring and Analysis Using YOLO

## 1. Project Overview

Traffic Congestion Monitoring and Analysis is a computer vision-based project that analyzes road traffic from recorded video footage using the YOLO object detection model.

The system detects vehicles, estimates vehicle occupancy within defined road regions, compares traffic conditions on the left and right sides of the road, and classifies traffic congestion into three levels: Low, Medium, and High.

The project currently performs **offline video analysis** using recorded traffic footage.

## 2. Problem Statement

Traffic congestion affects road efficiency, increases travel time, and makes traffic management difficult.

Manual traffic monitoring can be time-consuming. This project explores how computer vision can help analyze traffic conditions automatically by detecting vehicles and estimating road occupancy from video footage.

## 3. Key Features

- **Vehicle Detection:** Detects cars, motorcycles, buses, and trucks using YOLO.
- **Vehicle Tracking:** Tracks detected vehicles across video frames using YOLO tracking and ByteTrack.
- **Road Region Identification:** Uses Region of Interest (ROI) polygons to analyze two sides of the road separately.
- **Vehicle Counting:** Calculates vehicle counts for each frame.
- **Occupancy Estimation:** Estimates the percentage of road ROI covered by detected vehicle bounding boxes.
- **Side-wise Traffic Analysis:** Compares vehicle counts and occupancy between left and right road regions.
- **Congestion Classification:** Classifies traffic into Low, Medium, and High congestion levels.
- **Data Visualization:** Generates graphs showing vehicle counts, occupancy and congestion patterns over time.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO11n | Vehicle detection |
| Ultralytics | YOLO implementation and tracking |
| OpenCV | Video processing and image operations |
| ByteTrack | Multi-object tracking |
| NumPy | ROI and array operations |
| Pandas | Traffic data processing |
| Matplotlib | Data visualization |

## 5. Project Workflow

1. Load recorded traffic video.
2. Read video frames using OpenCV.
3. Detect vehicles using YOLO11n.
4. Identify vehicles belonging to the selected road regions using ROI polygons.
5. Calculate vehicle counts and occupancy percentages.
6. Store frame-level traffic information in a CSV file.
7. Apply a 30-frame rolling average to smooth occupancy values.
8. Calculate percentile-based thresholds.
9. Classify congestion into Low, Medium, and High.
10. Generate visualizations and analyze congestion periods.

## 6. Project Structure

```text
TrafficCongestionProject/
│
├── data/
│   ├── images/
│   └── videos/
│
├── outputs/
│   ├── inspection_frames/
│   ├── traffic_features.csv
│   ├── traffic_congestion_classified.csv
│   ├── traffic_count_graph.png
│   ├── traffic_side_comparison.png
│   ├── traffic_side_occupancy.png
│   ├── traffic_occupancy_graph.png
│   ├── congestion_levels_graph.png
│   └── tracked_traffic.mp4
│
├── src/
│   ├── detect_vehicles.py
│   ├── track_vehicles.py
│   ├── traffic_features.py
│   ├── classify_congestion.py
│   ├── visualize_traffic.py
│   ├── visualize_congestion.py
│   ├── diagnose_frame.py
│   ├── inspect_traffic_frames.py
│   ├── video_reader.py
│   ├── first_opencv.py
│   └── load_traffic_image.py
│
├── yolo11n.pt
├── .gitignore
└── README.md
```

## 7. Installation and Setup

### Prerequisites

- Python installed
- Git
- Visual Studio Code or another Python IDE

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd TrafficCongestionProject
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install ultralytics opencv-python numpy pandas matplotlib lap
```

### Step 4: Add traffic video

Place your traffic video inside:

```text
data/videos/
```

Update the video path in `src/traffic_features.py` if you want to analyze a different video.

Ensure the YOLO model weights (`yolo11n.pt`) are available in the project root or at the model path configured in the scripts.

## 8. How to Run the Project

Execute the scripts from the project root directory.

### Step 1: Vehicle Detection

```bash
python src/detect_vehicles.py
```

Detects vehicles in a traffic image.

### Step 2: Vehicle Tracking

```bash
python src/track_vehicles.py
```

Tracks vehicles across video frames.

### Step 3: Extract Traffic Features

```bash
python src/traffic_features.py
```

Generates frame-level vehicle counts and occupancy measurements.

Output:

```text
outputs/traffic_features.csv
```

### Step 4: Visualize Traffic Features

```bash
python src/visualize_traffic.py
```

Generates traffic analysis graphs.

### Step 5: Classify Traffic Congestion

```bash
python src/classify_congestion.py
```

Classifies traffic into Low, Medium, and High congestion levels.

Output:

```text
outputs/traffic_congestion_classified.csv
```

### Step 6: Visualize Congestion Levels

```bash
python src/visualize_congestion.py
```

Generates the congestion-level graph.

## 9. Output and Visualizations

The project generates the following visualizations:

| Output | Description |
|---|---|
| `vehicle_count.jpg` | Vehicle detection result |
| `tracked_traffic.mp4` | Tracked traffic video |
| `traffic_count_graph.png` | Total vehicle count over time |
| `traffic_side_comparison.png` | Left-side vs right-side vehicle counts |
| `traffic_side_occupancy.png` | Occupancy comparison between road regions |
| `traffic_occupancy_graph.png` | Overall vehicle occupancy over time |
| `congestion_levels_graph.png` | Congestion classification over time |

## 10. Congestion Classification Methodology

The project estimates congestion using vehicle occupancy percentage.

**Vehicle Occupancy:**

The occupancy percentage is calculated by dividing the number of pixels covered by detected vehicle bounding boxes within the road ROI by the total number of pixels in that road ROI, then multiplying by 100.

**Smoothing:**

A 30-frame rolling average is applied to occupancy values to reduce frame-level fluctuations.

**Classification:**

The 33.33rd and 66.67th percentiles of the smoothed occupancy values are used as thresholds.

- Low: Occupancy at or below the 33.33rd percentile.
- Medium: Occupancy above the 33.33rd percentile and at or below the 66.67th percentile.
- High: Occupancy above the 66.67th percentile.

These thresholds are calculated from the analyzed video. They are dataset-relative thresholds, not universal traffic congestion standards.

## 11. Experimental Results

The current analysis was performed on a recorded traffic video with the following properties:

| Parameter | Value |
|---|---:|
| Video resolution | 1280 × 720 |
| Frame rate | Approximately 29.97 FPS |
| Processed frames | 2,647 |
| Video duration | Approximately 88.32 seconds |
| Road regions analyzed | 2 |

### Vehicle Analysis

| Metric | Result |
|---|---:|
| Average vehicles per frame | 15.69 |
| Average left-side vehicles per frame | 5.55 |
| Average right-side vehicles per frame | 10.14 |
| Average combined occupancy | 15.09% |

### Congestion Analysis

| Congestion Level | Total Duration | Continuous Periods |
|---|---:|---:|
| Low | 29.43 seconds | 10 |
| Medium | 29.46 seconds | 17 |
| High | 29.43 seconds | 8 |

The longest continuous high-congestion period lasted approximately 13.71 seconds.

**Note:** The nearly equal durations across congestion categories are a consequence of percentile-based classification. They should not be interpreted as independently validated traffic conditions.

## 12. Current Limitations

- The current implementation analyzes recorded videos rather than a live traffic camera stream.
- ROI coordinates are manually defined and may need adjustment for different camera angles.
- Bounding-box occupancy is an approximation and does not directly measure physical road density.
- Congestion thresholds are derived from the analyzed video and require further calibration.
- Detection and classification results have not yet been validated against manually annotated ground-truth data.
- Performance may vary depending on video quality, lighting, occlusion and camera perspective.

## 13. Future Enhancements

- Real-time traffic monitoring using live CCTV feeds.
- Improved ROI calibration for different road layouts.
- More robust vehicle tracking and counting.
- Traffic congestion prediction using historical data.
- Adaptive congestion thresholds validated against ground-truth observations.
- Traffic analytics dashboard with downloadable reports.
- Testing across multiple road videos and environmental conditions.

## 14. Project Status

The current implementation includes vehicle detection, video tracking, two-region traffic analysis, occupancy estimation, percentile-based congestion classification and visualization.

Further validation and temporal stabilization are planned to improve the reliability of congestion classification.

---

**Developed using Python, YOLO11n, OpenCV and Computer Vision.**