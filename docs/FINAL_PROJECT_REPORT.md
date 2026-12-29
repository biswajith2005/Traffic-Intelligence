# Final Project Report — Cost-Aware Multimodal AI for Traffic Congestion Prediction and Early Warning Using Optimized Camera Placement

> **Evaluation & Scope Statement:** Member 1 analyzes recorded single-camera traffic footage offline. Member 2 provides a frozen METR-LA forecasting and early-warning stack (`validation` split used here; `test` split untouched). Member 3 models a **simulated** 12-site / 14-segment road network and maps its 14 simulated segments to METR-LA's 207 sensors using a **synthetic software integration proxy**. No real-world physical camera deployment or field validation is claimed.

---

## 1. Project Objective & End-to-End Architecture

This project investigates how to monitor traffic, place roadside cameras under a fixed cost budget, handle camera outages gracefully, and forecast congestion and early-warning risk across partially observed road networks.

```text
[Member 1: Vision Feature Extraction (Offline Video)]
  YOLO11n + ByteTrack + Dual-ROI Occupancy -> traffic_features.csv, traffic_congestion_classified.csv
                                                                 (feature scale reference; single-camera)

[Member 3: Camera Network, Placement & Robustness]
  Phase 1 (src/camera_network.py)            -> 12 candidate sites, 14 road segments, cost & coverage matrix
  Phase 2 (src/optimize_camera_placement.py) -> Exhaustive & Greedy placement at $18,000 budget
  Phase 3 (src/camera_failure_simulation.py, -> Outage simulation, CameraDropoutMasker,
           src/missing_camera_robustness.py)    spatio-temporal recovery, explicit all-offline fallback

[Member 3 <-> Member 2 Integration (src/integrate_member2_forecasting.py)]
  Selected Cameras & Outages -> 14-Segment-to-207-Sensor Proxy Mask -> Member 2 FrozenStack (METR-LA validation)
                                                                      -> Speed Forecast (MAE/RMSE), Severity,
                                                                         Risk Probability, Duration & Early Warning
```

---

## 2. Team Member Contributions

### Member 1 — Computer Vision Detection, Tracking & Occupancy Baseline
- **Scripts:** `src/detect_vehicles.py`, `src/track_vehicles.py`, `src/traffic_features.py`, `src/classify_congestion.py`, `src/visualize_traffic.py`, `src/visualize_congestion.py` (plus exploratory/diagnostic scripts).
- **Functionality:** Detects `Car`, `Motorcycle`, `Bus`, and `Truck` using `yolo11n.pt`; tracks directional crossings across a virtual counting line with ByteTrack (`outputs/line_crossing_counts.csv`, `112` events); extracts frame-level vehicle counts and non-overlapping bounding-box occupancy across two ROI polygons (`outputs/traffic_features.csv`, `2,647` frames); and classifies `Low` / `Medium` / `High` congestion via 30-frame rolling occupancy percentiles (`outputs/traffic_congestion_classified.csv`).

### Member 2 — Frozen Forecasting & Coverage-Aware Early-Warning Stack
- **Snapshot Location:** `C:\Users\venka\Downloads\Member2_Forecasting_Restore\TrafficCongestionProject-feature-forecasting-early-warning` (`examples/member3_forecasting.py::FrozenStack`).
- **Functionality:** Uses a frozen cross-sensor GRU + MaskedAttention model (`AttentionForecast`, checkpoint `gru_attention.pt`) trained with dropout over 207 METR-LA highway loop sensors (`12` history steps / 60 min → `6` future 5-min steps / 30 min), paired with `HistoricalAverage` fallback when all visible sensors are offline, `predict_severity` (`FreeFlow`), `CoverageProbability`, `CoverageDuration`, and causal `CoverageWarning` early-warning decisions.

### Member 3 — Camera Network, Placement Optimization, Robustness & Integration
- **Phase 1 (`src/camera_network.py`, `configs/camera_network_simulated.json`):** Configurable 12-site / 14-segment / 17-edge simulated urban corridor with installation + 1-year maintenance costs, quality & binary coverage matrices, and `networkx` road/site graphs.
- **Phase 2 (`src/optimize_camera_placement.py`):** Evaluates 6 selection strategies (`greedy_cost_benefit`, `exhaustive_optimal`, `high_traffic`, `road_network_centrality`, `uniform_spatial`, `random_baseline`) at `$18,000` budget and across a `$3,000–$45,000` budget sweep.
- **Phase 3 (`src/camera_failure_simulation.py`, `src/missing_camera_robustness.py`, `src/run_member3_phase3.py`):** Simulates single, multi-camera, 10%–50% random dropout, intermittent burst, most-important-camera, and all-offline outages; evaluates causal temporal, empirically gated spatial-neighbor (`|r| >= 0.50` on calibration only), and hybrid recovery; provides `CameraDropoutMasker` and explicit `UNAVAILABLE_ALL_CAMERAS_OFFLINE` / `FALLBACK_HISTORICAL_AVERAGE` handling.
- **Integration (`src/integrate_member2_forecasting.py`):** Bridges Member 3's `$18,000` optimal placement and single/total outages to Member 2's `FrozenStack` via a deterministic 14-segment-to-207-sensor proxy mapping on METR-LA validation windows.

---

## 3. Summary of Experimental Results & Graphs

### A. Camera Placement Optimization (`$18,000` Budget, Simulated Network)
Full 12-site deployment costs `$43,140.00`. Under the `$18,000` budget:

| Method | Cameras | Total Cost | Segment Cov. | Traffic-Weighted Cov. | Quality-Weighted Cov. | Bottleneck Cov. | Selected Sites |
|---|---:|---:|---:|---:|---:|---:|---|
| `exhaustive_optimal` | 4 | `$16,310` | 85.71% (12/14) | 88.98% | 80.02% | 100.0% | `CAM_01;CAM_03;CAM_08;CAM_12` |
| `greedy_cost_benefit` | 5 | `$16,550` | 85.71% (12/14) | 87.80% | 71.43% | 100.0% | `CAM_11;CAM_02;CAM_10;CAM_05;CAM_01` |
| `uniform_spatial` | 5 | `$16,130` | 78.57% (11/14) | 80.88% | 69.82% | 100.0% | `CAM_06;CAM_01;CAM_12;CAM_10;CAM_09` |
| `high_traffic` | 3 | `$16,440` | 57.14% (8/14) | 62.44% | 56.31% | 100.0% | `CAM_08;CAM_06;CAM_03` |
| `road_network_centrality` | 3 | `$16,440` | 57.14% (8/14) | 62.44% | 56.31% | 100.0% | `CAM_06;CAM_08;CAM_03` |
| `random_baseline` (`seed=42`) | 5 | `$17,340` | 71.43% (10/14) | 69.46% | 63.23% | 75.0% | `CAM_01;CAM_08;CAM_07;CAM_10;CAM_12` |

- **Graphs:** `outputs/camera_placement_comparison.png`, `outputs/camera_placement_budget_sweep.png`, `outputs/camera_placement_map_18000.png`.

### B. Missing-Camera Robustness (Simulated Corridor Benchmark)
- **Coverage retention (`greedy_cost_benefit` / `exhaustive_optimal`):** Drops from `92.26%` / `90.79%` quality-weighted retention at `10%` random dropout to `51.51%` / `50.21%` at `50%` dropout, `68.58%` / `64.03%` under top-camera failure, and `0.00%` when all cameras are offline.
- **Simulated feature recovery (`greedy_cost_benefit`, held-out 120-step window):** `spatiotemporal_hybrid` achieves the lowest MAE across random dropouts (`0.9600` at 10% to `1.3886` at 50%), intermittent outages (`1.3630`), and top-camera failure (`1.1953` vs `6.7529` for temporal-only decay). Under total blackout, `explicit_unavailable` refuses to fabricate (`UNAVAILABLE_ALL_CAMERAS_OFFLINE`, `NaN` MAE/RMSE), whereas authorized `historical_average` achieves `MAE = 6.6681` (`confidence = 0.0`).
- **Graphs:** `outputs/phase3_coverage_degradation.png`, `outputs/phase3_recovery_comparison.png`.

### C. Member 3 ↔ Member 2 FrozenStack Validation Integration
Evaluated across `36` evenly spaced METR-LA `validation` windows (`42,680` valid target cells per scenario, `input` `(1, 12, 207)` → `output` `(1, 6, 207)`):

| Scenario | Enabled Proxy Sensors | Segment Cov. | MAE (mph) | RMSE (mph) | Fallback Windows | Prob. / Warning Valid (%) |
|---|---:|---:|---:|---:|---:|---:|
| `full_sensors_baseline` | 207 / 207 | 100.00% | 2.8749 | 5.5307 | 1 / 36 | 97.22% / 97.22% |
| `optimized_selection` (`CAM_01,03,08,12`) | 179 / 207 | 85.71% | 3.0046 | 6.0051 | 1 / 36 | 97.22% / 97.22% |
| `single_outage_CAM_12` | 149 / 207 | 71.43% | 3.1273 | 6.3534 | 1 / 36 | 97.22% / 97.22% |
| `single_outage_CAM_01` | 149 / 207 | 71.43% | 3.1517 | 6.4451 | 1 / 36 | 97.22% / 97.22% |
| `single_outage_CAM_08` | 120 / 207 | 57.14% | 3.2614 | 6.5899 | 1 / 36 | 97.22% / 97.22% |
| `single_outage_CAM_03` | 119 / 207 | 57.14% | 3.3677 | 6.9381 | 1 / 36 | 97.22% / 97.22% |
| `all_selected_cameras_offline` | 0 / 207 | 0.00% | 4.9471 | 8.8766 | 36 / 36 | 0.00% / 0.00% |

- **Graphs:** `outputs/member2_integration_mae_rmse.png`, `outputs/member2_integration_coverage_vs_forecast.png`.

---

## 4. Limitations

1. **Synthetic Camera-to-Sensor Mapping:** Mapping `SEG_01`–`SEG_14` onto the `207` METR-LA sensors is a deterministic index partition (`11 × 15 + 3 × 14`) used purely as a software integration proxy—not physical camera geometry.
2. **Simulated Camera Network & Benchmark:** Network coordinates, costs, coverage scores, and Phase 3 corridor wave series are simulated; Member 1's single-video recordings are not synchronized multi-camera feeds.
3. **Sampled Validation Windows Only:** Integration evaluated `36` evenly spaced windows out of `3,411` in METR-LA `validation` (with `stack.warning.reset()` between scenarios); the `test` split was intentionally not touched.
4. **No Real-World Deployment Validation:** Real-world forecasting accuracy and hardware ROI cannot be claimed without synchronized multi-camera field data mapped to physical road topology.

---

## 5. Exact Commands & Faculty Demonstration Sequence

Run from `C:\Users\venka\Downloads\TrafficCongestionProject-GitHub`:

```powershell
$M2_PY = "C:\Users\venka\Downloads\Member2_Forecasting_Restore\TrafficCongestionProject-feature-forecasting-early-warning\.venv\Scripts\python.exe"
```

### Recommended Live Faculty Demo Sequence (~2–3 minutes)
1. **Show Member 1 Vision Outputs (static/pre-generated):** Open `outputs/vehicle_count.jpg`, `outputs/traffic_side_comparison.png`, and `outputs/congestion_levels_graph.png` to explain single-camera detection, ROI occupancy, and congestion labeling.
2. **Run Member 3 Phase 1 & Phase 2 Live:**
   ```powershell
   & $M2_PY src\camera_network.py
   & $M2_PY src\optimize_camera_placement.py
   ```
   Show `outputs/camera_placement_map_18000.png` and `outputs/camera_placement_budget_sweep.png` (`$16,310` optimal vs. baselines).
3. **Run Member 3 Phase 3 Robustness Live:**
   ```powershell
   & $M2_PY src\run_member3_phase3.py
   ```
   Show `outputs/phase3_coverage_degradation.png` and `outputs/phase3_recovery_comparison.png`.
4. **Run Member 3 ↔ Member 2 Integration Live:**
   ```powershell
   & $M2_PY src\integrate_member2_forecasting.py
   ```
   Show `outputs/member2_integration_mae_rmse.png` and `outputs/member2_integration_coverage_vs_forecast.png` (highlighting graceful degradation from `2.87` → `3.00` → `3.13–3.37` → `4.95` mph fallback).
5. **Run Full Automated Verification Suite (27 tests):**
   ```powershell
   & $M2_PY -m unittest discover -s tests -p "test_*.py" -v
   ```

*(Optional: To verify Member 2's standalone freeze check and demo from Member 2's folder, run `.venv\Scripts\python.exe -B -X faulthandler -m src.forecasting.verify_freeze` and `.venv\Scripts\python.exe -B -m examples.member3_forecasting` inside Member 2's root directory.)*
