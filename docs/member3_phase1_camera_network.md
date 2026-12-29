# Member 3 — Phase 1: Configurable Camera Network & Simulation Assumptions

> **Important Notice:** All coordinates, road lengths, traffic weights, camera costs, and coverage values in the default configuration (`configs/camera_network_simulated.json`) are **simulated** for research prototyping when a real-world multi-camera GIS/sensor topology is unavailable. They must **not** be presented as real-world physical measurements.

## 1. Purpose

This module (`src/camera_network.py`) provides the configurable multi-camera road network foundation required for:
- **Phase 2:** Budget-constrained camera placement optimization and baseline comparisons.
- **Phase 3:** Missing-camera outage simulation, degradation analysis, and spatio-temporal fallback/reconstruction.
- **Phase 4:** Camera-masking integration with downstream forecasting/early-warning models.

## 2. Explicit Scope Boundaries (Preserving Existing Work)

1. Existing scripts under `src/` (Member 1's detection, tracking, ROI occupancy, classification, and visualization pipeline) are preserved untouched.
2. Existing video files in `data/videos/` are independent single-camera recordings and are **not** treated as synchronized cameras observing the same intersection.
3. The `Left_*` and `Right_*` ROIs in `outputs/traffic_features.csv` are **not** treated as separate physical cameras.

## 3. Data Model (`src/camera_network.py`)

- **`RoadSegment`**: Represents a directed road link (`segment_id`, `name`, `length_m`, `lanes`, `road_type`, `baseline_traffic_weight`, `is_bottleneck`, `start_xy`, `end_xy`).
- **`CandidateCameraSite`**: Represents a candidate installation pole/gantry (`site_id`, `name`, `x`, `y`, `camera_type`, `installation_cost`, `annual_maintenance_cost`, `field_of_view_m`, `covered_segments`, `nominal_reliability`).
- **`CameraNetwork`**: Validates topology and parameters, constructs the sites × segments coverage matrix (continuous quality in `(0, 1]` or binary thresholded `{0, 1}`), builds `networkx` road and camera-adjacency graphs, evaluates any camera subset against a cost budget, and exports CSV/JSON summaries.

## 4. Simulated Corridor Topology (`configs/camera_network_simulated.json`)

The default simulated network models a **14-segment, 12-site urban road corridor**:
- **Main Eastbound Arterial:** `SEG_01` → `SEG_02` (bottleneck) → `SEG_03` (bottleneck) → `SEG_04`
- **Main Westbound Arterial:** `SEG_05` → `SEG_06` (bottleneck) → `SEG_07` → `SEG_08`
- **Cross-Street 1 & 2 Approaches:** `SEG_09`, `SEG_10`, `SEG_11` (bottleneck), `SEG_12`
- **Northern Bypass Loop:** `SEG_13` → `SEG_14`

Three simulated camera tiers capture realistic cost-coverage trade-offs:
1. **`standard_fixed`** (`$1,900–$2,250` install, `$300–$350/yr` maintenance): covers 1–2 adjacent segments.
2. **`mid_dual_lane`** (`$2,700–$3,150` install, `$400–$480/yr` maintenance): covers 2–4 segments across dual carriageways or junctions.
3. **`high_mount_4k`** (`$4,600–$4,900` install, `$680–$740/yr` maintenance): covers 4 segments around major bottleneck junctions with higher reliability (`0.98–0.99`).

Default budget: **`$18,000`** over a `1.0`-year cost horizon (full deployment across all 12 sites costs `$43,140`, forcing selective placement).

## 5. Simulation Assumptions

1. **Synthetic Geometry:** Planar `(x, y)` coordinates and segment lengths are synthetic corridor abstractions, not surveyed GIS coordinates.
2. **Lifecycle Cost Model:** `total_cost = installation_cost + cost_horizon_years * annual_maintenance_cost`. Currency units are nominal cost units (USD-equivalent scale).
3. **Graded & Binary Coverage:** Each site stores per-segment visibility quality in `(0, 1]`. Binary coverage uses `quality >= coverage_threshold` (default `0.5`).
4. **Traffic Prior Weights:** `baseline_traffic_weight` (`0` to `1`) represents simulated relative congestion importance for placement weighting until real multi-camera counts are available.
5. **Configurability:** Any real or alternative road network can replace the simulated default simply by passing `--config path/to/network.json`.

## 6. Generated Phase 1 Outputs

Running `python src/camera_network.py` exports:
- `outputs/camera_network_sites.csv`
- `outputs/camera_network_segments.csv`
- `outputs/camera_coverage_quality_matrix.csv`
- `outputs/camera_coverage_binary_matrix.csv`
