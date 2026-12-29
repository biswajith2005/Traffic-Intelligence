# Member 3 ↔ Member 2 Integration (`FrozenStack` Validation Pipeline)

> **Software Integration Proxy Notice:**
> The mapping between Member 3's `14` simulated corridor road segments (`SEG_01`–`SEG_14`) and Member 2's `207` METR-LA sensors is a **deterministic synthetic index partition** created solely as a software integration proxy. It does **not** represent physical camera locations or real-world geographic coverage, and simulated validation results do not prove real-world deployment performance.

## 1. Purpose & Architecture

`src/integrate_member2_forecasting.py` bridges Member 3's completed modules (`src/camera_network.py`, `src/optimize_camera_placement.py`, `src/camera_failure_simulation.py`) with Member 2's frozen forecasting and early-warning stack (`examples/member3_forecasting.py::FrozenStack`), without modifying any existing Member 1, Member 2, or Member 3 Phase 1–3 code.

### Workflow
1. **Camera Network & Placement:** Loads `configs/camera_network_simulated.json` and runs `exhaustive_optimal_selection` at the `$18,000` budget (`CAM_01`, `CAM_03`, `CAM_08`, `CAM_12`; `$16,310` total lifecycle cost; `12/14` segments = `85.71%` coverage).
2. **Deterministic Segment-to-Sensor Proxy Mapping:** Partitions the `207` METR-LA sensor IDs (preserving `data.sensor_ids` order) across `SEG_01`–`SEG_14` (`11 × 15 + 3 × 14 = 207` sensors).
3. **Mask Translation:** Converts active camera subsets and simulated single/total outages into 207-element boolean availability masks.
4. **Validation-Only Inference & Scoring:** Runs `FrozenStack.predict(history_mph, observed, ids, origins, availability)` across `36` evenly spaced windows (including index `2500`) from Member 2's `validation` split (`3,428` time steps, `3,411` windows), resetting `stack.warning.reset()` between scenarios so temporal policy evaluation remains strictly chronological and isolated.
5. **Metrics & Invariants:** Verifies `(1, 12, 207)` input shape, `(1, 6, 207)` forecast shape, original sensor order, target timestamps, original observation masks, fallback activation at zero availability, and pooled target-masked MAE/RMSE/MAPE via Member 2's `SpeedMetrics`.

## 2. How to Run

Run from `C:\Users\venka\Downloads\TrafficCongestionProject-GitHub` using Member 2's Python 3.12 virtual environment:

```powershell
$M2_PY = "C:\Users\venka\Downloads\Member2_Forecasting_Restore\TrafficCongestionProject-feature-forecasting-early-warning\.venv\Scripts\python.exe"

# Run the Member 3 + Member 2 validation integration experiment
& $M2_PY src\integrate_member2_forecasting.py

# Run all unit & integration tests (Phase 1 + Phase 2 + Phase 3 + Integration)
& $M2_PY -m unittest discover -s tests -p "test_*.py" -v
```

## 3. Outputs Generated under `outputs/`

- `outputs/member2_integration_results.csv`
- `outputs/member2_integration_window_results.csv`
- `outputs/member2_integration_segment_sensor_proxy_map.csv`
- `outputs/member2_integration_summary.json`
- `outputs/member2_integration_mae_rmse.png`
- `outputs/member2_integration_coverage_vs_forecast.png`

## 4. Limitations

- Evaluated strictly on METR-LA `validation` split (`36` sampled windows across the `3,411` validation windows); `test` split is untouched.
- Uses a synthetic `14`-segment-to-`207`-sensor proxy mapping because Member 3's road corridor is simulated and lacks METR-LA GIS camera coordinates.
- No forecasting model retraining or architecture modification is performed (`FrozenStack` weights remain frozen).
