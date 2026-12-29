# Member 3 — Phase 3: Missing-Camera Robustness, Recovery, and Dropout Masking

> **Simulation & Scope Notice:**
> 1. Coverage degradation is measured on the **simulated** 12-site / 14-segment road network (`configs/camera_network_simulated.json`).
> 2. Feature reconstruction MAE/RMSE are measured on a **simulated** macroscopic corridor occupancy time series (`generate_simulated_corridor_observations()`) because no synchronized real-world multi-camera dataset exists in this repository.
> 3. Congestion classification Accuracy and Macro-F1 are **not** evaluated in the default Phase 3 runner (`NOT_EVALUATED_NO_REAL_GROUND_TRUTH`) because real multi-camera ground-truth labels are unavailable.
> 4. Member 2 forecasting-model dropout training is **pending** Member 2's forecasting model interface (`PENDING_MEMBER2_INTERFACE`).

## 1. Modules Added

- `src/camera_failure_simulation.py`:
  - Simulates single-camera failure, multiple-camera failure, random dropout (`10%`, `20%`, `30%`, `50%`), temporary/intermittent burst outages, failure of the most important selected camera (ranked by leave-one-out drop in `quality_weighted_coverage`), and all-cameras-unavailable blackouts.
  - Evaluates step-by-step and summary coverage degradation (`evaluate_coverage_degradation()`).
  - Provides reusable `CameraDropoutMasker` for `(T, N_cam)`, `(B, T, N_cam)`, and `(B, T, N_cam, F)` arrays/DataFrames with an optional availability indicator channel.
- `src/missing_camera_robustness.py`:
  - Implements `no_recovery`, causal `temporal_fallback`, empirically gated `spatial_neighbor` Ridge regression (`|r| >= 0.50` on calibration data only), and `spatiotemporal_hybrid`.
  - Implements explicit `resolve_all_cameras_unavailable()` supporting `"explicit_unavailable"` (default: returns `UNAVAILABLE_ALL_CAMERAS_OFFLINE` without fabricating values) and `"historical_average"` (only when compatible calibration history is explicitly authorized).
  - Implements `evaluate_congestion_classification()` gated strictly on valid ground-truth labels and calibrated thresholds.
- `src/run_member3_phase3.py`:
  - Single Phase 3 experiment runner exporting CSV, JSON, and PNG comparisons under `outputs/`.

## 2. How to Run

```powershell
# Run Phase 3 failure simulation, recovery benchmark, and plots
python src/run_member3_phase3.py

# Run all Phase 1, Phase 2, and Phase 3 tests
python -m unittest discover -s tests -p "test_*.py" -v
```

## 3. Outputs Generated under `outputs/`

- `outputs/phase3_coverage_degradation.csv`
- `outputs/phase3_recovery_benchmark.csv`
- `outputs/phase3_all_cameras_fallback.csv`
- `outputs/phase3_robustness_summary.json`
- `outputs/phase3_coverage_degradation.png`
- `outputs/phase3_recovery_comparison.png`

## 4. Known Limitations

- Real-world cross-camera spatial correlations and forecasting-model dropout gains cannot be claimed until synchronized multi-camera field data and Member 2's forecasting model interface are integrated.
- In `spatial_neighbor` mode, if no neighbor meets `|r| >= 0.50` on the calibration window or all correlated neighbors are simultaneously offline, missing entries are intentionally left unresolved (`NaN`) rather than fabricated.
