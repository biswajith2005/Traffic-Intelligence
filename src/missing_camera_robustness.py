"""Phase 3 (Part B, C, E): Missing-Camera Recovery, Fallback, and Evaluation.

Implements and evaluates missing-camera recovery strategies over multi-camera
feature streams aligned with Member 1's occupancy feature scale:
1. ``no_recovery``: leaves dropped camera values unresolved (NaN).
2. ``temporal_fallback``: causal autoregressive decay toward calibration mean.
3. ``spatial_neighbor``: evidence-gated Ridge regression using correlated online
   neighbor cameras (only when empirical |r| >= min_correlation on calibration).
4. ``spatiotemporal_hybrid``: evidence-weighted blend of causal temporal and
   validated spatial-neighbor estimates.
5. Explicit all-cameras-unavailable fallback: returns explicit unavailable
   status by default, or historical-average fallback only when compatible
   calibration history is explicitly authorized.

IMPORTANT:
    The built-in multi-camera feature generator
    ``generate_simulated_corridor_observations()`` produces a **simulated**
    synthetic benchmark because no synchronized real-world multi-camera dataset
    exists in this repository. Congestion classification Accuracy and Macro-F1
    are computed ONLY when compatible ground-truth labels and thresholds are
    explicitly supplied.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal

import networkx as nx
import numpy as np
import pandas as pd

from camera_network import CameraNetwork
from camera_failure_simulation import FailureScenario


FallbackMode = Literal["explicit_unavailable", "historical_average"]
RecoveryMethod = Literal[
    "no_recovery",
    "temporal_fallback",
    "spatial_neighbor",
    "spatiotemporal_hybrid",
]


@dataclass(frozen=True)
class AllCamerasFallbackResult:
    """Explicit result returned when all deployed cameras are offline."""

    status: str
    is_fallback: bool
    confidence: float
    values: pd.Series | None
    notes: str


@dataclass(frozen=True)
class RecoveryOutput:
    """Output of applying one recovery strategy to masked camera observations."""

    method: str
    reconstructed_df: pd.DataFrame
    resolved_mask: np.ndarray
    unresolved_mask: np.ndarray
    validated_neighbors: dict[str, list[str]]
    all_offline_steps: int
    all_offline_status: str
    notes: str = ""


def resolve_all_cameras_unavailable(
    camera_ids: Iterable[str],
    fallback_mode: FallbackMode = "explicit_unavailable",
    historical_averages: pd.Series | dict[str, float] | None = None,
) -> AllCamerasFallbackResult:
    """Handle total sensor outage without fabricating predictions.

    Args:
        camera_ids: Ordered camera site IDs.
        fallback_mode: ``"explicit_unavailable"`` returns ``values=None`` and
            explicit status. ``"historical_average"`` is permitted only when
            compatible ``historical_averages`` are supplied.
        historical_averages: Optional mapping/Series of calibration-window means.
    """
    cams = list(camera_ids)
    if fallback_mode == "explicit_unavailable":
        return AllCamerasFallbackResult(
            status="UNAVAILABLE_ALL_CAMERAS_OFFLINE",
            is_fallback=False,
            confidence=0.0,
            values=None,
            notes=(
                "All deployed cameras unavailable; no observations fabricated."
            ),
        )

    if fallback_mode == "historical_average":
        if historical_averages is None:
            return AllCamerasFallbackResult(
                status="UNAVAILABLE_NO_HISTORICAL_DATA",
                is_fallback=False,
                confidence=0.0,
                values=None,
                notes=(
                    "Historical-average fallback requested, but no compatible "
                    "calibration history was provided."
                ),
            )
        series = pd.Series(historical_averages, dtype=float)
        missing = [c for c in cams if c not in series.index or pd.isna(series[c])]
        if missing:
            return AllCamerasFallbackResult(
                status="UNAVAILABLE_INCOMPLETE_HISTORICAL_DATA",
                is_fallback=False,
                confidence=0.0,
                values=None,
                notes=f"Historical averages missing for cameras: {missing}.",
            )
        return AllCamerasFallbackResult(
            status="FALLBACK_HISTORICAL_AVERAGE",
            is_fallback=True,
            confidence=0.0,
            values=series.loc[cams],
            notes=(
                "Degraded fallback using calibration historical mean per camera "
                "(non-live, zero live-sensor confidence)."
            ),
        )

    raise ValueError(f"Unsupported fallback_mode: {fallback_mode}")


def generate_simulated_corridor_observations(
    network: CameraNetwork,
    deployed_sites: Iterable[str],
    num_steps: int = 240,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate a clearly labeled SIMULATED multi-camera occupancy time series.

    Models a macroscopic traffic demand wave propagating downstream along
    ``network.to_road_graph()`` so adjacent deployed cameras exhibit realistic
    spatio-temporal dependence without fabricating real-world measurements.
    Occupancy values are bounded to ``[0.0, 100.0]`` (percentage scale).
    """
    sites = list(dict.fromkeys(deployed_sites))
    if not sites:
        raise ValueError("deployed_sites must be non-empty.")
    if num_steps < 20:
        raise ValueError("num_steps must be at least 20.")

    rng = np.random.default_rng(seed)
    road_graph = network.to_road_graph()
    seg_ids = network.segment_ids
    topo_order = (
        list(nx.topological_sort(road_graph))
        if nx.is_directed_acyclic_graph(road_graph)
        else seg_ids
    )

    t_axis = np.arange(num_steps, dtype=float)
    # Corridor-wide synthetic demand wave (periodic + transient peak)
    corridor_demand = (
        14.0
        + 8.0 * np.sin(2.0 * np.pi * t_axis / 80.0)
        + 10.0 * np.exp(-0.5 * ((t_axis - 0.65 * num_steps) / (0.12 * num_steps)) ** 2)
    )

    seg_series: dict[str, np.ndarray] = {}
    for seg_id in topo_order:
        seg = network.segments[seg_id]
        preds = list(road_graph.predecessors(seg_id))
        base = corridor_demand * (0.65 + 0.55 * seg.baseline_traffic_weight)
        if seg.is_bottleneck:
            base = base * 1.18 + 3.0

        vals = np.zeros(num_steps, dtype=float)
        noise = rng.normal(0.0, 1.4, size=num_steps)
        vals[0] = np.clip(base[0] + noise[0], 0.0, 100.0)

        for t in range(1, num_steps):
            upstream_term = 0.0
            if preds:
                upstream_term = float(np.mean([seg_series[p][t - 1] for p in preds]))
                drive = 0.55 * upstream_term + 0.45 * base[t]
            else:
                drive = base[t]
            vals[t] = np.clip(0.55 * vals[t - 1] + 0.45 * drive + noise[t], 0.0, 100.0)

        seg_series[seg_id] = vals

    # Each camera aggregates quality-weighted occupancy over its covered segments
    # plus small sensor-level measurement noise.
    cam_data: dict[str, np.ndarray] = {}
    for sid in sites:
        site = network.sites[sid]
        covered = [
            (seg_id, q)
            for seg_id, q in site.covered_segments.items()
            if q >= network.coverage_threshold
        ]
        if not covered:
            covered = list(site.covered_segments.items())
        total_q = sum(q for _, q in covered)
        agg = sum(q * seg_series[seg_id] for seg_id, q in covered) / total_q
        sensor_noise = rng.normal(0.0, 0.9, size=num_steps)
        cam_data[sid] = np.round(np.clip(agg + sensor_noise, 0.0, 100.0), 3)

    df = pd.DataFrame(cam_data)
    df.index.name = "step"
    meta = {
        "is_simulated": True,
        "generator": "macroscopic_corridor_wave_simulation",
        "num_steps": int(num_steps),
        "seed": int(seed),
        "note": (
            "Synthetic benchmark calibrated to occupancy % range [0, 100]; "
            "NOT real-world multi-camera field data."
        ),
    }
    return df, meta


def _fit_temporal_stats(
    calibration_df: pd.DataFrame,
) -> dict[str, tuple[float, float]]:
    """Estimate per-camera calibration mean and lag-1 autocorrelation."""
    stats: dict[str, tuple[float, float]] = {}
    for col in calibration_df.columns:
        series = calibration_df[col].dropna().to_numpy(dtype=float)
        if len(series) == 0:
            stats[col] = (0.0, 0.0)
            continue
        mean_val = float(np.mean(series))
        if len(series) < 3 or np.std(series[:-1]) < 1e-9 or np.std(series[1:]) < 1e-9:
            rho = 0.0
        else:
            rho = float(np.corrcoef(series[:-1], series[1:])[0, 1])
            if np.isnan(rho):
                rho = 0.0
        rho = float(np.clip(rho, 0.0, 0.98))
        stats[col] = (mean_val, rho)
    return stats


def _discover_correlated_neighbors(
    network: CameraNetwork,
    calibration_df: pd.DataFrame,
    cameras: list[str],
    min_correlation: float = 0.50,
    min_samples: int = 20,
    require_graph_adjacency: bool = False,
) -> tuple[dict[str, list[str]], dict[tuple[str, str], float]]:
    """Identify neighbor cameras supported by empirical calibration correlation."""
    site_graph = network.to_site_graph()
    neighbors: dict[str, list[str]] = {c: [] for c in cameras}
    correlations: dict[tuple[str, str], float] = {}

    for target in cameras:
        if require_graph_adjacency and target in site_graph:
            candidates = [n for n in site_graph.neighbors(target) if n in cameras]
        else:
            candidates = [c for c in cameras if c != target]

        scored: list[tuple[float, str]] = []
        for cand in candidates:
            pair = calibration_df[[target, cand]].dropna()
            if len(pair) < min_samples:
                continue
            x = pair[cand].to_numpy(dtype=float)
            y = pair[target].to_numpy(dtype=float)
            if np.std(x) < 1e-9 or np.std(y) < 1e-9:
                continue
            r = float(np.corrcoef(x, y)[0, 1])
            if np.isnan(r):
                continue
            correlations[(target, cand)] = round(r, 4)
            if abs(r) >= min_correlation:
                scored.append((abs(r), cand))

        scored.sort(key=lambda item: (-item[0], item[1]))
        neighbors[target] = [cand for _, cand in scored]

    return neighbors, correlations


def _fit_ridge_model(
    calibration_df: pd.DataFrame,
    target: str,
    predictors: tuple[str, ...],
    l2_reg: float = 1.0,
) -> tuple[np.ndarray, float, float] | None:
    """Fit closed-form Ridge linear regression predicting target from predictors."""
    cols = [target, *predictors]
    clean = calibration_df[cols].dropna()
    if len(clean) < max(10, len(predictors) + 3):
        return None

    y = clean[target].to_numpy(dtype=float)
    x = clean[list(predictors)].to_numpy(dtype=float)
    x_mean = np.mean(x, axis=0)
    y_mean = float(np.mean(y))
    x_c = x - x_mean
    y_c = y - y_mean

    xtx = x_c.T @ x_c + l2_reg * np.eye(len(predictors), dtype=float)
    weights = np.linalg.solve(xtx, x_c.T @ y_c)
    intercept = float(y_mean - np.dot(x_mean, weights))

    y_pred = x @ weights + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r2 = float(np.clip(1.0 - ss_res / ss_tot, 0.0, 0.99)) if ss_tot > 1e-9 else 0.0
    return weights, intercept, r2


def recover_missing_camera_features(
    network: CameraNetwork,
    calibration_df: pd.DataFrame,
    observed_df: pd.DataFrame,
    scenario: FailureScenario,
    method: RecoveryMethod,
    min_correlation: float = 0.50,
    min_samples: int = 20,
    all_offline_fallback: FallbackMode = "explicit_unavailable",
    value_bounds: tuple[float, float] = (0.0, 100.0),
) -> RecoveryOutput:
    """Apply a missing-camera recovery strategy to masked observations.

    Args:
        network: Configured ``CameraNetwork``.
        calibration_df: Clean calibration/historical DataFrame (columns = camera IDs)
            used strictly before ``observed_df`` to estimate empirical parameters.
        observed_df: Evaluation window ground-truth-shaped DataFrame (rows = timesteps,
            columns = deployed camera IDs). Values where ``scenario.availability_mask``
            is ``False`` are masked out before recovery.
        scenario: ``FailureScenario`` matching ``observed_df`` shape.
        method: Recovery strategy name.
        min_correlation: Minimum ``|r|`` on calibration data required before using
            a neighbor camera for spatial imputation.
        min_samples: Minimum calibration samples required for correlation check.
        all_offline_fallback: Explicit behavior when all cameras are offline and
            no causal history exists (or under ``no_recovery`` / spatial failure).
        value_bounds: Clamp range for reconstructed values.
    """
    cameras = list(scenario.deployed_sites)
    if list(observed_df.columns) != cameras:
        observed_df = observed_df[cameras]
    if len(observed_df) != scenario.num_steps:
        raise ValueError(
            f"observed_df rows ({len(observed_df)}) must match scenario.num_steps "
            f"({scenario.num_steps})."
        )

    mask = scenario.availability_mask
    masked_df = observed_df.copy().astype(float)
    masked_values = masked_df.to_numpy(dtype=float, copy=True)
    masked_values[~mask] = np.nan
    reconstructed = masked_values.copy()

    hist_means = calibration_df[cameras].mean()
    temporal_stats = _fit_temporal_stats(calibration_df[cameras])
    validated_neighbors, _ = _discover_correlated_neighbors(
        network,
        calibration_df,
        cameras,
        min_correlation=min_correlation,
        min_samples=min_samples,
    )

    all_offline_rows = ~np.any(mask, axis=1)
    all_offline_steps = int(np.sum(all_offline_rows))

    if method == "no_recovery":
        fallback_info = resolve_all_cameras_unavailable(
            cameras,
            fallback_mode=all_offline_fallback,
            historical_averages=hist_means if all_offline_fallback == "historical_average" else None,
        )
        out_df = pd.DataFrame(reconstructed, index=observed_df.index, columns=cameras)
        resolved = mask.copy()
        return RecoveryOutput(
            method=method,
            reconstructed_df=out_df,
            resolved_mask=resolved,
            unresolved_mask=~resolved,
            validated_neighbors=validated_neighbors,
            all_offline_steps=all_offline_steps,
            all_offline_status=fallback_info.status,
            notes="No-recovery baseline: dropped observations remain NaN.",
        )

    ridge_cache: dict[tuple[str, tuple[str, ...]], tuple[np.ndarray, float, float] | None] = {}
    last_observed_val: dict[int, float] = {}
    last_observed_step: dict[int, int] = {}

    # Seed causal state from last calibration row if available
    if len(calibration_df) > 0:
        last_cal_row = calibration_df[cameras].iloc[-1]
        for c_idx, cam in enumerate(cameras):
            if pd.notna(last_cal_row[cam]):
                last_observed_val[c_idx] = float(last_cal_row[cam])
                last_observed_step[c_idx] = -1

    fallback_info = resolve_all_cameras_unavailable(
        cameras,
        fallback_mode=all_offline_fallback,
        historical_averages=hist_means if all_offline_fallback == "historical_average" else None,
    )

    low_b, high_b = value_bounds
    cam_to_idx = {cam: idx for idx, cam in enumerate(cameras)}

    for t in range(scenario.num_steps):
        if all_offline_rows[t] and method in {"spatial_neighbor", "temporal_fallback", "spatiotemporal_hybrid"}:
            # Handle total blackout explicitly according to all_offline_fallback
            if all_offline_fallback == "explicit_unavailable":
                # Keep NaN (do not fabricate live state during total sensor blackout)
                continue
            if all_offline_fallback == "historical_average" and fallback_info.values is not None:
                for c_idx, cam in enumerate(cameras):
                    reconstructed[t, c_idx] = float(
                        np.clip(fallback_info.values[cam], low_b, high_b)
                    )
                continue

        # First update causal history for online cameras at step t
        for c_idx in range(len(cameras)):
            if mask[t, c_idx] and not np.isnan(masked_values[t, c_idx]):
                last_observed_val[c_idx] = float(masked_values[t, c_idx])
                last_observed_step[c_idx] = t

        for c_idx, cam in enumerate(cameras):
            if mask[t, c_idx]:
                continue

            # Causal temporal candidate
            temp_pred: float | None = None
            temp_weight = 0.0
            if c_idx in last_observed_val:
                cal_mean, rho = temporal_stats[cam]
                age = t - last_observed_step[c_idx]
                temp_pred = cal_mean + (rho ** age) * (last_observed_val[c_idx] - cal_mean)
                temp_weight = float(rho ** (2 * age))

            # Evidence-gated spatial neighbor candidate
            spat_pred: float | None = None
            spat_weight = 0.0
            online_neighbors = tuple(
                nbr
                for nbr in validated_neighbors[cam]
                if mask[t, cam_to_idx[nbr]]
                and not np.isnan(masked_values[t, cam_to_idx[nbr]])
            )
            if online_neighbors:
                cache_key = (cam, online_neighbors)
                if cache_key not in ridge_cache:
                    ridge_cache[cache_key] = _fit_ridge_model(
                        calibration_df, cam, online_neighbors
                    )
                fitted = ridge_cache[cache_key]
                if fitted is not None:
                    w_vec, intercept, r2 = fitted
                    nbr_vals = np.array(
                        [masked_values[t, cam_to_idx[n]] for n in online_neighbors],
                        dtype=float,
                    )
                    spat_pred = float(np.dot(nbr_vals, w_vec) + intercept)
                    spat_weight = max(0.05, r2)

            chosen: float | None = None
            if method == "temporal_fallback":
                chosen = temp_pred
            elif method == "spatial_neighbor":
                chosen = spat_pred
            elif method == "spatiotemporal_hybrid":
                if spat_pred is not None and temp_pred is not None:
                    denom = spat_weight + temp_weight
                    if denom > 1e-9:
                        chosen = (
                            spat_weight * spat_pred + temp_weight * temp_pred
                        ) / denom
                    else:
                        chosen = 0.5 * (spat_pred + temp_pred)
                elif spat_pred is not None:
                    chosen = spat_pred
                elif temp_pred is not None:
                    chosen = temp_pred
            else:
                raise ValueError(f"Unsupported recovery method: {method}")

            if chosen is not None:
                reconstructed[t, c_idx] = float(np.clip(chosen, low_b, high_b))

    out_df = pd.DataFrame(reconstructed, index=observed_df.index, columns=cameras)
    resolved_mask = ~np.isnan(reconstructed)
    return RecoveryOutput(
        method=method,
        reconstructed_df=out_df,
        resolved_mask=resolved_mask,
        unresolved_mask=~resolved_mask,
        validated_neighbors=validated_neighbors,
        all_offline_steps=all_offline_steps,
        all_offline_status=fallback_info.status,
        notes=(
            f"Recovery method={method}; min_correlation={min_correlation}; "
            f"all_offline_fallback={all_offline_fallback}."
        ),
    )


def evaluate_reconstruction_metrics(
    ground_truth_df: pd.DataFrame,
    recovery_output: RecoveryOutput,
    scenario: FailureScenario,
) -> dict[str, Any]:
    """Compute MAE, RMSE, and resolution rate on masked camera entries."""
    cameras = list(scenario.deployed_sites)
    gt = ground_truth_df[cameras].to_numpy(dtype=float)
    pred = recovery_output.reconstructed_df[cameras].to_numpy(dtype=float)
    missing_mask = ~scenario.availability_mask

    total_missing = int(np.sum(missing_mask))
    if total_missing == 0:
        return {
            "total_missing_entries": 0,
            "resolved_missing_entries": 0,
            "unresolved_missing_entries": 0,
            "resolved_rate_pct": 100.0,
            "mae": 0.0,
            "rmse": 0.0,
        }

    resolved_missing = missing_mask & (~np.isnan(pred))
    n_resolved = int(np.sum(resolved_missing))
    n_unresolved = total_missing - n_resolved

    if n_resolved == 0:
        mae = float("nan")
        rmse = float("nan")
    else:
        errs = pred[resolved_missing] - gt[resolved_missing]
        mae = round(float(np.mean(np.abs(errs))), 4)
        rmse = round(float(np.sqrt(np.mean(errs ** 2))), 4)

    return {
        "total_missing_entries": total_missing,
        "resolved_missing_entries": n_resolved,
        "unresolved_missing_entries": n_unresolved,
        "resolved_rate_pct": round((n_resolved / total_missing) * 100.0, 2),
        "mae": mae,
        "rmse": rmse,
    }


def evaluate_congestion_classification(
    reconstructed_df: pd.DataFrame,
    ground_truth_labels: pd.Series | None = None,
    low_threshold: float | None = None,
    high_threshold: float | None = None,
    rolling_window: int = 10,
) -> dict[str, Any]:
    """Evaluate Low/Medium/High congestion classification ONLY when valid labels exist.

    Follows Member 1's rolling-smoothed occupancy classification methodology
    (``src/classify_congestion.py``) when compatible ground-truth labels and
    calibrated thresholds are supplied. Otherwise explicitly skips evaluation.
    """
    if ground_truth_labels is None or low_threshold is None or high_threshold is None:
        return {
            "classification_status": "NOT_EVALUATED_NO_GROUND_TRUTH",
            "accuracy": None,
            "macro_f1": None,
            "evaluated_steps": 0,
        }

    if len(ground_truth_labels) != len(reconstructed_df):
        raise ValueError(
            "ground_truth_labels length must match reconstructed_df rows."
        )

    # Network-level mean occupancy across available/reconstructed cameras per step
    mean_occ = reconstructed_df.mean(axis=1, skipna=True)
    smoothed = mean_occ.rolling(window=rolling_window, min_periods=1).mean()

    valid = (~smoothed.isna()) & (~ground_truth_labels.isna())
    if int(valid.sum()) == 0:
        return {
            "classification_status": "NOT_EVALUATED_ALL_UNRESOLVED",
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "evaluated_steps": 0,
        }

    def _label(val: float) -> str:
        if val <= low_threshold:
            return "Low"
        if val <= high_threshold:
            return "Medium"
        return "High"

    y_pred = smoothed[valid].apply(_label).tolist()
    y_true = ground_truth_labels[valid].astype(str).tolist()

    classes = ("Low", "Medium", "High")
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = round(correct / len(y_true), 4)

    f1_scores: list[float] = []
    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        if 2 * tp + fp + fn == 0:
            continue
        f1_scores.append((2.0 * tp) / (2.0 * tp + fp + fn))

    macro_f1 = round(float(np.mean(f1_scores)) if f1_scores else 0.0, 4)
    return {
        "classification_status": "EVALUATED_WITH_PROVIDED_LABELS",
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "evaluated_steps": int(valid.sum()),
    }
