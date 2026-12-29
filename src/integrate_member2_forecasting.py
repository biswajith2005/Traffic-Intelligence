"""Integration between Member 3 Camera Placement/Robustness and Member 2 FrozenStack.

Connects Member 3's configurable camera network (Phase 1), exhaustive optimal
placement at $18,000 budget (Phase 2), and camera-failure masking (Phase 3) to
Member 2's frozen METR-LA forecasting stack (``FrozenStack``) on validation data.

IMPORTANT PROXY MAPPING DISCLAIMER:
    The 14-segment simulated corridor in ``configs/camera_network_simulated.json``
    is mapped to the 207 METR-LA sensor IDs via a deterministic, contiguous
    index partition solely as a **software integration proxy**. It does NOT
    represent actual geographic camera coverage or a physical correspondence
    between simulated camera IDs and Los Angeles highway loop detectors.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from camera_failure_simulation import (
    rank_deployed_cameras_by_importance,
    simulate_all_cameras_unavailable,
    simulate_single_camera_failure,
)
from camera_network import CameraNetwork, DEFAULT_OUTPUT_DIR, load_camera_network
from optimize_camera_placement import PlacementResult, exhaustive_optimal_selection


DEFAULT_MEMBER2_REPO = Path(
    r"C:\Users\venka\Downloads\Member2_Forecasting_Restore\TrafficCongestionProject-feature-forecasting-early-warning"
)
DEFAULT_BUDGET = 18000.0
DEFAULT_NUM_VALIDATION_WINDOWS = 36
DEMO_VALIDATION_INDEX = 2500

PROXY_MAPPING_DISCLAIMER = (
    "SOFTWARE INTEGRATION PROXY ONLY: The 14-segment-to-207-METR-LA-sensor "
    "mapping is a deterministic synthetic partition used strictly to pass "
    "207-element availability masks into Member 2's FrozenStack. It does NOT "
    "represent physical camera geometry or real-world sensor correspondence."
)


@dataclass(frozen=True)
class IntegrationScenario:
    """One camera-availability scenario mapped to a 207-sensor boolean mask."""

    scenario_name: str
    scenario_type: str
    active_cameras: tuple[str, ...]
    failed_cameras: tuple[str, ...]
    covered_segments: tuple[str, ...]
    segment_coverage_ratio: float
    quality_weighted_coverage: float
    sensor_availability: np.ndarray
    description: str


def import_member2_components(member2_repo: Path | str = DEFAULT_MEMBER2_REPO) -> dict[str, Any]:
    """Import Member 2's frozen forecasting stack and validation utilities read-only."""
    repo_path = Path(member2_repo).resolve()
    if not repo_path.exists():
        raise FileNotFoundError(f"Member 2 repository not found: {repo_path}")

    repo_str = str(repo_path)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    import torch  # noqa: WPS433
    from examples.member3_forecasting import FrozenStack  # noqa: WPS433
    from src.forecasting.metrics import SpeedMetrics, masked_metrics  # noqa: WPS433
    from src.forecasting.scaler import SensorScaler  # noqa: WPS433
    from src.forecasting.sequences import ForecastSequences  # noqa: WPS433

    torch.set_num_threads(1)
    return {
        "repo_path": repo_path,
        "FrozenStack": FrozenStack,
        "ForecastSequences": ForecastSequences,
        "SensorScaler": SensorScaler,
        "SpeedMetrics": SpeedMetrics,
        "masked_metrics": masked_metrics,
    }


def build_segment_to_sensor_proxy_map(
    segment_ids: Iterable[str],
    sensor_ids: np.ndarray | Iterable[str],
) -> tuple[dict[str, list[int]], pd.DataFrame]:
    """Create a deterministic, disjoint proxy partition of sensor IDs across segments.

    Preserves the exact original order of ``sensor_ids``. Each of the N segments
    receives a contiguous slice of indices via ``np.array_split``.
    """
    ordered_segments = list(segment_ids)
    ordered_sensors = np.asarray(list(sensor_ids), dtype=str)
    if not ordered_segments:
        raise ValueError("segment_ids must be non-empty.")
    if len(ordered_sensors) == 0:
        raise ValueError("sensor_ids must be non-empty.")
    if len(ordered_sensors) < len(ordered_segments):
        raise ValueError("sensor_ids must be at least as large as segment_ids.")

    chunks = np.array_split(np.arange(len(ordered_sensors)), len(ordered_segments))
    seg_to_indices: dict[str, list[int]] = {}
    rows: list[dict[str, Any]] = []

    for seg_id, idx_chunk in zip(ordered_segments, chunks):
        idx_list = [int(i) for i in idx_chunk]
        seg_to_indices[seg_id] = idx_list
        for sensor_idx in idx_list:
            rows.append(
                {
                    "segment_id": seg_id,
                    "sensor_index": sensor_idx,
                    "sensor_id": str(ordered_sensors[sensor_idx]),
                    "is_proxy_mapping": True,
                }
            )

    proxy_df = pd.DataFrame(rows)
    return seg_to_indices, proxy_df


def camera_subset_to_sensor_mask(
    network: CameraNetwork,
    active_cameras: Iterable[str],
    seg_to_sensor_indices: dict[str, list[int]],
    num_sensors: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert active camera sites into a boolean sensor availability mask."""
    eval_res = network.evaluate_selection(active_cameras)
    covered_segments = set(eval_res["covered_segments"])
    mask = np.zeros(num_sensors, dtype=bool)
    for seg_id in covered_segments:
        for sensor_idx in seg_to_sensor_indices.get(seg_id, []):
            mask[sensor_idx] = True
    return mask, eval_res


def build_integration_scenarios(
    network: CameraNetwork,
    placement: PlacementResult,
    seg_to_sensor_indices: dict[str, list[int]],
    num_sensors: int,
) -> list[IntegrationScenario]:
    """Build baseline, optimized, single-outage, and all-offline scenarios."""
    selected = tuple(placement.selected_sites)
    rankings = rank_deployed_cameras_by_importance(network, selected)
    importance_order = [r["site_id"] for r in rankings]

    scenarios: list[IntegrationScenario] = []

    # 1. Full-sensor baseline (all 207 METR-LA sensors enabled)
    scenarios.append(
        IntegrationScenario(
            scenario_name="full_sensors_baseline",
            scenario_type="full_sensors",
            active_cameras=tuple(),
            failed_cameras=tuple(),
            covered_segments=tuple(network.segment_ids),
            segment_coverage_ratio=1.0,
            quality_weighted_coverage=1.0,
            sensor_availability=np.ones(num_sensors, dtype=bool),
            description="All 207 METR-LA sensors enabled (Member 2 full-visibility baseline).",
        )
    )

    # 2. Optimized placement selection (all 4 selected cameras online)
    opt_mask, opt_eval = camera_subset_to_sensor_mask(
        network, selected, seg_to_sensor_indices, num_sensors
    )
    scenarios.append(
        IntegrationScenario(
            scenario_name="optimized_selection",
            scenario_type="optimized_placement",
            active_cameras=selected,
            failed_cameras=tuple(),
            covered_segments=tuple(opt_eval["covered_segments"]),
            segment_coverage_ratio=float(opt_eval["coverage_ratio"]),
            quality_weighted_coverage=float(opt_eval["quality_weighted_coverage"]),
            sensor_availability=opt_mask,
            description=(
                f"Exhaustive optimal placement at ${placement.metrics['budget']:,.0f}: "
                f"{', '.join(selected)} online ({int(opt_mask.sum())}/{num_sensors} proxy sensors)."
            ),
        )
    )

    # 3. Individual selected-camera failure scenarios (ordered by importance)
    for cam_id in importance_order:
        fail_sc = simulate_single_camera_failure(
            network, selected, failed_site=cam_id, num_steps=1
        )
        active = tuple(
            sid for sid, is_up in zip(fail_sc.deployed_sites, fail_sc.availability_mask[0]) if is_up
        )
        fail_mask, fail_eval = camera_subset_to_sensor_mask(
            network, active, seg_to_sensor_indices, num_sensors
        )
        scenarios.append(
            IntegrationScenario(
                scenario_name=f"single_outage_{cam_id}",
                scenario_type="single_camera_outage",
                active_cameras=active,
                failed_cameras=(cam_id,),
                covered_segments=tuple(fail_eval["covered_segments"]),
                segment_coverage_ratio=float(fail_eval["coverage_ratio"]),
                quality_weighted_coverage=float(fail_eval["quality_weighted_coverage"]),
                sensor_availability=fail_mask,
                description=(
                    f"Single selected-camera failure of {cam_id}; active={list(active)} "
                    f"({int(fail_mask.sum())}/{num_sensors} proxy sensors)."
                ),
            )
        )

    # 4. All-selected-cameras-offline scenario
    all_off = simulate_all_cameras_unavailable(network, selected, num_steps=1)
    active_off = tuple(
        sid for sid, is_up in zip(all_off.deployed_sites, all_off.availability_mask[0]) if is_up
    )
    off_mask, off_eval = camera_subset_to_sensor_mask(
        network, active_off, seg_to_sensor_indices, num_sensors
    )
    scenarios.append(
        IntegrationScenario(
            scenario_name="all_selected_cameras_offline",
            scenario_type="all_cameras_offline",
            active_cameras=tuple(),
            failed_cameras=selected,
            covered_segments=tuple(off_eval["covered_segments"]),
            segment_coverage_ratio=float(off_eval["coverage_ratio"]),
            quality_weighted_coverage=float(off_eval["quality_weighted_coverage"]),
            sensor_availability=off_mask,
            description="All selected cameras offline (0/207 proxy sensors enabled; triggers fallback).",
        )
    )

    return scenarios


def select_validation_window_indices(
    total_windows: int,
    num_windows: int = DEFAULT_NUM_VALIDATION_WINDOWS,
    required_index: int | None = DEMO_VALIDATION_INDEX,
) -> list[int]:
    """Select sorted, deterministic validation window indices across the split."""
    if total_windows <= 0 or num_windows <= 0:
        raise ValueError("total_windows and num_windows must be positive.")
    if num_windows >= total_windows:
        return list(range(total_windows))

    indices = set(int(i) for i in np.linspace(0, total_windows - 1, num_windows, dtype=int))
    if required_index is not None and 0 <= required_index < total_windows and required_index not in indices:
        # Replace closest non-endpoint index to keep exact requested count
        candidates = [idx for idx in indices if idx not in (0, total_windows - 1)]
        if candidates:
            closest = min(candidates, key=lambda idx: abs(idx - required_index))
            indices.remove(closest)
            indices.add(required_index)
    return sorted(indices)


def plot_integration_results(
    results_df: pd.DataFrame,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Generate scenario MAE/RMSE comparison and coverage-vs-forecast plots."""
    labels = [
        name.replace("full_sensors_baseline", "Full Sensors\n(207/207)")
        .replace("optimized_selection", "Optimized\nSelection")
        .replace("single_outage_", "Outage:\n")
        .replace("all_selected_cameras_offline", "All Selected\nOffline (0/207)")
        for name in results_df["scenario_name"]
    ]
    x = np.arange(len(results_df))
    width = 0.36

    # Plot 1: MAE & RMSE across integration scenarios
    fig1, ax1 = plt.subplots(figsize=(13.0, 5.4))
    mae_vals = results_df["mae_mph"].to_numpy(dtype=float)
    rmse_vals = results_df["rmse_mph"].to_numpy(dtype=float)
    bars_mae = ax1.bar(x - width / 2, mae_vals, width, label="MAE (mph)", color="#2166ac", alpha=0.92)
    bars_rmse = ax1.bar(x + width / 2, rmse_vals, width, label="RMSE (mph)", color="#d95f02", alpha=0.92)

    for bars in (bars_mae, bars_rmse):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    for idx, enabled in enumerate(results_df["enabled_sensors"]):
        top = max(mae_vals[idx], rmse_vals[idx])
        ax1.annotate(
            f"[{int(enabled)}/207]",
            xy=(x[idx], top),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#444444",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, float(np.max(rmse_vals)) * 1.22)
    ax1.set_ylabel("Forecast Error on Valid Target Mask (mph)")
    ax1.set_title(
        "Member 3 Placement & Outages -> Member 2 FrozenStack Validation Error\n"
        "(Synthetic 14-Segment to 207-Sensor Software Integration Proxy)"
    )
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left")
    plt.tight_layout()
    mae_rmse_png = output_dir / "member2_integration_mae_rmse.png"
    fig1.savefig(mae_rmse_png, dpi=300)
    plt.close(fig1)

    # Plot 2: Sensor availability / coverage vs forecast error & downstream validity
    fig2, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    enabled_pct = results_df["enabled_sensor_pct"].to_numpy(dtype=float)

    ax_err = axes[0]
    ax_err.plot(enabled_pct, mae_vals, "o-", color="#2166ac", linewidth=2.0, label="MAE (mph)")
    ax_err.plot(enabled_pct, rmse_vals, "s--", color="#d95f02", linewidth=2.0, label="RMSE (mph)")
    for i, row in results_df.iterrows():
        short = str(row["scenario_name"]).replace("full_sensors_baseline", "Full").replace(
            "optimized_selection", "Opt"
        ).replace("single_outage_", "-").replace("all_selected_cameras_offline", "AllOff")
        ax_err.annotate(
            short,
            (float(row["enabled_sensor_pct"]), float(row["rmse_mph"])),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
        )
    ax_err.set_xlabel("Enabled METR-LA Proxy Sensors (%)")
    ax_err.set_ylabel("Forecast Speed Error (mph)")
    ax_err.set_title("Proxy Sensor Availability vs. Speed Forecast Error")
    ax_err.grid(True, alpha=0.3)
    ax_err.legend(loc="upper right")

    ax_val = axes[1]
    prob_valid = results_df["probability_valid_pct"].to_numpy(dtype=float)
    warn_valid = results_df["warning_valid_pct"].to_numpy(dtype=float)
    dur_valid = results_df["duration_valid_pct"].to_numpy(dtype=float)
    w2 = 0.25
    ax_val.bar(x - w2, prob_valid, w2, label="Risk Probability Valid (%)", color="#1b7837", alpha=0.9)
    ax_val.bar(x, warn_valid, w2, label="Warning Valid (%)", color="#7570b3", alpha=0.9)
    ax_val.bar(x + w2, dur_valid, w2, label="Duration Valid (%)", color="#e7298a", alpha=0.9)
    ax_val.set_xticks(x)
    ax_val.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax_val.set_ylim(0, 115)
    ax_val.set_ylabel("Valid Prediction Cells (%)")
    ax1_title = "Downstream Coverage-Aware Head Validity Across Scenarios"
    ax_val.set_title(ax1_title)
    ax_val.grid(axis="y", alpha=0.3)
    ax_val.legend(loc="upper right", fontsize=8)

    fig2.suptitle(
        "Member 3 + Member 2 Validation Integration Diagnostics (Proxy Mapping)",
        fontsize=11.5,
        y=1.02,
    )
    plt.tight_layout()
    cov_png = output_dir / "member2_integration_coverage_vs_forecast.png"
    fig2.savefig(cov_png, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    return mae_rmse_png, cov_png


def run_member2_integration(
    network: CameraNetwork | None = None,
    budget: float = DEFAULT_BUDGET,
    member2_repo: Path | str = DEFAULT_MEMBER2_REPO,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    num_windows: int = DEFAULT_NUM_VALIDATION_WINDOWS,
) -> dict[str, Any]:
    """Run the end-to-end Member 3 -> Member 2 FrozenStack validation integration."""
    net = load_camera_network() if network is None else network
    placement = exhaustive_optimal_selection(net, budget=budget)
    if placement.status != "ok":
        raise RuntimeError(f"Exhaustive placement failed: {placement.status} ({placement.notes})")

    m2 = import_member2_components(member2_repo)
    data = m2["ForecastSequences"]("validation", m2["SensorScaler"].load())
    stack = m2["FrozenStack"]()

    num_sensors = len(data.sensor_ids)
    seg_to_sensor_indices, proxy_df = build_segment_to_sensor_proxy_map(
        net.segment_ids, data.sensor_ids
    )
    scenarios = build_integration_scenarios(
        net, placement, seg_to_sensor_indices, num_sensors
    )
    window_indices = select_validation_window_indices(
        len(data), num_windows=num_windows, required_index=DEMO_VALIDATION_INDEX
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    proxy_csv = out_path / "member2_integration_segment_sensor_proxy_map.csv"
    proxy_df.to_csv(proxy_csv, index=False)

    scenario_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []

    for sc in scenarios:
        # Reset CoverageWarning temporal policy state so every scenario is isolated
        # and runs strictly chronologically across increasing validation origins.
        stack.warning.reset()
        pooled = m2["SpeedMetrics"]()
        fallback_count = 0
        prob_valid_total = 0
        dur_valid_total = 0
        warn_valid_total = 0
        warning_status_counts: dict[str, int] = {}
        total_sensor_evals = len(window_indices) * num_sensors

        for win_idx in window_indices:
            window = data[win_idx]
            start = data.starts[win_idx]
            history_mph = data.mph[None, start : start + data.config.history]
            observed = window.input_mask[None]
            origins = np.array([window.origin])

            assert history_mph.shape == (1, 12, 207)
            assert observed.shape == (1, 12, 207)

            result = stack.predict(
                history_mph,
                observed,
                data.sensor_ids,
                origins,
                sc.sensor_availability,
            )

            # Strict preservation & validity assertions
            np.testing.assert_array_equal(result["sensor_ids"], data.sensor_ids)
            np.testing.assert_array_equal(result["times"][0], window.target_times)
            assert result["mph"].shape == result["severity"].labels.shape == (1, 6, 207)
            assert np.isfinite(result["mph"]).all()

            for key in ("probability", "duration", "warning"):
                table = result[key]
                np.testing.assert_array_equal(table.sensor_id.astype(str), data.sensor_ids)
                assert (table.origin == window.origin).all()
                if not sc.sensor_availability.any():
                    assert not table.prediction_valid.any()

            if not sc.sensor_availability.any():
                assert bool(result["fallback"][0])
                assert (result["warning"].warning_status == "insufficient_data").all()

            pooled.update(window.targets_mph, result["mph"][0], window.target_mask)
            w_metrics = m2["masked_metrics"](
                window.targets_mph, result["mph"][0], window.target_mask
            )

            fb = bool(result["fallback"][0])
            p_valid = int(result["probability"].prediction_valid.sum())
            d_valid = int(result["duration"].prediction_valid.sum())
            w_valid = int(result["warning"].prediction_valid.sum())
            fallback_count += int(fb)
            prob_valid_total += p_valid
            dur_valid_total += d_valid
            warn_valid_total += w_valid

            for status_key, cnt in (
                result["warning"].warning_status.value_counts().to_dict().items()
            ):
                warning_status_counts[str(status_key)] = (
                    warning_status_counts.get(str(status_key), 0) + int(cnt)
                )

            window_rows.append(
                {
                    "scenario_name": sc.scenario_name,
                    "window_index": win_idx,
                    "origin": str(window.origin),
                    "enabled_sensors": int(sc.sensor_availability.sum()),
                    "fallback_triggered": fb,
                    "valid_target_count": int(w_metrics["valid_count"]),
                    "mae_mph": round(float(w_metrics["mae_mph"]), 4),
                    "rmse_mph": round(float(w_metrics["rmse_mph"]), 4),
                    "mape_pct": round(float(w_metrics["mape_pct"]), 4),
                    "probability_valid": p_valid,
                    "duration_valid": d_valid,
                    "warning_valid": w_valid,
                }
            )

        pooled_res = pooled.result()
        enabled_count = int(sc.sensor_availability.sum())
        scenario_rows.append(
            {
                "scenario_name": sc.scenario_name,
                "scenario_type": sc.scenario_type,
                "active_cameras": ";".join(sc.active_cameras),
                "failed_cameras": ";".join(sc.failed_cameras),
                "num_active_cameras": len(sc.active_cameras),
                "covered_segments": len(sc.covered_segments),
                "segment_coverage_ratio": round(sc.segment_coverage_ratio, 4),
                "quality_weighted_coverage": round(sc.quality_weighted_coverage, 4),
                "enabled_sensors": enabled_count,
                "total_sensors": num_sensors,
                "enabled_sensor_pct": round((enabled_count / num_sensors) * 100.0, 2),
                "windows_evaluated": len(window_indices),
                "valid_target_count": int(pooled_res["valid_count"]),
                "mae_mph": round(float(pooled_res["mae_mph"]), 4),
                "rmse_mph": round(float(pooled_res["rmse_mph"]), 4),
                "mape_pct": round(float(pooled_res["mape_pct"]), 4),
                "fallback_windows": fallback_count,
                "fallback_rate_pct": round((fallback_count / len(window_indices)) * 100.0, 2),
                "probability_valid_pct": round((prob_valid_total / total_sensor_evals) * 100.0, 2),
                "duration_valid_pct": round((dur_valid_total / total_sensor_evals) * 100.0, 2),
                "warning_valid_pct": round((warn_valid_total / total_sensor_evals) * 100.0, 2),
                "warning_status_counts": json.dumps(warning_status_counts),
                "description": sc.description,
            }
        )

    results_df = pd.DataFrame(scenario_rows)
    windows_df = pd.DataFrame(window_rows)

    results_csv = out_path / "member2_integration_results.csv"
    windows_csv = out_path / "member2_integration_window_results.csv"
    results_df.to_csv(results_csv, index=False)
    windows_df.to_csv(windows_csv, index=False)

    mae_rmse_png, cov_png = plot_integration_results(results_df, out_path)

    # Compute error deltas relative to full_sensors_baseline
    full_row = results_df[results_df["scenario_name"] == "full_sensors_baseline"].iloc[0]
    deltas = []
    for _, row in results_df.iterrows():
        deltas.append(
            {
                "scenario_name": str(row["scenario_name"]),
                "enabled_sensors": int(row["enabled_sensors"]),
                "mae_mph": float(row["mae_mph"]),
                "rmse_mph": float(row["rmse_mph"]),
                "mae_delta_vs_full": round(float(row["mae_mph"] - full_row["mae_mph"]), 4),
                "rmse_delta_vs_full": round(float(row["rmse_mph"] - full_row["rmse_mph"]), 4),
            }
        )

    summary_payload = {
        "integration_scope": "Member 3 Camera Placement & Robustness -> Member 2 FrozenStack (Validation Only)",
        "split_used": "validation",
        "total_validation_steps": int(len(data.times)),
        "total_validation_windows": int(len(data)),
        "evaluated_window_count": len(window_indices),
        "evaluated_window_indices": window_indices,
        "evaluated_origins_range": [
            str(data[window_indices[0]].origin),
            str(data[window_indices[-1]].origin),
        ],
        "is_proxy_mapping": True,
        "proxy_mapping_disclaimer": PROXY_MAPPING_DISCLAIMER,
        "member2_repository": str(m2["repo_path"]),
        "camera_network_name": net.name,
        "camera_placement_optimizer": {
            "method": placement.method,
            "budget": placement.metrics["budget"],
            "selected_cameras": placement.selected_sites,
            "num_cameras": placement.metrics["num_cameras"],
            "installation_cost": placement.metrics["installation_cost"],
            "maintenance_cost": placement.metrics["maintenance_cost"],
            "total_cost": placement.metrics["total_cost"],
            "coverage_ratio": placement.metrics["coverage_ratio"],
            "traffic_weighted_coverage": placement.metrics["traffic_weighted_coverage"],
            "quality_weighted_coverage": placement.metrics["quality_weighted_coverage"],
            "bottleneck_coverage_ratio": placement.metrics["bottleneck_coverage_ratio"],
            "covered_segments": placement.metrics["covered_segments"],
        },
        "segment_to_sensor_proxy_counts": {
            seg_id: len(indices) for seg_id, indices in seg_to_sensor_indices.items()
        },
        "scenario_results": scenario_rows,
        "deltas_vs_full_sensors": deltas,
        "artifacts": {
            "results_csv": str(results_csv),
            "window_results_csv": str(windows_csv),
            "proxy_map_csv": str(proxy_csv),
            "mae_rmse_png": str(mae_rmse_png),
            "coverage_vs_forecast_png": str(cov_png),
        },
    }
    summary_json = out_path / "member2_integration_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return {
        "placement": placement,
        "results_df": results_df,
        "windows_df": windows_df,
        "proxy_df": proxy_df,
        "summary": summary_payload,
        "artifacts": {**summary_payload["artifacts"], "summary_json": str(summary_json)},
    }


def main() -> None:
    """CLI entrypoint for Member 3 -> Member 2 validation integration."""
    parser = argparse.ArgumentParser(
        description="Run Member 3 + Member 2 FrozenStack validation integration."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    parser.add_argument("--member2-repo", type=Path, default=DEFAULT_MEMBER2_REPO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-windows", type=int, default=DEFAULT_NUM_VALIDATION_WINDOWS)
    args = parser.parse_args()

    net = load_camera_network(args.config)
    res = run_member2_integration(
        network=net,
        budget=args.budget,
        member2_repo=args.member2_repo,
        output_dir=args.output_dir,
        num_windows=args.num_windows,
    )

    p = res["placement"]
    print("=" * 78)
    print("Member 3 + Member 2 FrozenStack Validation Integration")
    print(f"Placement: {p.method} | Budget: ${p.metrics['budget']:,.2f} | Cost: ${p.metrics['total_cost']:,.2f}")
    print(f"Selected Cameras: {p.selected_sites} | Segment Cov: {p.metrics['coverage_ratio'] * 100:.2f}%")
    print(f"Proxy Notice: {PROXY_MAPPING_DISCLAIMER}")
    print("-" * 78)
    cols = [
        "scenario_name",
        "enabled_sensors",
        "segment_coverage_ratio",
        "mae_mph",
        "rmse_mph",
        "mape_pct",
        "fallback_windows",
        "probability_valid_pct",
        "warning_valid_pct",
    ]
    print(res["results_df"][cols].to_string(index=False))
    print("-" * 78)
    print("Generated artifacts:")
    for key, val in res["artifacts"].items():
        print(f"  - {key}: {val}")
    print("=" * 78)


if __name__ == "__main__":
    main()
