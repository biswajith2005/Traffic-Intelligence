"""Phase 3 Runner: Camera Failure Simulation, Recovery Benchmark, and Plots.

Runs reproducible Phase 3 robustness experiments on the Phase 1 simulated
network and Phase 2 selected camera deployments ($18,000 budget), exports
CSV/JSON summaries and comparison graphs under ``outputs/``, and verifies
the standalone ``CameraDropoutMasker`` utility.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from camera_network import CameraNetwork, DEFAULT_OUTPUT_DIR, load_camera_network
from optimize_camera_placement import (
    exhaustive_optimal_selection,
    greedy_cost_benefit_selection,
)
from camera_failure_simulation import (
    CameraDropoutMasker,
    build_standard_failure_suite,
    evaluate_coverage_degradation,
    simulate_all_cameras_unavailable,
)
from missing_camera_robustness import (
    evaluate_reconstruction_metrics,
    generate_simulated_corridor_observations,
    recover_missing_camera_features,
    resolve_all_cameras_unavailable,
)


RECOVERY_METHODS: tuple[str, ...] = (
    "no_recovery",
    "temporal_fallback",
    "spatial_neighbor",
    "spatiotemporal_hybrid",
)

METHOD_LABELS: dict[str, str] = {
    "no_recovery": "No Recovery (Unresolved)",
    "temporal_fallback": "Temporal Fallback",
    "spatial_neighbor": "Spatial Neighbor (Empirical)",
    "spatiotemporal_hybrid": "Spatio-Temporal Hybrid",
}

METHOD_COLORS: dict[str, str] = {
    "no_recovery": "#737373",
    "temporal_fallback": "#d95f02",
    "spatial_neighbor": "#7570b3",
    "spatiotemporal_hybrid": "#1b7837",
}


def plot_coverage_degradation(
    degradation_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot coverage retention across failure scenarios for Greedy vs Optimal."""
    df = degradation_df.copy()

    def _canonical_key(row: pd.Series) -> str:
        ftype = str(row["failure_type"])
        sname = str(row["scenario_name"])
        if ftype == "single_camera":
            return "single_camera"
        if ftype == "multiple_camera":
            return "multiple_camera"
        return sname

    df["canonical_scenario"] = df.apply(_canonical_key, axis=1)

    order = [
        ("single_camera", "Single Cam (2nd)"),
        ("most_important_camera_failure", "Top Cam Failure"),
        ("multiple_camera", "Multi (2 Cams)"),
        ("random_dropout_10pct", "Dropout 10%"),
        ("random_dropout_20pct", "Dropout 20%"),
        ("random_dropout_30pct", "Dropout 30%"),
        ("random_dropout_50pct", "Dropout 50%"),
        ("intermittent_outages", "Intermittent"),
        ("all_cameras_unavailable", "All Offline"),
    ]
    present = set(df["canonical_scenario"].unique())
    scenarios = [k for k, _ in order if k in present]
    label_map = dict(order)
    for k in sorted(present - set(scenarios)):
        scenarios.append(k)
        label_map[k] = k

    short_labels = [label_map[k] for k in scenarios]
    strategies = list(df["placement_strategy"].unique())
    x = np.arange(len(scenarios))
    width = 0.36

    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    colors = {"greedy_cost_benefit": "#2166ac", "exhaustive_optimal": "#1b7837"}

    for idx, strat in enumerate(strategies):
        sub = df[df["placement_strategy"] == strat].set_index("canonical_scenario")
        vals = [
            float(sub.loc[s, "quality_weighted_retained_pct"])
            if s in sub.index
            else 0.0
            for s in scenarios
        ]
        offset = (idx - (len(strategies) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=strat.replace("_", " ").title(),
            color=colors.get(strat, "#444444"),
            alpha=0.9,
        )
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=22, ha="right")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Quality-Weighted Traffic Coverage Retained (%)")
    ax.set_title(
        "Coverage Retention Under Camera Failure Scenarios ($18k Budget, Simulated Corridor)"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_recovery_comparison(
    recovery_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot MAE across dropout rates and failure modes for recovery strategies."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Panel 1: Random dropout rate sweep (10%, 20%, 30%, 50%)
    ax_rate = axes[0]
    dropout_sub = recovery_df[
        recovery_df["failure_type"] == "random_dropout"
    ].copy()
    dropout_sub["rate_pct"] = dropout_sub["realized_missing_rate"] * 100.0

    for method in ("temporal_fallback", "spatial_neighbor", "spatiotemporal_hybrid"):
        sub = dropout_sub[dropout_sub["method"] == method].sort_values(
            "scenario_name"
        )
        ax_rate.plot(
            [10, 20, 30, 50],
            sub["mae"].to_numpy(dtype=float),
            marker="o",
            linewidth=2.0,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )

    ax_rate.set_xlabel("Random Camera Dropout Rate (%)")
    ax_rate.set_ylabel("Occupancy Reconstruction MAE (% pts)")
    ax_rate.set_title("Reconstruction MAE vs. Random Dropout Rate")
    ax_rate.set_xticks([10, 20, 30, 50])
    ax_rate.grid(True, alpha=0.3)
    ax_rate.legend(loc="upper left", fontsize=8.5)

    # Panel 2: Recovery MAE across key failure modes
    ax_modes = axes[1]
    key_scenarios = [
        sc
        for sc in recovery_df["scenario_name"].unique()
        if sc != "all_cameras_unavailable"
        and not sc.startswith("random_dropout_20")
        and not sc.startswith("random_dropout_30")
    ]
    x = np.arange(len(key_scenarios))
    methods_plot = ("temporal_fallback", "spatial_neighbor", "spatiotemporal_hybrid")
    width = 0.25

    for idx, method in enumerate(methods_plot):
        sub = recovery_df[recovery_df["method"] == method].set_index("scenario_name")
        vals = [float(sub.loc[sc, "mae"]) for sc in key_scenarios]
        offset = (idx - 1.0) * width
        ax_modes.bar(
            x + offset,
            vals,
            width,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
            alpha=0.9,
        )

    short_names = [
        s.replace("single_failure_", "Single: ")
        .replace("most_important_camera_failure", "Top Cam")
        .replace("multi_failure_2cams", "Multi (2)")
        .replace("random_dropout_10pct", "Drop 10%")
        .replace("random_dropout_50pct", "Drop 50%")
        .replace("intermittent_outages", "Intermittent")
        for s in key_scenarios
    ]
    ax_modes.set_xticks(x)
    ax_modes.set_xticklabels(short_names, rotation=22, ha="right")
    ax_modes.set_ylabel("Occupancy Reconstruction MAE (% pts)")
    ax_modes.set_title("Recovery MAE Across Failure Modes (Simulated Benchmark)")
    ax_modes.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Missing-Camera Feature Recovery Comparison (Simulated Multi-Camera Corridor)",
        fontsize=11.5,
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_phase3_experiments(
    network: CameraNetwork,
    budget: float | None = None,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    num_steps: int = 240,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute Phase 3 failure simulation, recovery benchmark, and exports."""
    active_budget = network.default_budget if budget is None else float(budget)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    greedy_res = greedy_cost_benefit_selection(network, budget=active_budget)
    optimal_res = exhaustive_optimal_selection(network, budget=active_budget)

    deployments = {
        "greedy_cost_benefit": greedy_res.selected_sites,
        "exhaustive_optimal": optimal_res.selected_sites,
    }

    # 1. Coverage degradation across Greedy and Exhaustive Optimal deployments
    degradation_rows: list[dict[str, Any]] = []
    eval_steps = num_steps // 2
    for strat_name, sites in deployments.items():
        suite = build_standard_failure_suite(
            network, sites, num_steps=eval_steps, seed=seed
        )
        for sc in suite:
            row = evaluate_coverage_degradation(network, sc)
            row["placement_strategy"] = strat_name
            row["deployed_sites"] = ";".join(sites)
            degradation_rows.append(row)

    degradation_df = pd.DataFrame(degradation_rows)
    degradation_csv = out_path / "phase3_coverage_degradation.csv"
    degradation_df.to_csv(degradation_csv, index=False)

    # 2. Simulated corridor multi-camera feature reconstruction benchmark
    #    on the greedy_cost_benefit deployed set (5 cameras covering 85.7% corridor).
    primary_strategy = "greedy_cost_benefit"
    primary_sites = deployments[primary_strategy]
    sim_df, sim_meta = generate_simulated_corridor_observations(
        network, primary_sites, num_steps=num_steps, seed=seed
    )
    calibration_df = sim_df.iloc[:eval_steps].copy()
    evaluation_df = sim_df.iloc[eval_steps:].copy()

    recovery_suite = build_standard_failure_suite(
        network, primary_sites, num_steps=eval_steps, seed=seed
    )

    recovery_rows: list[dict[str, Any]] = []
    for sc in recovery_suite:
        for method in RECOVERY_METHODS:
            rec_out = recover_missing_camera_features(
                network=network,
                calibration_df=calibration_df,
                observed_df=evaluation_df,
                scenario=sc,
                method=method,
                min_correlation=0.50,
                all_offline_fallback="explicit_unavailable",
            )
            metrics = evaluate_reconstruction_metrics(evaluation_df, rec_out, sc)
            recovery_rows.append(
                {
                    "placement_strategy": primary_strategy,
                    "scenario_name": sc.scenario_name,
                    "failure_type": sc.failure_type,
                    "method": method,
                    "realized_missing_rate": round(sc.realized_missing_rate, 4),
                    "total_missing_entries": metrics["total_missing_entries"],
                    "resolved_missing_entries": metrics["resolved_missing_entries"],
                    "unresolved_missing_entries": metrics["unresolved_missing_entries"],
                    "resolved_rate_pct": metrics["resolved_rate_pct"],
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "all_offline_steps": rec_out.all_offline_steps,
                    "all_offline_status": rec_out.all_offline_status,
                    "classification_status": "NOT_EVALUATED_NO_REAL_GROUND_TRUTH",
                }
            )

    recovery_df = pd.DataFrame(recovery_rows)
    recovery_csv = out_path / "phase3_recovery_benchmark.csv"
    recovery_df.to_csv(recovery_csv, index=False)

    # 3. Explicit All-Cameras-Unavailable Fallback comparison
    all_off_sc = simulate_all_cameras_unavailable(
        network, primary_sites, num_steps=eval_steps
    )
    fallback_rows: list[dict[str, Any]] = []
    for mode in ("explicit_unavailable", "historical_average"):
        rec_fb = recover_missing_camera_features(
            network=network,
            calibration_df=calibration_df,
            observed_df=evaluation_df,
            scenario=all_off_sc,
            method="spatiotemporal_hybrid",
            all_offline_fallback=mode,
        )
        fb_metrics = evaluate_reconstruction_metrics(evaluation_df, rec_fb, all_off_sc)
        direct_fb = resolve_all_cameras_unavailable(
            primary_sites,
            fallback_mode=mode,
            historical_averages=calibration_df[primary_sites].mean()
            if mode == "historical_average"
            else None,
        )
        fallback_rows.append(
            {
                "fallback_mode": mode,
                "status": direct_fb.status,
                "is_fallback": direct_fb.is_fallback,
                "confidence": direct_fb.confidence,
                "resolved_rate_pct": fb_metrics["resolved_rate_pct"],
                "mae": fb_metrics["mae"],
                "rmse": fb_metrics["rmse"],
                "notes": direct_fb.notes,
            }
        )

    fallback_df = pd.DataFrame(fallback_rows)
    fallback_csv = out_path / "phase3_all_cameras_fallback.csv"
    fallback_df.to_csv(fallback_csv, index=False)

    # 4. Standalone verification of CameraDropoutMasker (Member 2 integration pending)
    masker = CameraDropoutMasker(
        dropout_probs=(0.10, 0.20, 0.30, 0.50),
        burst_prob=0.25,
        burst_length=6,
        append_mask_indicator=True,
        seed=seed,
    )
    sample_windows = np.stack(
        [
            evaluation_df.iloc[i : i + 20].to_numpy(dtype=float)
            for i in range(0, len(evaluation_df) - 20, 10)
        ],
        axis=0,
    )
    masked_batch = masker.apply(sample_windows, training=True)

    # 5. Graphs
    degradation_png = plot_coverage_degradation(
        degradation_df, out_path / "phase3_coverage_degradation.png"
    )
    recovery_png = plot_recovery_comparison(
        recovery_df, out_path / "phase3_recovery_comparison.png"
    )

    summary = {
        "network_name": network.name,
        "is_simulated": True,
        "simulation_disclaimer": (
            "Coverage degradation uses the simulated 12-site corridor topology. "
            "Feature reconstruction MAE/RMSE are evaluated on a synthetic "
            "corridor wave benchmark because no synchronized multi-camera field "
            "dataset is present. Congestion classification accuracy/Macro-F1 "
            "and Member 2 forecasting dropout training are NOT evaluated here "
            "because real multi-camera labels and Member 2's model interface are "
            "not yet available in the repository."
        ),
        "budget": active_budget,
        "deployments": deployments,
        "simulated_timeseries_meta": sim_meta,
        "camera_dropout_masker": {
            "integration_status": masker.forecasting_integration_status,
            "verified_batch_shape": list(sample_windows.shape),
            "masked_with_indicator_shape": list(masked_batch.features_with_mask.shape),
            "sample_effective_dropout_rate": round(
                masked_batch.effective_dropout_rate, 4
            ),
        },
        "artifacts": {
            "coverage_degradation_csv": str(degradation_csv),
            "recovery_benchmark_csv": str(recovery_csv),
            "all_cameras_fallback_csv": str(fallback_csv),
            "coverage_degradation_png": str(degradation_png),
            "recovery_comparison_png": str(recovery_png),
        },
    }
    summary_json = out_path / "phase3_robustness_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "degradation_df": degradation_df,
        "recovery_df": recovery_df,
        "fallback_df": fallback_df,
        "artifacts": {**summary["artifacts"], "summary_json": str(summary_json)},
    }


def main() -> None:
    """CLI entrypoint for Phase 3 missing-camera robustness experiments."""
    parser = argparse.ArgumentParser(
        description="Run Phase 3 camera failure simulation and recovery benchmark."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--budget", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    network = load_camera_network(args.config)
    res = run_phase3_experiments(
        network,
        budget=args.budget,
        output_dir=args.output_dir,
        num_steps=args.num_steps,
        seed=args.seed,
    )

    print("=" * 72)
    print("Phase 3: Coverage Degradation Summary (Exhaustive Optimal vs Greedy)")
    print("-" * 72)
    deg = res["degradation_df"]
    print(
        deg[
            [
                "placement_strategy",
                "scenario_name",
                "realized_missing_rate",
                "mean_coverage_ratio",
                "quality_weighted_retained_pct",
            ]
        ].to_string(index=False)
    )
    print("-" * 72)
    print("Phase 3: Simulated Feature Recovery Summary (Greedy Deployment)")
    print("-" * 72)
    rec = res["recovery_df"]
    print(
        rec[
            [
                "scenario_name",
                "method",
                "resolved_rate_pct",
                "mae",
                "rmse",
                "all_offline_status",
            ]
        ].to_string(index=False)
    )
    print("-" * 72)
    print("All-Cameras-Unavailable Fallback Modes:")
    print(res["fallback_df"][["fallback_mode", "status", "resolved_rate_pct", "mae", "rmse"]].to_string(index=False))
    print("-" * 72)
    print("Generated artifacts:")
    for key, val in res["artifacts"].items():
        print(f"  - {key}: {val}")
    print("=" * 72)


if __name__ == "__main__":
    main()
