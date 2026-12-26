"""Phase 2: Cost-Aware Camera Placement Optimization and Baselines.

Implements and compares six camera placement strategies over a configurable
``CameraNetwork`` (from ``src/camera_network.py``):
1. Greedy cost-benefit selection (budgeted submodular marginal gain per cost).
2. Random selection baseline (seeded single-run and multi-seed summary).
3. High-traffic selection baseline (prioritizes high baseline traffic weight).
4. Road-network centrality selection baseline (prioritizes topological hub segments).
5. Uniform spatial distribution baseline (farthest-point spread across site coords).
6. Exhaustive optimal selection (exact search for small candidate sets).

IMPORTANT:
    All evaluations on the default network reflect **simulated** topology,
    costs, coverage scores, and traffic weights. They do not represent
    real-world traffic counts or forecasting accuracy.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from camera_network import (
    CameraNetwork,
    DEFAULT_OUTPUT_DIR,
    load_camera_network,
)


DEFAULT_EXHAUSTIVE_MAX_SITES = 18
DEFAULT_RANDOM_TRIALS = 30
DEFAULT_RANDOM_SEED = 42
DEFAULT_SWEEP_BUDGETS: tuple[float, ...] = tuple(
    float(b) for b in range(3000, 48000, 3000)
)


@dataclass(frozen=True)
class PlacementResult:
    """Standardized output record for one camera placement algorithm run."""

    method: str
    selected_sites: list[str]
    metrics: dict[str, Any]
    runtime_ms: float
    status: str = "ok"
    notes: str = ""

    def to_summary_row(self) -> dict[str, Any]:
        """Flatten result into a CSV-friendly dictionary."""
        m = self.metrics
        return {
            "method": self.method,
            "status": self.status,
            "budget": m["budget"],
            "num_cameras": m["num_cameras"],
            "installation_cost": m["installation_cost"],
            "maintenance_cost": m["maintenance_cost"],
            "total_cost": m["total_cost"],
            "within_budget": m["within_budget"],
            "budget_utilization": m["budget_utilization"],
            "num_segments_covered": m["num_segments_covered"],
            "total_segments": m["total_segments"],
            "coverage_ratio": m["coverage_ratio"],
            "traffic_weighted_coverage": m["traffic_weighted_coverage"],
            "quality_weighted_coverage": m["quality_weighted_coverage"],
            "mean_segment_quality": m["mean_segment_quality"],
            "bottleneck_coverage_ratio": m["bottleneck_coverage_ratio"],
            "redundancy_ratio": m["redundancy_ratio"],
            "runtime_ms": round(self.runtime_ms, 3),
            "selected_sites": ";".join(self.selected_sites),
            "notes": self.notes,
        }


def _resolve_budget(network: CameraNetwork, budget: float | None) -> float:
    active = network.default_budget if budget is None else float(budget)
    if active <= 0:
        raise ValueError("budget must be positive.")
    return active


def _build_precomputed_arrays(
    network: CameraNetwork,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Extract site IDs, segment IDs, costs, traffic weights, and quality matrix."""
    site_ids = network.site_ids
    seg_ids = network.segment_ids
    costs = np.array([network.site_cost(sid) for sid in site_ids], dtype=float)
    weights = np.array(
        [network.segments[seg_id].baseline_traffic_weight for seg_id in seg_ids],
        dtype=float,
    )
    quality_matrix = network.coverage_matrix(binary=False).to_numpy(dtype=float)
    return site_ids, seg_ids, costs, weights, quality_matrix


def _objective_score(
    current_max_quality: np.ndarray,
    weights: np.ndarray,
    total_weight: float,
) -> float:
    if total_weight <= 0:
        return 0.0
    return float(np.dot(weights, current_max_quality) / total_weight)


def _greedy_by_static_score(
    network: CameraNetwork,
    site_scores: dict[str, float],
    budget: float,
) -> list[str]:
    """Select sites in descending static score order while respecting budget."""
    ranked = sorted(
        network.site_ids,
        key=lambda sid: (-site_scores[sid], network.site_cost(sid), sid),
    )
    selected: list[str] = []
    remaining = budget
    for sid in ranked:
        cost = network.site_cost(sid)
        if cost <= remaining + 1e-9:
            selected.append(sid)
            remaining -= cost
    return selected


def greedy_cost_benefit_selection(
    network: CameraNetwork,
    budget: float | None = None,
) -> PlacementResult:
    """Budgeted submodular greedy selection maximizing marginal gain per unit cost.

    Compares the cost-normalized greedy solution against the best single
    affordable camera (classic 1/2-approximation safeguard for budgeted
    submodular maximization) and returns the higher-scoring subset.
    """
    t0 = time.perf_counter()
    active_budget = _resolve_budget(network, budget)
    site_ids, _, costs, weights, quality_matrix = _build_precomputed_arrays(network)
    total_weight = float(np.sum(weights))

    selected_indices: list[int] = []
    selected_set: set[int] = set()
    current_max = np.zeros(len(network.segments), dtype=float)
    current_obj = 0.0
    remaining = active_budget

    while True:
        best_idx = -1
        best_ratio = 0.0
        best_gain = 0.0

        for idx in range(len(site_ids)):
            if idx in selected_set or costs[idx] > remaining + 1e-9:
                continue
            cand_max = np.maximum(current_max, quality_matrix[idx])
            cand_obj = _objective_score(cand_max, weights, total_weight)
            gain = cand_obj - current_obj
            if gain <= 1e-12:
                continue
            ratio = gain / costs[idx] if costs[idx] > 0 else float("inf")
            if ratio > best_ratio + 1e-12 or (
                abs(ratio - best_ratio) <= 1e-12 and gain > best_gain + 1e-12
            ):
                best_ratio = ratio
                best_gain = gain
                best_idx = idx

        if best_idx == -1:
            break

        selected_indices.append(best_idx)
        selected_set.add(best_idx)
        current_max = np.maximum(current_max, quality_matrix[best_idx])
        current_obj = _objective_score(current_max, weights, total_weight)
        remaining -= costs[best_idx]

    greedy_sites = [site_ids[i] for i in selected_indices]
    greedy_obj = current_obj

    # Safeguard: check best single affordable site
    best_single_site: str | None = None
    best_single_obj = -1.0
    for idx, sid in enumerate(site_ids):
        if costs[idx] <= active_budget + 1e-9:
            obj = _objective_score(quality_matrix[idx], weights, total_weight)
            if obj > best_single_obj + 1e-12:
                best_single_obj = obj
                best_single_site = sid

    if best_single_site is not None and best_single_obj > greedy_obj + 1e-12:
        chosen_sites = [best_single_site]
        note = "Selected best single site (exceeded ratio-greedy subset)."
    else:
        chosen_sites = greedy_sites
        note = "Budgeted marginal quality_weighted_coverage per unit cost."

    metrics = network.evaluate_selection(chosen_sites, budget=active_budget)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PlacementResult(
        method="greedy_cost_benefit",
        selected_sites=chosen_sites,
        metrics=metrics,
        runtime_ms=elapsed_ms,
        notes=note,
    )


def random_selection(
    network: CameraNetwork,
    budget: float | None = None,
    seed: int = DEFAULT_RANDOM_SEED,
) -> PlacementResult:
    """Random selection baseline: greedily packs a seeded random permutation."""
    t0 = time.perf_counter()
    active_budget = _resolve_budget(network, budget)
    rng = np.random.default_rng(seed)
    shuffled = list(network.site_ids)
    rng.shuffle(shuffled)

    selected: list[str] = []
    remaining = active_budget
    for sid in shuffled:
        cost = network.site_cost(sid)
        if cost <= remaining + 1e-9:
            selected.append(sid)
            remaining -= cost

    metrics = network.evaluate_selection(selected, budget=active_budget)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PlacementResult(
        method="random_baseline",
        selected_sites=selected,
        metrics=metrics,
        runtime_ms=elapsed_ms,
        notes=f"Seeded random permutation packing (seed={seed}).",
    )


def random_baseline_summary(
    network: CameraNetwork,
    budget: float | None = None,
    num_trials: int = DEFAULT_RANDOM_TRIALS,
    base_seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Run multiple seeded random selections and return mean/std statistics."""
    if num_trials <= 0:
        raise ValueError("num_trials must be positive.")
    active_budget = _resolve_budget(network, budget)

    trial_rows = []
    for i in range(num_trials):
        res = random_selection(network, budget=active_budget, seed=base_seed + i)
        row = res.to_summary_row()
        row["seed"] = base_seed + i
        trial_rows.append(row)

    trials_df = pd.DataFrame(trial_rows)
    numeric_cols = [
        "num_cameras",
        "total_cost",
        "budget_utilization",
        "coverage_ratio",
        "traffic_weighted_coverage",
        "quality_weighted_coverage",
        "bottleneck_coverage_ratio",
        "redundancy_ratio",
    ]
    summary: dict[str, float] = {}
    for col in numeric_cols:
        summary[f"{col}_mean"] = round(float(trials_df[col].mean()), 4)
        summary[f"{col}_std"] = round(float(trials_df[col].std(ddof=0)), 4)
    return summary, trials_df


def high_traffic_selection(
    network: CameraNetwork,
    budget: float | None = None,
) -> PlacementResult:
    """Select sites covering the highest cumulative traffic-weighted segments."""
    t0 = time.perf_counter()
    active_budget = _resolve_budget(network, budget)

    site_scores = {
        sid: sum(
            network.segments[seg_id].baseline_traffic_weight * quality
            for seg_id, quality in site.covered_segments.items()
        )
        for sid, site in network.sites.items()
    }
    selected = _greedy_by_static_score(network, site_scores, active_budget)
    metrics = network.evaluate_selection(selected, budget=active_budget)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PlacementResult(
        method="high_traffic",
        selected_sites=selected,
        metrics=metrics,
        runtime_ms=elapsed_ms,
        notes="Greedy rank by sum(baseline_traffic_weight * coverage_quality).",
    )


def centrality_selection(
    network: CameraNetwork,
    budget: float | None = None,
) -> PlacementResult:
    """Select sites covering segments with highest road-network centrality.

    Uses an equal-weighted blend of normalized directed betweenness centrality
    and degree centrality on ``network.to_road_graph()`` so both junction
    hubs and connected entry/exit corridors are differentiated purely by
    road topology.
    """
    t0 = time.perf_counter()
    active_budget = _resolve_budget(network, budget)
    road_graph = network.to_road_graph()

    betweenness = nx.betweenness_centrality(road_graph, normalized=True)
    degree = nx.degree_centrality(road_graph)

    max_b = max(betweenness.values()) if betweenness else 1.0
    max_d = max(degree.values()) if degree else 1.0
    max_b = max_b if max_b > 0 else 1.0
    max_d = max_d if max_d > 0 else 1.0

    seg_centrality = {
        seg_id: 0.5 * (betweenness[seg_id] / max_b) + 0.5 * (degree[seg_id] / max_d)
        for seg_id in network.segment_ids
    }

    site_scores = {
        sid: sum(
            seg_centrality[seg_id] * quality
            for seg_id, quality in site.covered_segments.items()
        )
        for sid, site in network.sites.items()
    }
    selected = _greedy_by_static_score(network, site_scores, active_budget)
    metrics = network.evaluate_selection(selected, budget=active_budget)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PlacementResult(
        method="road_network_centrality",
        selected_sites=selected,
        metrics=metrics,
        runtime_ms=elapsed_ms,
        notes="Greedy rank by road-graph normalized (betweenness + degree) centrality.",
    )


def uniform_spatial_selection(
    network: CameraNetwork,
    budget: float | None = None,
) -> PlacementResult:
    """Uniform spatial distribution via farthest-point sampling over (x, y) coords.

    Initializes with the affordable site closest to the geometric centroid of all
    candidate sites, then iteratively adds the affordable site maximizing its
    minimum Euclidean distance to already selected sites.
    """
    t0 = time.perf_counter()
    active_budget = _resolve_budget(network, budget)

    coords = {
        sid: np.array([site.x, site.y], dtype=float)
        for sid, site in network.sites.items()
    }
    centroid = np.mean(list(coords.values()), axis=0)

    affordable = [
        sid
        for sid in network.site_ids
        if network.site_cost(sid) <= active_budget + 1e-9
    ]
    if not affordable:
        metrics = network.evaluate_selection([], budget=active_budget)
        return PlacementResult(
            method="uniform_spatial",
            selected_sites=[],
            metrics=metrics,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            notes="No candidate site fits within budget.",
        )

    first = min(
        affordable,
        key=lambda sid: (float(np.linalg.norm(coords[sid] - centroid)), sid),
    )
    selected = [first]
    selected_set = {first}
    remaining = active_budget - network.site_cost(first)

    while True:
        candidates = [
            sid
            for sid in network.site_ids
            if sid not in selected_set and network.site_cost(sid) <= remaining + 1e-9
        ]
        if not candidates:
            break

        next_site = max(
            candidates,
            key=lambda sid: (
                min(float(np.linalg.norm(coords[sid] - coords[sel])) for sel in selected),
                -network.site_cost(sid),
                sid,
            ),
        )
        selected.append(next_site)
        selected_set.add(next_site)
        remaining -= network.site_cost(next_site)

    metrics = network.evaluate_selection(selected, budget=active_budget)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PlacementResult(
        method="uniform_spatial",
        selected_sites=selected,
        metrics=metrics,
        runtime_ms=elapsed_ms,
        notes="Farthest-point Euclidean spread over candidate site coordinates.",
    )


def exhaustive_optimal_selection(
    network: CameraNetwork,
    budget: float | None = None,
    max_sites: int = DEFAULT_EXHAUSTIVE_MAX_SITES,
) -> PlacementResult:
    """Exact exhaustive subset search maximizing quality_weighted_coverage under budget.

    Tie-breaking order when ``quality_weighted_coverage`` is equal (within 1e-9):
    higher ``traffic_weighted_coverage`` -> higher ``coverage_ratio`` ->
    higher ``bottleneck_coverage_ratio`` -> lower ``total_cost``.
    """
    t0 = time.perf_counter()
    active_budget = _resolve_budget(network, budget)
    n_sites = len(network.sites)

    if n_sites > max_sites:
        empty_metrics = network.evaluate_selection([], budget=active_budget)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PlacementResult(
            method="exhaustive_optimal",
            selected_sites=[],
            metrics=empty_metrics,
            runtime_ms=elapsed_ms,
            status="skipped_too_large",
            notes=(
                f"Skipped: {n_sites} candidate sites exceeds max_sites={max_sites} "
                f"(2^{n_sites} subsets)."
            ),
        )

    site_ids, seg_ids, costs, weights, quality_matrix = _build_precomputed_arrays(
        network
    )
    total_weight = float(np.sum(weights))
    binary_matrix = quality_matrix >= network.coverage_threshold
    bottleneck_mask = np.array(
        [network.segments[seg_id].is_bottleneck for seg_id in seg_ids], dtype=bool
    )
    n_segments = len(seg_ids)
    n_bottlenecks = int(np.sum(bottleneck_mask))

    best_key = (-1.0, -1.0, -1.0, -1.0, 0.0)
    best_mask = 0
    feasible_count = 0

    for mask in range(1 << n_sites):
        idx_list = [i for i in range(n_sites) if (mask >> i) & 1]
        if not idx_list:
            subset_cost = 0.0
            if subset_cost > active_budget + 1e-9:
                continue
            feasible_count += 1
            key = (0.0, 0.0, 0.0, 1.0 if n_bottlenecks == 0 else 0.0, 0.0)
        else:
            subset_cost = float(costs[idx_list].sum())
            if subset_cost > active_budget + 1e-9:
                continue
            feasible_count += 1
            max_q = quality_matrix[idx_list].max(axis=0)
            cov_b = binary_matrix[idx_list].any(axis=0)

            qual_w_cov = (
                float(np.dot(weights, max_q) / total_weight)
                if total_weight > 0
                else 0.0
            )
            traf_w_cov = (
                float(np.dot(weights, cov_b) / total_weight)
                if total_weight > 0
                else 0.0
            )
            cov_ratio = float(np.sum(cov_b) / n_segments)
            bn_ratio = (
                float(np.sum(cov_b & bottleneck_mask) / n_bottlenecks)
                if n_bottlenecks > 0
                else 1.0
            )
            key = (
                round(qual_w_cov, 9),
                round(traf_w_cov, 9),
                round(cov_ratio, 9),
                round(bn_ratio, 9),
                -round(subset_cost, 6),
            )

        if key > best_key:
            best_key = key
            best_mask = mask

    best_sites = [site_ids[i] for i in range(n_sites) if (best_mask >> i) & 1]
    metrics = network.evaluate_selection(best_sites, budget=active_budget)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PlacementResult(
        method="exhaustive_optimal",
        selected_sites=best_sites,
        metrics=metrics,
        runtime_ms=elapsed_ms,
        notes=f"Exact search across {feasible_count} feasible subsets (of {1 << n_sites}).",
    )


def run_all_methods(
    network: CameraNetwork,
    budget: float | None = None,
    random_seed: int = DEFAULT_RANDOM_SEED,
    exhaustive_max_sites: int = DEFAULT_EXHAUSTIVE_MAX_SITES,
) -> list[PlacementResult]:
    """Run all six placement methods for a single budget."""
    active_budget = _resolve_budget(network, budget)
    methods: list[Callable[[], PlacementResult]] = [
        lambda: greedy_cost_benefit_selection(network, active_budget),
        lambda: exhaustive_optimal_selection(
            network, active_budget, max_sites=exhaustive_max_sites
        ),
        lambda: high_traffic_selection(network, active_budget),
        lambda: centrality_selection(network, active_budget),
        lambda: uniform_spatial_selection(network, active_budget),
        lambda: random_selection(network, active_budget, seed=random_seed),
    ]
    return [fn() for fn in methods]


def run_budget_sweep(
    network: CameraNetwork,
    budgets: Iterable[float] = DEFAULT_SWEEP_BUDGETS,
    num_random_trials: int = DEFAULT_RANDOM_TRIALS,
    base_seed: int = DEFAULT_RANDOM_SEED,
    exhaustive_max_sites: int = DEFAULT_EXHAUSTIVE_MAX_SITES,
) -> pd.DataFrame:
    """Evaluate all six methods across a sequence of cost budgets."""
    rows: list[dict[str, Any]] = []
    for budget in budgets:
        b_val = float(budget)
        results = run_all_methods(
            network,
            budget=b_val,
            random_seed=base_seed,
            exhaustive_max_sites=exhaustive_max_sites,
        )
        rand_summary, _ = random_baseline_summary(
            network, budget=b_val, num_trials=num_random_trials, base_seed=base_seed
        )
        for res in results:
            row = res.to_summary_row()
            if res.method == "random_baseline":
                row["coverage_ratio_mean"] = rand_summary["coverage_ratio_mean"]
                row["coverage_ratio_std"] = rand_summary["coverage_ratio_std"]
                row["quality_weighted_coverage_mean"] = rand_summary[
                    "quality_weighted_coverage_mean"
                ]
                row["quality_weighted_coverage_std"] = rand_summary[
                    "quality_weighted_coverage_std"
                ]
                row["traffic_weighted_coverage_mean"] = rand_summary[
                    "traffic_weighted_coverage_mean"
                ]
                row["traffic_weighted_coverage_std"] = rand_summary[
                    "traffic_weighted_coverage_std"
                ]
                row["bottleneck_coverage_ratio_mean"] = rand_summary[
                    "bottleneck_coverage_ratio_mean"
                ]
                row["bottleneck_coverage_ratio_std"] = rand_summary[
                    "bottleneck_coverage_ratio_std"
                ]
            else:
                row["coverage_ratio_mean"] = row["coverage_ratio"]
                row["coverage_ratio_std"] = 0.0
                row["quality_weighted_coverage_mean"] = row[
                    "quality_weighted_coverage"
                ]
                row["quality_weighted_coverage_std"] = 0.0
                row["traffic_weighted_coverage_mean"] = row[
                    "traffic_weighted_coverage"
                ]
                row["traffic_weighted_coverage_std"] = 0.0
                row["bottleneck_coverage_ratio_mean"] = row[
                    "bottleneck_coverage_ratio"
                ]
                row["bottleneck_coverage_ratio_std"] = 0.0
            rows.append(row)
    return pd.DataFrame(rows)


METHOD_LABELS: dict[str, str] = {
    "exhaustive_optimal": "Exhaustive Optimal",
    "greedy_cost_benefit": "Greedy Cost-Benefit",
    "high_traffic": "High-Traffic",
    "road_network_centrality": "Network Centrality",
    "uniform_spatial": "Uniform Spatial",
    "random_baseline": "Random Baseline",
}

METHOD_COLORS: dict[str, str] = {
    "exhaustive_optimal": "#1b7837",
    "greedy_cost_benefit": "#2166ac",
    "high_traffic": "#d95f02",
    "road_network_centrality": "#7570b3",
    "uniform_spatial": "#e7298a",
    "random_baseline": "#666666",
}


def plot_budget_comparison(
    comparison_df: pd.DataFrame,
    budget: float,
    output_path: Path,
) -> Path:
    """Create grouped bar chart comparing methods at a single budget."""
    df = comparison_df[comparison_df["status"] == "ok"].copy()
    labels = [METHOD_LABELS.get(m, m) for m in df["method"]]
    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 5.5))
    metrics_spec = [
        ("coverage_ratio", "Segment Coverage", "#2166ac"),
        ("quality_weighted_coverage", "Quality-Weighted Traffic Cov.", "#1b7837"),
        ("bottleneck_coverage_ratio", "Bottleneck Coverage", "#d95f02"),
        ("budget_utilization", "Budget Utilization", "#7570b3"),
    ]

    for idx, (col, label, color) in enumerate(metrics_spec):
        offset = (idx - 1.5) * width
        vals = df[col].to_numpy(dtype=float) * 100.0
        bars = ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.9)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(
        f"Camera Placement Comparison at Budget ${budget:,.0f} (Simulated Corridor)"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_budget_sweep(sweep_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot cost-vs-coverage curves across the budget sweep for all methods."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True)
    panels = [
        (
            axes[0],
            "quality_weighted_coverage_mean",
            "quality_weighted_coverage_std",
            "Quality-Weighted Traffic Coverage (%)",
            "Budget vs. Quality-Weighted Traffic Coverage",
        ),
        (
            axes[1],
            "coverage_ratio_mean",
            "coverage_ratio_std",
            "Road-Segment Coverage (%)",
            "Budget vs. Road-Segment Coverage",
        ),
    ]

    method_order = [
        "exhaustive_optimal",
        "greedy_cost_benefit",
        "high_traffic",
        "road_network_centrality",
        "uniform_spatial",
        "random_baseline",
    ]

    for ax, mean_col, std_col, ylabel, title in panels:
        for method in method_order:
            sub = sweep_df[
                (sweep_df["method"] == method) & (sweep_df["status"] == "ok")
            ].sort_values("budget")
            if sub.empty:
                continue
            budgets_k = sub["budget"].to_numpy(dtype=float) / 1000.0
            means = sub[mean_col].to_numpy(dtype=float) * 100.0
            stds = sub[std_col].to_numpy(dtype=float) * 100.0
            color = METHOD_COLORS.get(method, "#333333")
            linestyle = "--" if method == "exhaustive_optimal" else "-"
            marker = "s" if method == "greedy_cost_benefit" else "o"
            ax.plot(
                budgets_k,
                means,
                label=METHOD_LABELS.get(method, method),
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=4,
                linewidth=2.0 if method in {"exhaustive_optimal", "greedy_cost_benefit"} else 1.4,
            )
            if method == "random_baseline" and np.any(stds > 0):
                ax.fill_between(
                    budgets_k,
                    np.clip(means - stds, 0, 100),
                    np.clip(means + stds, 0, 100),
                    color=color,
                    alpha=0.15,
                )

        ax.set_xlabel("Budget ($ thousands)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, 106)
        ax.grid(True, alpha=0.3)

    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.suptitle(
        "Cost-vs-Coverage Trade-Off Across Placement Strategies (Simulated Network)",
        fontsize=12,
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_placement_map(
    network: CameraNetwork,
    greedy_result: PlacementResult,
    optimal_result: PlacementResult,
    output_path: Path,
) -> Path:
    """Visualize simulated corridor segments and selected camera sites."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True, sharey=True)
    panels = [
        (axes[0], greedy_result, "Greedy Cost-Benefit"),
        (axes[1], optimal_result, "Exhaustive Optimal"),
    ]

    for ax, res, title in panels:
        selected = set(res.selected_sites)
        covered_segs = set(res.metrics["covered_segments"])

        for seg_id, seg in network.segments.items():
            x_vals = [seg.start_xy[0], seg.end_xy[0]]
            y_vals = [seg.start_xy[1], seg.end_xy[1]]
            is_cov = seg_id in covered_segs
            color = "#2ca25f" if is_cov else "#bdbdbd"
            lw = 3.2 if seg.is_bottleneck else 2.0
            ax.plot(x_vals, y_vals, color=color, linewidth=lw, alpha=0.85, zorder=1)

        for sid, site in network.sites.items():
            is_sel = sid in selected
            ax.scatter(
                site.x,
                site.y,
                s=130 if is_sel else 55,
                c="#2166ac" if is_sel else "#ffffff",
                edgecolors="#08306b" if is_sel else "#636363",
                linewidths=1.8 if is_sel else 1.1,
                zorder=3,
            )
            ax.annotate(
                sid,
                (site.x, site.y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                fontweight="bold" if is_sel else "normal",
                color="#08306b" if is_sel else "#525252",
            )

        m = res.metrics
        ax.set_title(
            f"{title}\n"
            f"Cameras: {m['num_cameras']} | Cost: ${m['total_cost']:,.0f} | "
            f"Seg Cov: {m['coverage_ratio'] * 100:.1f}% | "
            f"Qual-Traffic Cov: {m['quality_weighted_coverage'] * 100:.1f}%",
            fontsize=9.5,
        )
        ax.set_xlabel("Corridor X (simulated meters)")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Corridor Y (simulated meters)")
    fig.suptitle(
        f"Selected Camera Locations at ${greedy_result.metrics['budget']:,.0f} Budget "
        "(Simulated Topology: Green=Covered Segment, Blue=Selected Camera)",
        fontsize=11,
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_phase2_experiments(
    network: CameraNetwork,
    budget: float | None = None,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    sweep_budgets: Iterable[float] = DEFAULT_SWEEP_BUDGETS,
    num_random_trials: int = DEFAULT_RANDOM_TRIALS,
    random_seed: int = DEFAULT_RANDOM_SEED,
    exhaustive_max_sites: int = DEFAULT_EXHAUSTIVE_MAX_SITES,
) -> dict[str, Any]:
    """Run $18k comparison, multi-seed random evaluation, budget sweep, and plots."""
    active_budget = _resolve_budget(network, budget)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    results = run_all_methods(
        network,
        budget=active_budget,
        random_seed=random_seed,
        exhaustive_max_sites=exhaustive_max_sites,
    )
    rand_stats, rand_trials_df = random_baseline_summary(
        network,
        budget=active_budget,
        num_trials=num_random_trials,
        base_seed=random_seed,
    )

    comparison_df = pd.DataFrame([r.to_summary_row() for r in results])
    comparison_csv = out_path / "camera_placement_comparison_18000.csv"
    comparison_df.to_csv(comparison_csv, index=False)

    random_trials_csv = out_path / "camera_placement_random_trials_18000.csv"
    rand_trials_df.to_csv(random_trials_csv, index=False)

    sweep_df = run_budget_sweep(
        network,
        budgets=sweep_budgets,
        num_random_trials=num_random_trials,
        base_seed=random_seed,
        exhaustive_max_sites=exhaustive_max_sites,
    )
    sweep_csv = out_path / "camera_placement_budget_sweep.csv"
    sweep_df.to_csv(sweep_csv, index=False)

    comparison_png = plot_budget_comparison(
        comparison_df,
        active_budget,
        out_path / "camera_placement_comparison.png",
    )
    sweep_png = plot_budget_sweep(
        sweep_df,
        out_path / "camera_placement_budget_sweep.png",
    )

    result_by_method = {r.method: r for r in results}
    map_png = plot_placement_map(
        network,
        result_by_method["greedy_cost_benefit"],
        result_by_method["exhaustive_optimal"],
        out_path / "camera_placement_map_18000.png",
    )

    summary_payload = {
        "network_name": network.name,
        "is_simulated": network.is_simulated,
        "disclaimer": (
            "All metrics evaluate coverage and simulated traffic weights on a "
            "synthetic corridor. They do not measure real-world traffic or "
            "forecasting model accuracy."
        ),
        "default_budget": active_budget,
        "random_baseline_trials": num_random_trials,
        "random_baseline_stats": rand_stats,
        "results_at_budget": [r.to_summary_row() for r in results],
        "artifacts": {
            "comparison_csv": str(comparison_csv),
            "random_trials_csv": str(random_trials_csv),
            "budget_sweep_csv": str(sweep_csv),
            "comparison_png": str(comparison_png),
            "budget_sweep_png": str(sweep_png),
            "placement_map_png": str(map_png),
        },
    }
    summary_json = out_path / "camera_placement_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return {
        "comparison_df": comparison_df,
        "sweep_df": sweep_df,
        "random_stats": rand_stats,
        "artifacts": {**summary_payload["artifacts"], "summary_json": str(summary_json)},
    }


def main() -> None:
    """CLI entrypoint for Phase 2 camera placement optimization."""
    parser = argparse.ArgumentParser(
        description="Run Phase 2 cost-aware camera placement optimization."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional camera network JSON path (defaults to simulated config).",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=None,
        help="Override target budget (defaults to network.default_budget).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV, JSON, and PNG outputs.",
    )
    parser.add_argument(
        "--random-trials",
        type=int,
        default=DEFAULT_RANDOM_TRIALS,
        help="Number of seeded trials for random baseline statistics.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Base random seed.",
    )
    args = parser.parse_args()

    network = load_camera_network(args.config)
    outputs = run_phase2_experiments(
        network,
        budget=args.budget,
        output_dir=args.output_dir,
        num_random_trials=args.random_trials,
        random_seed=args.seed,
    )

    active_budget = _resolve_budget(network, args.budget)
    df = outputs["comparison_df"]
    cols = [
        "method",
        "num_cameras",
        "total_cost",
        "coverage_ratio",
        "traffic_weighted_coverage",
        "quality_weighted_coverage",
        "bottleneck_coverage_ratio",
        "selected_sites",
    ]
    print("=" * 72)
    print(f"Phase 2 Camera Placement Optimization (Budget: ${active_budget:,.2f})")
    print(f"Simulated Network: {network.is_simulated}")
    print("-" * 72)
    print(df[cols].to_string(index=False))
    print("-" * 72)
    rs = outputs["random_stats"]
    print(
        f"Random Baseline ({args.random_trials} seeds): "
        f"SegCov={rs['coverage_ratio_mean']:.3f}+/-{rs['coverage_ratio_std']:.3f}, "
        f"QualTrafficCov={rs['quality_weighted_coverage_mean']:.3f}+/-"
        f"{rs['quality_weighted_coverage_std']:.3f}"
    )
    print("Generated artifacts:")
    for key, val in outputs["artifacts"].items():
        print(f"  - {key}: {val}")
    print("=" * 72)


if __name__ == "__main__":
    main()
