"""Unit tests for Phase 2 camera placement optimization (src/optimize_camera_placement.py)."""

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camera_network import build_default_simulated_network  # noqa: E402
from optimize_camera_placement import (  # noqa: E402
    centrality_selection,
    exhaustive_optimal_selection,
    greedy_cost_benefit_selection,
    high_traffic_selection,
    random_baseline_summary,
    random_selection,
    run_all_methods,
    run_budget_sweep,
    run_phase2_experiments,
    uniform_spatial_selection,
)


class TestCameraPlacementPhase2(unittest.TestCase):
    """Verify placement algorithms, optimality bounds, budget sweeps, and outputs."""

    def setUp(self) -> None:
        self.network = build_default_simulated_network()

    def test_all_methods_respect_budget_and_schema(self) -> None:
        results = run_all_methods(self.network, budget=18000.0, random_seed=42)
        self.assertEqual(len(results), 6)

        required_metric_keys = {
            "installation_cost",
            "maintenance_cost",
            "total_cost",
            "coverage_ratio",
            "traffic_weighted_coverage",
            "quality_weighted_coverage",
            "bottleneck_coverage_ratio",
            "num_cameras",
            "within_budget",
        }
        for res in results:
            self.assertEqual(res.status, "ok")
            self.assertTrue(required_metric_keys.issubset(res.metrics.keys()))
            self.assertTrue(res.metrics["within_budget"])
            self.assertLessEqual(res.metrics["total_cost"], 18000.0 + 1e-9)
            self.assertGreater(res.metrics["num_cameras"], 0)
            self.assertGreater(res.metrics["coverage_ratio"], 0.0)

    def test_exhaustive_optimal_dominates_all_baselines(self) -> None:
        budget = 18000.0
        opt = exhaustive_optimal_selection(self.network, budget=budget)
        greedy = greedy_cost_benefit_selection(self.network, budget=budget)
        traffic = high_traffic_selection(self.network, budget=budget)
        centrality = centrality_selection(self.network, budget=budget)
        spatial = uniform_spatial_selection(self.network, budget=budget)
        rand = random_selection(self.network, budget=budget, seed=42)

        for other in (greedy, traffic, centrality, spatial, rand):
            self.assertGreaterEqual(
                opt.metrics["quality_weighted_coverage"],
                other.metrics["quality_weighted_coverage"] - 1e-9,
                msg=f"Exhaustive optimal fell below {other.method}",
            )

        # Greedy cost-benefit should achieve strong performance (>= 85% of optimal)
        self.assertGreaterEqual(
            greedy.metrics["quality_weighted_coverage"],
            0.85 * opt.metrics["quality_weighted_coverage"],
        )

    def test_exhaustive_skips_cleanly_when_network_exceeds_limit(self) -> None:
        res = exhaustive_optimal_selection(self.network, budget=18000.0, max_sites=8)
        self.assertEqual(res.status, "skipped_too_large")
        self.assertEqual(res.selected_sites, [])

    def test_random_reproducibility_and_multi_trial_summary(self) -> None:
        r1 = random_selection(self.network, budget=18000.0, seed=123)
        r2 = random_selection(self.network, budget=18000.0, seed=123)
        self.assertEqual(r1.selected_sites, r2.selected_sites)

        stats, trials_df = random_baseline_summary(
            self.network, budget=18000.0, num_trials=10, base_seed=100
        )
        self.assertEqual(len(trials_df), 10)
        self.assertIn("quality_weighted_coverage_mean", stats)
        self.assertIn("quality_weighted_coverage_std", stats)
        self.assertGreaterEqual(stats["quality_weighted_coverage_std"], 0.0)

    def test_budget_sweep_monotonic_optimal(self) -> None:
        budgets = [6000.0, 12000.0, 18000.0, 24000.0]
        sweep_df = run_budget_sweep(
            self.network, budgets=budgets, num_random_trials=5, base_seed=42
        )
        opt_rows = sweep_df[sweep_df["method"] == "exhaustive_optimal"].sort_values(
            "budget"
        )
        vals = opt_rows["quality_weighted_coverage"].tolist()
        self.assertEqual(len(vals), 4)
        for prev, nxt in zip(vals, vals[1:]):
            self.assertLessEqual(prev, nxt + 1e-9)

    def test_tiny_budget_handles_no_affordable_sites(self) -> None:
        results = run_all_methods(self.network, budget=500.0, random_seed=42)
        for res in results:
            self.assertEqual(res.metrics["num_cameras"], 0)
            self.assertEqual(res.metrics["total_cost"], 0.0)
            self.assertTrue(res.metrics["within_budget"])

    def test_end_to_end_phase2_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = run_phase2_experiments(
                self.network,
                budget=18000.0,
                output_dir=tmpdir,
                sweep_budgets=[6000.0, 12000.0, 18000.0, 24000.0],
                num_random_trials=5,
                random_seed=42,
            )
            for path_str in out["artifacts"].values():
                p = Path(path_str)
                self.assertTrue(p.exists(), msg=f"Missing artifact: {p}")
                self.assertGreater(p.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
