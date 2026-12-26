"""Integration tests for Member 3 camera placement/robustness + Member 2 FrozenStack."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camera_network import build_default_simulated_network  # noqa: E402
from integrate_member2_forecasting import (  # noqa: E402
    DEFAULT_MEMBER2_REPO,
    PROXY_MAPPING_DISCLAIMER,
    build_integration_scenarios,
    build_segment_to_sensor_proxy_map,
    camera_subset_to_sensor_mask,
    run_member2_integration,
    select_validation_window_indices,
)
from optimize_camera_placement import exhaustive_optimal_selection  # noqa: E402


class TestMember2Integration(unittest.TestCase):
    """Verify proxy mapping, mask translation, and live FrozenStack validation runs."""

    def setUp(self) -> None:
        self.network = build_default_simulated_network()
        self.placement = exhaustive_optimal_selection(self.network, budget=18000.0)

    def test_proxy_mapping_is_deterministic_disjoint_and_complete(self) -> None:
        fake_ids = np.array([f"S_{i:03d}" for i in range(207)], dtype=str)
        seg_map_1, df_1 = build_segment_to_sensor_proxy_map(self.network.segment_ids, fake_ids)
        seg_map_2, df_2 = build_segment_to_sensor_proxy_map(self.network.segment_ids, fake_ids)

        self.assertEqual(seg_map_1, seg_map_2)
        self.assertTrue(df_1.equals(df_2))
        self.assertEqual(len(df_1), 207)
        self.assertEqual(df_1["sensor_index"].nunique(), 207)
        self.assertEqual(df_1["sensor_id"].tolist(), fake_ids.tolist())
        self.assertTrue(df_1["is_proxy_mapping"].all())

    def test_camera_subset_to_sensor_mask_and_scenarios(self) -> None:
        fake_ids = np.array([f"S_{i:03d}" for i in range(207)], dtype=str)
        seg_map, _ = build_segment_to_sensor_proxy_map(self.network.segment_ids, fake_ids)
        scenarios = build_integration_scenarios(self.network, self.placement, seg_map, 207)

        names = [sc.scenario_name for sc in scenarios]
        self.assertIn("full_sensors_baseline", names)
        self.assertIn("optimized_selection", names)
        self.assertIn("all_selected_cameras_offline", names)
        for cam_id in self.placement.selected_sites:
            self.assertIn(f"single_outage_{cam_id}", names)

        by_name = {sc.scenario_name: sc for sc in scenarios}
        self.assertEqual(int(by_name["full_sensors_baseline"].sensor_availability.sum()), 207)
        self.assertEqual(int(by_name["all_selected_cameras_offline"].sensor_availability.sum()), 0)

        opt_enabled = int(by_name["optimized_selection"].sensor_availability.sum())
        self.assertGreater(opt_enabled, 0)
        self.assertLess(opt_enabled, 207)

        # Single camera outage strictly reduces enabled proxy sensors
        for cam_id in self.placement.selected_sites:
            outage_enabled = int(by_name[f"single_outage_{cam_id}"].sensor_availability.sum())
            self.assertLess(outage_enabled, opt_enabled)

        # Empty active set -> all False mask
        zero_mask, _ = camera_subset_to_sensor_mask(self.network, [], seg_map, 207)
        self.assertFalse(zero_mask.any())

    def test_window_index_selection_includes_demo_and_is_sorted(self) -> None:
        indices = select_validation_window_indices(3411, num_windows=10, required_index=2500)
        self.assertEqual(len(indices), 10)
        self.assertIn(2500, indices)
        self.assertEqual(indices, sorted(set(indices)))

    def test_live_frozen_stack_validation_integration(self) -> None:
        if not DEFAULT_MEMBER2_REPO.exists():
            self.skipTest(f"Member 2 repository unavailable at {DEFAULT_MEMBER2_REPO}")

        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_member2_integration(
                network=self.network,
                budget=18000.0,
                member2_repo=DEFAULT_MEMBER2_REPO,
                output_dir=tmpdir,
                num_windows=4,
            )
            summary = res["summary"]
            self.assertEqual(summary["split_used"], "validation")
            self.assertEqual(summary["total_validation_windows"], 3411)
            self.assertEqual(summary["total_validation_steps"], 3428)
            self.assertTrue(summary["is_proxy_mapping"])
            self.assertIn("SOFTWARE INTEGRATION PROXY ONLY", PROXY_MAPPING_DISCLAIMER)

            df = res["results_df"]
            self.assertEqual(len(df), 7)  # full + opt + 4 single outages + all_offline
            by_name = df.set_index("scenario_name")

            self.assertEqual(int(by_name.loc["full_sensors_baseline", "enabled_sensors"]), 207)
            self.assertEqual(int(by_name.loc["full_sensors_baseline", "fallback_windows"]), 0)
            self.assertEqual(int(by_name.loc["all_selected_cameras_offline", "enabled_sensors"]), 0)
            self.assertEqual(int(by_name.loc["all_selected_cameras_offline", "fallback_windows"]), 4)
            self.assertEqual(float(by_name.loc["all_selected_cameras_offline", "probability_valid_pct"]), 0.0)
            self.assertEqual(float(by_name.loc["all_selected_cameras_offline", "warning_valid_pct"]), 0.0)
            self.assertTrue(np.isfinite(df["mae_mph"]).all())
            self.assertTrue(np.isfinite(df["rmse_mph"]).all())

            for artifact in res["artifacts"].values():
                p = Path(artifact)
                self.assertTrue(p.exists(), msg=f"Missing integration artifact: {p}")
                self.assertGreater(p.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
