"""Unit tests for Phase 3 camera failure simulation & masking utility."""

from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camera_network import build_default_simulated_network  # noqa: E402
from camera_failure_simulation import (  # noqa: E402
    CameraDropoutMasker,
    build_standard_failure_suite,
    evaluate_coverage_degradation,
    rank_deployed_cameras_by_importance,
    simulate_all_cameras_unavailable,
    simulate_intermittent_outages,
    simulate_most_important_camera_failure,
    simulate_multiple_camera_failure,
    simulate_random_dropout,
    simulate_single_camera_failure,
)


class TestCameraFailureSimulation(unittest.TestCase):
    """Verify all six failure modes, degradation metrics, and CameraDropoutMasker."""

    def setUp(self) -> None:
        self.network = build_default_simulated_network()
        self.deployed = ["CAM_01", "CAM_03", "CAM_08", "CAM_12"]

    def test_single_and_multiple_camera_failures(self) -> None:
        single = simulate_single_camera_failure(
            self.network, self.deployed, failed_site="CAM_01", num_steps=40
        )
        self.assertEqual(single.num_steps, 40)
        self.assertEqual(single.num_cameras, 4)
        self.assertAlmostEqual(single.realized_missing_rate, 0.25, places=4)
        self.assertFalse(np.any(single.availability_mask[:, 0]))
        self.assertTrue(np.all(single.availability_mask[:, 1:]))

        multi = simulate_multiple_camera_failure(
            self.network, self.deployed, num_failed=2, num_steps=40
        )
        self.assertAlmostEqual(multi.realized_missing_rate, 0.50, places=4)

    def test_random_dropout_rates_and_intermittent_outages(self) -> None:
        for rate in (0.10, 0.20, 0.30, 0.50):
            sc = simulate_random_dropout(
                self.network, self.deployed, dropout_rate=rate, num_steps=500, seed=42
            )
            self.assertAlmostEqual(sc.realized_missing_rate, rate, delta=0.05)

        inter = simulate_intermittent_outages(
            self.network,
            self.deployed,
            outage_prob=0.10,
            burst_length=6,
            num_steps=100,
            seed=42,
        )
        self.assertGreater(inter.realized_missing_rate, 0.0)
        self.assertLess(inter.realized_missing_rate, 1.0)

    def test_most_important_and_all_unavailable(self) -> None:
        rankings = rank_deployed_cameras_by_importance(self.network, self.deployed)
        top_cam = rankings[0]["site_id"]
        self.assertIn(top_cam, {"CAM_03", "CAM_08"})

        sc_top = simulate_most_important_camera_failure(
            self.network, self.deployed, num_steps=20
        )
        self.assertEqual(sc_top.metadata["failed_sites"], [top_cam])

        sc_all = simulate_all_cameras_unavailable(
            self.network, self.deployed, num_steps=20
        )
        self.assertEqual(sc_all.realized_missing_rate, 1.0)
        deg_all = evaluate_coverage_degradation(self.network, sc_all)
        self.assertEqual(deg_all["mean_coverage_ratio"], 0.0)
        self.assertEqual(deg_all["all_offline_steps"], 20)

    def test_standard_suite_and_degradation_ordering(self) -> None:
        suite = build_standard_failure_suite(
            self.network, self.deployed, num_steps=80, seed=42
        )
        # 1 single + 1 most_important + 1 multi + 4 dropout rates + 1 intermittent + 1 all_off
        self.assertEqual(len(suite), 9)
        rows = [evaluate_coverage_degradation(self.network, sc) for sc in suite]
        by_name = {r["scenario_name"]: r for r in rows}

        self.assertGreater(
            by_name["random_dropout_10pct"]["mean_coverage_ratio"],
            by_name["random_dropout_50pct"]["mean_coverage_ratio"],
        )
        self.assertEqual(by_name["all_cameras_unavailable"]["coverage_retained_pct"], 0.0)

    def test_camera_dropout_masker_shapes_and_eval_mode(self) -> None:
        masker = CameraDropoutMasker(
            dropout_probs=(0.30,),
            burst_prob=0.5,
            burst_length=3,
            fill_value=-1.0,
            append_mask_indicator=True,
            seed=7,
        )
        self.assertIn("PENDING_MEMBER2_INTERFACE", masker.forecasting_integration_status)

        x_3d = np.ones((8, 20, 4), dtype=float)
        res_train = masker.apply(x_3d, training=True)
        self.assertEqual(res_train.masked_features.shape, (8, 20, 4))
        self.assertEqual(res_train.availability_mask.shape, (8, 20, 4))
        self.assertEqual(res_train.features_with_mask.shape, (8, 20, 4, 2))
        self.assertGreater(res_train.effective_dropout_rate, 0.0)
        self.assertTrue(
            np.all(res_train.masked_features[~res_train.availability_mask] == -1.0)
        )

        # Eval mode with training=False keeps all cameras online unless mask passed
        res_eval = masker.apply(x_3d, training=False)
        self.assertEqual(res_eval.effective_dropout_rate, 0.0)
        self.assertTrue(np.allclose(res_eval.masked_features, x_3d))

        # 2D DataFrame / array support
        x_2d = np.ones((15, 4), dtype=float) * 5.0
        explicit_mask = np.ones((15, 4), dtype=bool)
        explicit_mask[5:10, 2] = False
        res_2d = masker.apply(x_2d, availability_mask=explicit_mask)
        self.assertEqual(res_2d.masked_features.shape, (15, 4))
        self.assertEqual(res_2d.features_with_mask.shape, (15, 4, 2))
        self.assertTrue(np.all(res_2d.masked_features[5:10, 2] == -1.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
