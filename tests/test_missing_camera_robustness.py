"""Unit tests for Phase 3 missing-camera recovery, fallback, and runner."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camera_network import build_default_simulated_network  # noqa: E402
from camera_failure_simulation import (  # noqa: E402
    simulate_all_cameras_unavailable,
    simulate_random_dropout,
    simulate_single_camera_failure,
)
from missing_camera_robustness import (  # noqa: E402
    evaluate_congestion_classification,
    evaluate_reconstruction_metrics,
    generate_simulated_corridor_observations,
    recover_missing_camera_features,
    resolve_all_cameras_unavailable,
)
from run_member3_phase3 import run_phase3_experiments  # noqa: E402


class TestMissingCameraRobustnessPhase3(unittest.TestCase):
    """Verify recovery strategies, empirical correlation gating, and fallbacks."""

    def setUp(self) -> None:
        self.network = build_default_simulated_network()
        self.deployed = ["CAM_11", "CAM_02", "CAM_10", "CAM_05", "CAM_01"]
        self.sim_df, self.sim_meta = generate_simulated_corridor_observations(
            self.network, self.deployed, num_steps=160, seed=42
        )
        self.cal_df = self.sim_df.iloc[:80].copy()
        self.eval_df = self.sim_df.iloc[80:].copy()

    def test_simulated_corridor_observations_marked_and_bounded(self) -> None:
        self.assertTrue(self.sim_meta["is_simulated"])
        self.assertEqual(self.sim_df.shape, (160, 5))
        self.assertTrue(((self.sim_df >= 0.0) & (self.sim_df <= 100.0)).all().all())

    def test_recovery_strategies_beat_unresolved_and_respect_causality(self) -> None:
        sc = simulate_random_dropout(
            self.network, self.deployed, dropout_rate=0.30, num_steps=80, seed=42
        )
        no_rec = recover_missing_camera_features(
            self.network, self.cal_df, self.eval_df, sc, method="no_recovery"
        )
        no_rec_m = evaluate_reconstruction_metrics(self.eval_df, no_rec, sc)
        self.assertEqual(no_rec_m["resolved_missing_entries"], 0)
        self.assertTrue(np.isnan(no_rec_m["mae"]))

        for method in ("temporal_fallback", "spatial_neighbor", "spatiotemporal_hybrid"):
            rec = recover_missing_camera_features(
                self.network, self.cal_df, self.eval_df, sc, method=method
            )
            m = evaluate_reconstruction_metrics(self.eval_df, rec, sc)
            self.assertGreater(m["resolved_rate_pct"], 80.0)
            self.assertLess(m["mae"], 10.0)
            self.assertLess(m["rmse"], 15.0)

    def test_spatial_neighbor_refuses_uncorrelated_fabrication(self) -> None:
        # Construct uncorrelated random data where no neighbor passes |r| >= 0.85
        rng = np.random.default_rng(99)
        uncorr_cal = pd.DataFrame(
            rng.uniform(0.0, 50.0, size=(60, 5)), columns=self.deployed
        )
        uncorr_eval = pd.DataFrame(
            rng.uniform(0.0, 50.0, size=(30, 5)), columns=self.deployed
        )
        sc = simulate_single_camera_failure(
            self.network, self.deployed, failed_site="CAM_11", num_steps=30
        )
        rec = recover_missing_camera_features(
            self.network,
            uncorr_cal,
            uncorr_eval,
            sc,
            method="spatial_neighbor",
            min_correlation=0.85,
        )
        m = evaluate_reconstruction_metrics(uncorr_eval, rec, sc)
        self.assertEqual(rec.validated_neighbors["CAM_11"], [])
        self.assertEqual(m["resolved_missing_entries"], 0)
        self.assertTrue(np.isnan(m["mae"]))

    def test_all_cameras_unavailable_fallback_behavior(self) -> None:
        sc_all = simulate_all_cameras_unavailable(
            self.network, self.deployed, num_steps=20
        )
        # Default mode: explicit unavailable, never fabricates
        fb_explicit = resolve_all_cameras_unavailable(
            self.deployed, fallback_mode="explicit_unavailable"
        )
        self.assertEqual(fb_explicit.status, "UNAVAILABLE_ALL_CAMERAS_OFFLINE")
        self.assertIsNone(fb_explicit.values)
        self.assertFalse(fb_explicit.is_fallback)

        rec_explicit = recover_missing_camera_features(
            self.network,
            self.cal_df,
            self.eval_df.iloc[:20],
            sc_all,
            method="spatiotemporal_hybrid",
            all_offline_fallback="explicit_unavailable",
        )
        self.assertEqual(rec_explicit.all_offline_status, "UNAVAILABLE_ALL_CAMERAS_OFFLINE")
        self.assertTrue(rec_explicit.reconstructed_df.isna().all().all())

        # Historical-average mode without data fails safely
        fb_missing_hist = resolve_all_cameras_unavailable(
            self.deployed, fallback_mode="historical_average", historical_averages=None
        )
        self.assertEqual(fb_missing_hist.status, "UNAVAILABLE_NO_HISTORICAL_DATA")
        self.assertIsNone(fb_missing_hist.values)

        # Historical-average mode with compatible calibration averages
        rec_hist = recover_missing_camera_features(
            self.network,
            self.cal_df,
            self.eval_df.iloc[:20],
            sc_all,
            method="spatiotemporal_hybrid",
            all_offline_fallback="historical_average",
        )
        self.assertEqual(rec_hist.all_offline_status, "FALLBACK_HISTORICAL_AVERAGE")
        self.assertFalse(rec_hist.reconstructed_df.isna().any().any())

    def test_congestion_classification_gating(self) -> None:
        # Without labels -> explicitly not evaluated
        res_skip = evaluate_congestion_classification(self.eval_df)
        self.assertEqual(
            res_skip["classification_status"], "NOT_EVALUATED_NO_GROUND_TRUTH"
        )
        self.assertIsNone(res_skip["accuracy"])
        self.assertIsNone(res_skip["macro_f1"])

        # With compatible thresholds and ground-truth labels -> evaluates cleanly
        cal_mean = self.cal_df.mean(axis=1).rolling(10, min_periods=1).mean()
        low_t = float(cal_mean.quantile(0.3333))
        high_t = float(cal_mean.quantile(0.6667))
        eval_smooth = self.eval_df.mean(axis=1).rolling(10, min_periods=1).mean()
        gt_labels = eval_smooth.apply(
            lambda v: "Low" if v <= low_t else ("Medium" if v <= high_t else "High")
        )
        res_ok = evaluate_congestion_classification(
            self.eval_df,
            ground_truth_labels=gt_labels,
            low_threshold=low_t,
            high_threshold=high_t,
            rolling_window=10,
        )
        self.assertEqual(
            res_ok["classification_status"], "EVALUATED_WITH_PROVIDED_LABELS"
        )
        self.assertEqual(res_ok["accuracy"], 1.0)
        self.assertEqual(res_ok["macro_f1"], 1.0)

    def test_end_to_end_phase3_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = run_phase3_experiments(
                self.network,
                budget=18000.0,
                output_dir=tmpdir,
                num_steps=120,
                seed=42,
            )
            for path_str in out["artifacts"].values():
                p = Path(path_str)
                self.assertTrue(p.exists(), msg=f"Missing Phase 3 artifact: {p}")
                self.assertGreater(p.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
