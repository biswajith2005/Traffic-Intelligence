"""Unit tests for Phase 1 configurable camera network (src/camera_network.py)."""

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camera_network import (  # noqa: E402
    CameraNetwork,
    CandidateCameraSite,
    RoadSegment,
    build_default_simulated_network,
    load_camera_network,
)


class TestCameraNetworkPhase1(unittest.TestCase):
    """Verify Phase 1 camera network schema, validation, serialization, and coverage."""

    def setUp(self) -> None:
        self.network = build_default_simulated_network()

    def test_default_simulated_network_structure(self) -> None:
        self.assertTrue(self.network.is_simulated)
        self.assertEqual(len(self.network.segments), 14)
        self.assertEqual(len(self.network.sites), 12)
        self.assertEqual(len(self.network.edges), 17)
        self.assertGreater(len(self.network.simulation_assumptions), 0)

        full_eval = self.network.evaluate_selection(self.network.site_ids)
        self.assertEqual(full_eval["coverage_ratio"], 1.0)
        self.assertFalse(full_eval["within_budget"])
        self.assertGreater(full_eval["total_cost"], self.network.default_budget)

    def test_coverage_matrices_shape_and_bounds(self) -> None:
        qual = self.network.coverage_matrix(binary=False)
        binary = self.network.coverage_matrix(binary=True)

        self.assertEqual(qual.shape, (12, 14))
        self.assertEqual(binary.shape, (12, 14))
        self.assertTrue(((qual >= 0.0) & (qual <= 1.0)).all().all())
        self.assertTrue(set(binary.to_numpy().ravel().tolist()).issubset({0, 1}))

        # Verify threshold consistency
        self.assertEqual(int(binary.loc["CAM_03", "SEG_02"]), 1)
        self.assertEqual(int(binary.loc["CAM_01", "SEG_14"]), 0)

    def test_graphs_and_selection_evaluation(self) -> None:
        road_graph = self.network.to_road_graph()
        site_graph = self.network.to_site_graph()

        self.assertEqual(road_graph.number_of_nodes(), 14)
        self.assertEqual(road_graph.number_of_edges(), 17)
        self.assertEqual(site_graph.number_of_nodes(), 12)
        self.assertGreater(site_graph.number_of_edges(), 0)

        subset_eval = self.network.evaluate_selection(["CAM_03", "CAM_08", "CAM_12"])
        self.assertEqual(subset_eval["num_cameras"], 3)
        self.assertTrue(subset_eval["within_budget"])
        self.assertGreater(subset_eval["coverage_ratio"], 0.5)
        self.assertEqual(subset_eval["bottleneck_coverage_ratio"], 1.0)

    def test_json_roundtrip_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            json_path = tmp_path / "net.json"
            self.network.to_json(json_path)

            reloaded = load_camera_network(json_path)
            self.assertEqual(reloaded.name, self.network.name)
            self.assertEqual(len(reloaded.sites), len(self.network.sites))
            self.assertEqual(len(reloaded.segments), len(self.network.segments))
            self.assertTrue(
                reloaded.coverage_matrix().equals(self.network.coverage_matrix())
            )

            exported = reloaded.export_summary_tables(tmp_path / "out")
            for path in exported.values():
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 0)

    def test_validation_rejects_invalid_references_and_scores(self) -> None:
        seg = RoadSegment("S1", "Seg 1", 100.0, 2, "arterial", 0.5)
        bad_site = CandidateCameraSite(
            "C1", "Cam 1", 0.0, 0.0, "standard_fixed", 1000.0, 100.0, 100.0,
            {"UNKNOWN_SEG": 0.9},
        )
        with self.assertRaises(ValueError):
            CameraNetwork("BadNet", {"S1": seg}, [], {"C1": bad_site}, 2000.0)

        bad_score_site = CandidateCameraSite(
            "C1", "Cam 1", 0.0, 0.0, "standard_fixed", 1000.0, 100.0, 100.0,
            {"S1": 1.5},
        )
        with self.assertRaises(ValueError):
            CameraNetwork("BadScore", {"S1": seg}, [], {"C1": bad_score_site}, 2000.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
