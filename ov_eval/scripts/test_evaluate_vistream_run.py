#!/usr/bin/env python3

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).with_name("evaluate_vistream_run.py")
SPEC = importlib.util.spec_from_file_location("evaluate_vistream_run", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class MetricParsingTest(unittest.TestCase):
    def test_tracking_summary_keeps_only_ate_rmse_and_coverage(self):
        output = """
Coverage  : odom_n=42  est_span=12.5s  gt_span=20.0s  overlap=12.0s  bag_covered=60.0%
ATE       : rmse_ori = 1.25 | rmse_pos = 0.15
ATE       : mean_ori = 1.00 | mean_pos = 0.10
RPE       : seg 10 - median_ori = 0.50 | median_pos = 0.05 (32 samples)
"""
        metrics = MODULE.parse_tracking_summary(output)
        self.assertEqual(
            metrics, {"ate_rmse_m": 0.15, "ate_rmse_deg": 1.25, "pose_count": 42, "covered_percent": 60.0}
        )

    def test_default_alignment_is_se3(self):
        arguments = MODULE.make_parser().parse_args(["oxford", "--run-dir", "/tmp/run"])
        self.assertEqual(arguments.alignments, ["se3"])
        self.assertFalse(hasattr(arguments, "initialization_alignment"))

    def test_summary_names_the_paper_metric(self):
        payload = {
            "profile": "kitti360",
            "tracking": {"status": "complete", "log": "tracking.log", "metrics": {
                "se3": {"ate_rmse_m": 3.375, "ate_rmse_deg": 1.5, "pose_count": 527, "covered_percent": 98.9}}},
        }
        self.assertEqual(
            MODULE.summary_lines(payload),
            ["kitti360 ATE RMSE (se3): 3.375 m, 1.50 deg; 527 poses cover 98.9% of the ground truth"],
        )


@unittest.skipUnless(
    importlib.util.find_spec("h5py") is not None, "h5py is unavailable"
)
class CanonicalTrackingTest(unittest.TestCase):
    @staticmethod
    def write_artifact(
        path,
        timestamps,
        positions,
        evaluation_eligible=None,
    ):
        import h5py

        with h5py.File(str(path), "w") as handle:
            handle.attrs["schema_name"] = "vistream.run"
            handle.attrs["schema_version"] = 1
            tracking = handle.create_group("tracking")
            tracking.create_dataset(
                "timestamp_imu", data=np.asarray(timestamps, dtype=np.float64)
            )
            tracking.create_dataset(   # camera clock: IMU time minus a 0.035 s offset
                "timestamp_camera", data=np.asarray(timestamps, dtype=np.float64) - 0.035
            )
            tracking.create_dataset(
                "p_IinG_m", data=np.asarray(positions, dtype=np.float64)
            )
            quaternions = np.zeros((len(timestamps), 4), dtype=np.float64)
            quaternions[:, 3] = 1.0
            tracking.create_dataset("q_GtoI_xyzw", data=quaternions)
            tracking.create_dataset(
                "evaluation_eligible",
                data=(
                    np.ones(len(timestamps), dtype=np.uint8)
                    if evaluation_eligible is None
                    else np.asarray(evaluation_eligible, dtype=np.uint8)
                ),
            )

    def test_hdf5_is_the_only_tracking_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "run.vistream.h5"
            trajectory = root / "tracking.tum"
            self.write_artifact(artifact, [1.0, 2.0], [[0, 0, 0], [1, 2, 3]])

            self.assertEqual(MODULE.write_tracking_trajectory(artifact, trajectory), 2)
            text = trajectory.read_text(encoding="utf-8")
            self.assertIn("# Est Traj\n1 0 0 0 0 0 0 1", text)
            self.assertNotIn("capture.bag", text)

    def test_kitti360_is_scored_on_the_camera_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "run.vistream.h5"
            self.write_artifact(artifact, [1.0, 2.0], [[0, 0, 0], [1, 2, 3]])
            MODULE.write_tracking_trajectory(artifact, root / "camera.tum", "camera")
            np.testing.assert_allclose(np.loadtxt(str(root / "camera.tum"))[:, 0], [0.965, 1.965])
            self.assertIn("kitti360", MODULE.CAMERA_CLOCK_PROFILES)
            self.assertNotIn("tumvi", MODULE.CAMERA_CLOCK_PROFILES)
            with self.assertRaises(ValueError):
                MODULE.read_tracking_trajectory(artifact, "gps")

    def test_initialization_history_is_excluded_from_tracking_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "run.vistream.h5"
            trajectory = root / "tracking.tum"
            self.write_artifact(
                artifact,
                [1.0, 2.0, 3.0, 4.0],
                [[-1, 0, 0], [-2, 0, 0], [0, 0, 0], [1, 0, 0]],
                evaluation_eligible=[0, 0, 1, 1],
            )

            self.assertEqual(MODULE.write_tracking_trajectory(artifact, trajectory), 2)
            rows = np.loadtxt(str(trajectory))
            np.testing.assert_allclose(rows[:, 0], [3.0, 4.0])
            np.testing.assert_allclose(rows[:, 1], [0.0, 1.0])

    def test_uma_tracking_protocol_runs_from_hdf5_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "run.vistream.h5"
            evaluation = root / "evaluation"
            evaluation.mkdir()
            timestamps = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
            positions = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [5.0, 2.0, 0.0],
                    [6.0, 2.0, 0.0],
                    [6.0, 3.0, 0.0],
                ]
            )
            self.write_artifact(artifact, timestamps, positions)
            ground_truth = root / "imu0_trajectory.csv"
            rows = np.column_stack(
                (
                    timestamps * 1.0e9,
                    positions,
                    np.ones(len(timestamps)),
                    np.zeros((len(timestamps), 3)),
                )
            )
            np.savetxt(str(ground_truth), rows, delimiter=",")

            result = MODULE.evaluate_tracking(
                "uma-vi",
                artifact,
                ground_truth,
                ["se3"],
                evaluation,
                sys.executable,
                None,
            )
            self.assertEqual(result["status"], "complete")
            self.assertEqual(sorted(path.name for path in evaluation.iterdir()), ["tracking.log", "tracking.tum"])
            self.assertAlmostEqual(
                result["metrics"]["se3"]["translational_drift_m"], 0.0, places=10
            )
            self.assertEqual(set(result["metrics"]["se3"]), {"translational_drift_m", "rotational_drift_deg", "pose_count"})


if __name__ == "__main__":
    unittest.main()
