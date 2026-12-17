#!/usr/bin/env python3

import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).with_name("evaluate_uma_vi.py")
SPEC = importlib.util.spec_from_file_location("evaluate_uma_vi", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def rotation_z(degrees):
    angle = math.radians(degrees)
    return np.array(
        [[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )


class EvaluateUmaViTest(unittest.TestCase):
    def setUp(self):
        self.timestamps = np.arange(12, dtype=np.float64)
        self.positions = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.2, 0.1],
                [1.5, 1.1, -0.2],
                [0.4, 1.8, 0.5],
                [0.0, 2.5, 0.4],
                [-0.8, 3.0, 0.8],
                [-1.2, 2.0, 1.1],
                [-0.5, 1.2, 1.4],
                [0.3, 0.6, 1.0],
                [1.2, 0.4, 0.7],
                [1.8, 1.0, 0.2],
                [1.0, 1.9, -0.1],
            ]
        )

    def make_reference(self, start, end):
        start_indices = np.arange(4)
        end_indices = np.arange(8, 12)
        timestamps = np.concatenate((self.timestamps[start_indices], self.timestamps[end_indices]))
        positions = np.vstack((start.apply(self.positions[start_indices]), end.apply(self.positions[end_indices])))
        return MODULE.Trajectory(timestamps, positions)

    def test_se3_endpoint_drift_matches_composed_alignments(self):
        start = MODULE.Similarity(1.0, rotation_z(20.0), np.array([1.0, -2.0, 0.5]))
        end = MODULE.Similarity(1.0, rotation_z(-15.0), np.array([-0.5, 0.7, 1.2]))
        reference = self.make_reference(start, end)
        estimate = MODULE.Trajectory(self.timestamps, self.positions)
        result = MODULE.evaluate(reference, estimate, "se3", 0.01)
        expected = end.compose(start.inverse())
        self.assertAlmostEqual(result["translational_drift_m"], np.linalg.norm(expected.translation), places=10)
        self.assertAlmostEqual(result["rotational_drift_deg"], 35.0, places=10)
        self.assertEqual(result["start_association_count"], 4)
        self.assertEqual(result["end_association_count"], 4)

    def test_sim3_reports_metric_scales_and_scale_drift(self):
        start = MODULE.Similarity(2.0, rotation_z(5.0), np.array([0.5, -0.2, 0.1]))
        end = MODULE.Similarity(3.0, rotation_z(10.0), np.array([-0.3, 0.4, 0.8]))
        result = MODULE.evaluate(
            self.make_reference(start, end), MODULE.Trajectory(self.timestamps, self.positions), "sim3", 0.01
        )
        self.assertAlmostEqual(result["start_scale_gt_per_estimate"], 2.0, places=10)
        self.assertAlmostEqual(result["end_scale_gt_per_estimate"], 3.0, places=10)
        self.assertAlmostEqual(result["scale_drift_end_over_start"], 1.5, places=10)

    def test_parser_defaults_to_official_association_tolerance(self):
        arguments = MODULE.make_parser().parse_args(["reference.csv", "estimate.txt"])
        self.assertEqual(arguments.max_difference, 0.02)
        self.assertEqual(arguments.trajectory_time_offset, 0.0)

    def test_evaluate_defaults_to_official_association_tolerance(self):
        identity = MODULE.Similarity(1.0, np.eye(3), np.zeros(3))
        result = MODULE.evaluate(
            self.make_reference(identity, identity), MODULE.Trajectory(self.timestamps, self.positions), "se3"
        )
        self.assertEqual(result["association_tolerance_seconds"], 0.02)

    def test_trajectory_time_offset_is_added_before_association(self):
        identity = MODULE.Similarity(1.0, np.eye(3), np.zeros(3))
        reference = self.make_reference(identity, identity)
        estimate = MODULE.Trajectory(self.timestamps - 0.005, self.positions)
        with self.assertRaisesRegex(ValueError, "insufficient endpoint associations"):
            MODULE.evaluate(reference, estimate, "se3", 0.002)
        result = MODULE.evaluate(reference, estimate, "se3", 0.002, trajectory_time_offset=0.005)
        self.assertEqual(result["start_association_count"], 4)
        self.assertEqual(result["end_association_count"], 4)
        self.assertEqual(result["trajectory_time_offset_seconds"], 0.005)

    def test_time_offset_alias_uses_seconds(self):
        arguments = MODULE.make_parser().parse_args(
            ["reference.csv", "estimate.txt", "--time-offset", "-0.00534915928352496"]
        )
        self.assertEqual(arguments.trajectory_time_offset, -0.00534915928352496)

    def test_rejects_nonfinite_trajectory_time_offset(self):
        identity = MODULE.Similarity(1.0, np.eye(3), np.zeros(3))
        with self.assertRaisesRegex(ValueError, "trajectory time offset must be finite"):
            MODULE.evaluate(
                self.make_reference(identity, identity),
                MODULE.Trajectory(self.timestamps, self.positions),
                "se3",
                0.002,
                trajectory_time_offset=math.nan,
            )

    def test_split_uses_the_largest_ground_truth_gap(self):
        identity = MODULE.Similarity(1.0, np.eye(3), np.zeros(3))
        start, end, gap = MODULE.split_reference(self.make_reference(identity, identity))
        self.assertEqual(len(start.timestamps), 4)
        self.assertEqual(len(end.timestamps), 4)
        self.assertEqual(gap, 5.0)

    def test_loads_only_openvins_estimate_section(self):
        contents = """# timestamp(s) tx ty tz qx qy qz qw
# Est Traj
1.0 0.0 1.0 2.0 0.0 0.0 0.0 1.0
2.0 3.0 4.0 5.0 0.0 0.0 0.0 1.0
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "estimate.txt"
            path.write_text(contents, encoding="utf-8")
            trajectory = MODULE.load_trajectory(path)
        np.testing.assert_array_equal(trajectory.timestamps, np.array([1.0, 2.0]))
        np.testing.assert_array_equal(trajectory.positions, np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]))

    def test_loads_upstream_vins_csv_with_trailing_commas(self):
        contents = """# timestamp [ns],tx,ty,tz,qw,qx,qy,qz
1000000000,0.0,1.0,2.0,1.0,0.0,0.0,0.0,
2000000000,3.0,4.0,5.0,1.0,0.0,0.0,0.0,
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vins_result_no_loop.csv"
            path.write_text(contents, encoding="utf-8")
            trajectory = MODULE.load_trajectory(path)
        np.testing.assert_array_equal(trajectory.timestamps, np.array([1.0, 2.0]))
        np.testing.assert_array_equal(trajectory.positions, np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]))


if __name__ == "__main__":
    unittest.main()
