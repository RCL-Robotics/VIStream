#!/usr/bin/env python3

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).with_name("evaluate_vistream_reconstruction.py")
SPEC = importlib.util.spec_from_file_location(
    "evaluate_vistream_reconstruction", SCRIPT
)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class ReconstructionMetricsTest(unittest.TestCase):
    def test_parallel_queries_preserve_every_metric(self):
        random = np.random.default_rng(42)
        prediction = random.normal(size=(2000, 3))
        reference = random.normal(size=(1500, 3))
        serial, _, _ = MODULE.evaluate_pointclouds(
            prediction, reference, [0.05, 0.1], workers=1
        )
        parallel, _, _ = MODULE.evaluate_pointclouds(
            prediction, reference, [0.05, 0.1], workers=4
        )
        self.assertEqual(serial, parallel)

    def test_identical_clouds_have_zero_distance_and_unit_f1(self):
        points = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        metrics, _, _ = MODULE.evaluate_pointclouds(points, points, [0.01])
        self.assertEqual(metrics["accuracy_mean_m"], 0.0)
        self.assertEqual(metrics["completeness_mean_m"], 0.0)
        self.assertEqual(metrics["chamfer_l1_mean_m"], 0.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)

    def test_accuracy_and_completeness_use_the_documented_directions(self):
        prediction = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        reference = np.array([[0.0, 0.0, 0.0]])
        metrics, _, _ = MODULE.evaluate_pointclouds(prediction, reference, [1.0])
        self.assertEqual(metrics["accuracy_mean_m"], 5.0)
        self.assertEqual(metrics["completeness_mean_m"], 0.0)
        self.assertEqual(metrics["chamfer_l1_mean_m"], 2.5)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1"], 2.0 / 3.0)

    def test_f1_threshold_is_strict(self):
        prediction = np.array([[1.0, 0.0, 0.0]])
        reference = np.array([[0.0, 0.0, 0.0]])
        metrics, _, _ = MODULE.evaluate_pointclouds(
            prediction, reference, [1.0, 1.0001]
        )
        self.assertEqual(metrics["f1_by_threshold_m"]["1"], 0.0)
        self.assertEqual(metrics["f1_by_threshold_m"]["1.0001"], 1.0)

    def test_preparation_filters_crops_voxelizes_and_samples_deterministically(self):
        points = np.array(
            [
                [np.nan, 0.0, 0.0],
                [0.01, 0.01, 0.01],
                [0.02, 0.02, 0.02],
                [0.51, 0.0, 0.0],
                [0.75, 0.0, 0.0],
                [2.0, 0.0, 0.0],
            ]
        )
        config = MODULE.PointcloudPreparation(
            voxel_size_m=0.5,
            max_points=2,
            seed=7,
            crop_min_m=(-1.0, -1.0, -1.0),
            crop_max_m=(1.0, 1.0, 1.0),
        )
        first = MODULE.prepare_pointcloud(points, config)
        second = MODULE.prepare_pointcloud(points, config)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (2, 3))


class DepthMaterializationTest(unittest.TestCase):
    def test_scale_applies_to_local_depth_but_not_metric_pose_translation(self):
        depth = np.array([[2.0]], dtype=np.float32)
        intrinsics = np.eye(3)
        pose = np.eye(4)
        pose[:3, 3] = [10.0, 20.0, 30.0]
        points = MODULE.backproject_depth_frame(depth, intrinsics, pose, 3.0)
        np.testing.assert_allclose(points, [[10.0, 20.0, 36.0]])

    def test_intrinsics_and_pose_rotation_are_applied(self):
        depth = np.array([[0.0, 4.0]], dtype=np.float32)
        intrinsics = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
        pose = np.eye(4)
        pose[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        points = MODULE.backproject_depth_frame(depth, intrinsics, pose, 0.5)
        np.testing.assert_allclose(points, [[2.0, 0.0, -1.0]])

    def test_confidence_filter_requires_confidence_and_keeps_qualified_pixels(self):
        config = MODULE.MaterializationConfig(confidence_min=0.5)
        with self.assertRaisesRegex(ValueError, "no confidence"):
            MODULE.backproject_depth_frame(
                np.ones((1, 1)), np.eye(3), np.eye(4), 1.0, config=config
            )
        points = MODULE.backproject_depth_frame(
            np.array([[1.0, 2.0]]),
            np.eye(3),
            np.eye(4),
            1.0,
            confidence=np.array([[0.1, 0.8]]),
            config=config,
        )
        np.testing.assert_allclose(points, [[2.0, 0.0, 2.0]])

    def test_metric_depth_max_filters_camera_z_not_euclidean_range(self):
        intrinsics = np.array([[1.0, 0.0, -10.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        points = MODULE.backproject_depth_frame(
            np.array([[1.0]]),
            intrinsics,
            np.eye(4),
            1.0,
            config=MODULE.MaterializationConfig(depth_max_m=1.1),
        )
        np.testing.assert_allclose(points, [[10.0, 0.0, 1.0]])

    def test_final_and_per_frame_scale_selection(self):
        frames = np.array([1.0, 2.0, 3.0])
        timestamps = np.array([0.5, 2.0, 2.5])
        scales = np.array([1.0, 2.0, 3.0])
        valid = np.array([True, True, False])
        np.testing.assert_allclose(
            MODULE.select_model_to_metric_scales(
                frames, timestamps, scales, valid, "final"
            ),
            [2.0, 2.0, 2.0],
        )
        np.testing.assert_allclose(
            MODULE.select_model_to_metric_scales(
                frames, timestamps, scales, valid, "per-frame"
            ),
            [1.0, 2.0, 2.0],
        )

    def test_depth_scale_selection_and_fallback(self):
        # Frames in time order 0.0, 1.0, 2.0, 3.0, given out of order; frame 0.0 has no Depth scale and no history,
        # frame 3.0 has none and takes its pose scale times the median Depth / pose ratio of frames 1.0 and 2.0.
        timestamps = np.array([2.0, 0.0, 3.0, 1.0])
        pose = np.array([2.0, 5.0, 4.0, 1.0])
        depth = np.array([3.0, np.nan, np.nan, 2.0])
        valid = np.array([1, 0, 0, 1])
        np.testing.assert_allclose(
            MODULE.select_depth_scales(timestamps, pose, depth, valid),
            [3.0, 5.0, 4.0 * np.median([2.0, 1.5]), 2.0],
        )
        selected = MODULE.select_depth_scales(
            np.arange(30.0), np.ones(30), np.r_[np.full(29, 2.0), np.nan], np.r_[np.ones(29), 0], fallback_frames=3
        )
        self.assertEqual(selected[-1], 2.0)

    def test_per_frame_scale_rejects_frames_before_first_valid_scale(self):
        with self.assertRaisesRegex(ValueError, "no causal valid scale"):
            MODULE.select_model_to_metric_scales(
                np.array([0.0]),
                np.array([1.0]),
                np.array([2.0]),
                np.array([True]),
                "per-frame",
            )


@unittest.skipUnless(
    importlib.util.find_spec("h5py") is not None, "h5py is unavailable"
)
class ArtifactTest(unittest.TestCase):
    @staticmethod
    def write_artifact(path):
        import h5py

        with h5py.File(str(path), "w") as handle:
            handle.attrs["schema_name"] = MODULE.RUN_SCHEMA_NAME
            handle.attrs["schema_version"] = MODULE.RUN_SCHEMA_VERSION
            tracking = handle.create_group("tracking")
            tracking.create_dataset("timestamp_camera", data=[0.0, 1.0])
            tracking.create_dataset("model_to_metric", data=[2.0, 3.0])
            tracking.create_dataset("model_to_metric_valid", data=[1, 1], dtype="u1")
            reconstruction = handle.create_group("reconstruction")
            reconstruction.create_dataset("timestamp_camera", data=[0.0, 1.0])
            reconstruction.create_dataset(
                "depth_model", data=np.ones((2, 1, 1), dtype=np.float32)
            )
            reconstruction.create_dataset(
                "confidence", data=np.ones((2, 1, 1), dtype=np.float32)
            )
            reconstruction.create_dataset(
                "intrinsics", data=np.repeat(np.eye(3)[None], 2, axis=0)
            )
            poses = np.repeat(np.eye(4)[None], 2, axis=0)
            poses[1, 0, 3] = 10.0
            reconstruction.create_dataset("T_G_C", data=poses)
            reconstruction.create_dataset("accepted", data=[1, 1], dtype="u1")

    def test_artifact_materializes_final_scale_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.vistream.h5"
            self.write_artifact(path)
            result = MODULE.materialize_artifact(path)
        np.testing.assert_allclose(result.points_m, [[0.0, 0.0, 3.0], [10.0, 0.0, 3.0]])
        self.assertEqual(result.frame_count_total, 2)
        self.assertEqual(result.frame_count_used, 2)
        self.assertEqual(result.point_count_before_preparation, 2)

    def test_artifact_can_replay_per_frame_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.vistream.h5"
            self.write_artifact(path)
            result = MODULE.materialize_artifact(
                path, MODULE.MaterializationConfig(scale_mode="per-frame")
            )
        np.testing.assert_allclose(result.points_m, [[0.0, 0.0, 2.0], [10.0, 0.0, 3.0]])

    def test_artifact_sampling_is_bounded_during_materialization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.vistream.h5"
            self.write_artifact(path)
            preparation = MODULE.PointcloudPreparation(max_points=1, seed=9)
            first = MODULE.materialize_artifact(path, preparation=preparation)
            second = MODULE.materialize_artifact(path, preparation=preparation)
        self.assertEqual(first.point_count_before_preparation, 2)
        self.assertEqual(len(first.points_m), 1)
        np.testing.assert_array_equal(first.points_m, second.points_m)

    def test_rigid_alignment_precedes_reference_frame_crop(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.vistream.h5"
            self.write_artifact(path)
            transform = np.eye(4)
            transform[0, 3] = -10.0
            result = MODULE.materialize_artifact(
                path,
                preparation=MODULE.PointcloudPreparation(
                    crop_min_m=(-1.0, -1.0, 2.0),
                    crop_max_m=(1.0, 1.0, 4.0),
                ),
                prediction_to_reference=transform,
            )
        np.testing.assert_allclose(result.points_m, [[0.0, 0.0, 3.0]])

    def test_cli_writes_evaluation_separately_from_algorithm_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_path = root / "run.vistream.h5"
            gt_path = root / "gt.npy"
            output_path = root / "evaluation.json"
            self.write_artifact(run_path)
            np.save(str(gt_path), np.array([[0.0, 0.0, 3.0], [10.0, 0.0, 3.0]]))
            with redirect_stdout(io.StringIO()):
                status = MODULE.main(
                    [
                        "--run",
                        str(run_path),
                        "--ground-truth",
                        str(gt_path),
                        "--threshold",
                        "0.01",
                        "--output",
                        str(output_path),
                    ]
                )
            self.assertEqual(status, 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["schema_name"], MODULE.EVALUATION_SCHEMA_NAME)
            self.assertEqual(report["metrics"]["f1"], 1.0)
            self.assertEqual(report["alignment"]["mode"], "none")
            self.assertFalse(report["alignment"]["scale_applied"])
            self.assertTrue(run_path.exists())


class PointcloudIoTest(unittest.TestCase):
    def test_ascii_ply_with_extra_properties(self):
        data = """ply
format ascii 1.0
element vertex 2
property uchar red
property float x
property float y
property float z
end_header
255 1 2 3
0 4 5 6
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"
            path.write_text(data, encoding="ascii")
            points = MODULE.load_pointcloud(path)
        np.testing.assert_allclose(points, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


if __name__ == "__main__":
    unittest.main()
