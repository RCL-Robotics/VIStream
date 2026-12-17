#!/usr/bin/env python3

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

SCRIPT = SCRIPT_DIR / "export_vistream_pointcloud.py"
SPEC = importlib.util.spec_from_file_location("export_vistream_pointcloud", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

import evaluate_vistream_reconstruction as evaluation


@unittest.skipUnless(
    importlib.util.find_spec("h5py") is not None, "h5py is unavailable"
)
class PointcloudExportTest(unittest.TestCase):
    @staticmethod
    def write_artifact(path):
        import h5py

        with h5py.File(str(path), "w") as handle:
            handle.attrs["schema_name"] = evaluation.RUN_SCHEMA_NAME
            handle.attrs["schema_version"] = evaluation.RUN_SCHEMA_VERSION
            tracking = handle.create_group("tracking")
            tracking.create_dataset("timestamp_camera", data=[1.0])
            tracking.create_dataset("model_to_metric", data=[2.0])
            tracking.create_dataset("model_to_metric_valid", data=[1], dtype="u1")
            reconstruction = handle.create_group("reconstruction")
            reconstruction.create_dataset("timestamp_camera", data=[1.0])
            reconstruction.create_dataset(
                "depth_model", data=np.array([[[1.0, 2.0]]], dtype=np.float32)
            )
            reconstruction.create_dataset(
                "confidence", data=np.ones((1, 1, 2), dtype=np.float32)
            )
            reconstruction.create_dataset("intrinsics", data=np.eye(3)[None])
            pose = np.eye(4)[None]
            pose[0, :3, 3] = [10.0, 0.0, 0.0]
            reconstruction.create_dataset("T_G_C", data=pose)

    def test_npy_export_materializes_depth_with_pose_and_final_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_path = root / "run.vistream.h5"
            output_path = root / "cloud.npy"
            self.write_artifact(run_path)
            arguments = MODULE.make_parser().parse_args(
                ["--run", str(run_path), "--output", str(output_path)]
            )
            count = MODULE.run(arguments)
            points = np.load(str(output_path), allow_pickle=False)
        self.assertEqual(count, 2)
        np.testing.assert_allclose(points, [[10.0, 0.0, 2.0], [14.0, 0.0, 4.0]])

    def test_binary_ply_round_trips_through_evaluator_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"
            expected = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
            MODULE.write_binary_ply_atomic(path, expected)
            actual = evaluation.load_pointcloud(path)
        np.testing.assert_allclose(actual, expected)


if __name__ == "__main__":
    unittest.main()
