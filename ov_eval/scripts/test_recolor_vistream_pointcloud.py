import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

import cv2
import numpy as np

import recolor_vistream_pointcloud as recolor


class RecolorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifest_path = self.root / "native.json"
        self.cache = self.root / "cloud.npz"
        self.archive = self.root / "images.zip"
        self.calibration = self.root / "calibration.yaml"
        self.config = self.root / "estimator.yaml"
        self.calibration.write_text("fixture calibration\n")
        self.config.write_text("fixture config\n")
        x, y = np.meshgrid(np.arange(4, dtype=np.float32), np.arange(3, dtype=np.float32))
        self.plan = recolor.preprocess.ImagePreprocessPlan(
            input_size=(4, 3), square_size=(4, 3), resized_size=(4, 3),
            output_roi=(1, 1, 2, 2), map_x=x, map_y=y,
            output_intrinsics=np.array([2., 2., .5, .5]), image_topic="cam0",
        )
        k = np.array([[2., 0, .5], [0, 2., .5], [0, 0, 1.]])
        self.arrays = {
            "points": np.arange(12, dtype=np.float32).reshape(4, 3),
            "rgb": np.arange(12, dtype=np.uint8).reshape(4, 3),
            "frame_indices": np.array([2, 0, 2, 0], dtype=np.int32),
            "pixel_rows": np.array([1, 0, 0, 1], dtype=np.int32),
            "pixel_columns": np.array([1, 1, 0, 0], dtype=np.int32),
            "timestamps_camera": np.array([102., 100., 102., 100.]),
            "scales": np.ones(4), "camera_timestamps": np.array([100., 101., 102.]),
            "camera_prediction_indices": np.arange(3),
            "camera_poses": np.tile(np.eye(4), (3, 1, 1)),
            "camera_intrinsics": np.tile(k, (3, 1, 1)),
        }
        inputs = {
            "images.calibration": self.identity(self.calibration),
            "images.estimator_config": self.identity(self.config),
        }
        self.metadata = {
            "geometry": {"points": 4, "depth_grid": [2, 2], "depth_frames": 3,
                         "coordinate_frame": "G", "units": "m"},
            "colors": {"preprocessed_grid": [2, 2], "preprocessed_intrinsics": [2., 2., .5, .5]},
            "inputs": inputs, "environment": {"opencv": cv2.__version__},
            "source_sha256": {"vistream_image_preprocess.py": recolor.preprocess.sha256_file(Path(recolor.preprocess.__file__))},
        }
        self.manifest = {
            "schema_name": "vistream.pointcloud-figure", "schema_version": 1,
            **copy.deepcopy(self.metadata),
            "materializer_sha256": copy.deepcopy(self.metadata["source_sha256"]),
        }
        self.manifest.pop("source_sha256")
        self.save_native()
        self.jpeg = {}
        for stamp, blue in (("100.000000000", 30), ("102.000000000", 200)):
            image = np.empty((3, 4, 3), dtype=np.uint8)
            image[:, :, 0] = blue
            image[:, :, 1] = np.arange(12, dtype=np.uint8).reshape(3, 4) * 15
            image[:, :, 2] = 240 - blue
            okay, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 100])
            self.assertTrue(okay)
            self.jpeg["cam0/" + stamp + ".jpg"] = encoded.tobytes()
        self.save_archive()
        self.args = SimpleNamespace(manifest=self.manifest_path, images_zip=self.archive, output_dir=self.root / "result")

    def identity(self, path):
        return {"path": path.name, "sha256": recolor.preprocess.sha256_file(path)}

    def save_native(self):
        np.savez(self.cache, **self.arrays, metadata_json=json.dumps(self.metadata))
        self.manifest["cache"] = self.identity(self.cache)
        self.manifest_path.write_text(json.dumps(self.manifest))

    def save_archive(self):
        with zipfile.ZipFile(self.archive, "w") as archive:
            for name, jpeg in self.jpeg.items():
                archive.writestr(name, jpeg)

    def run_fixture(self):
        with mock.patch.object(recolor.preprocess, "make_image_preprocess_plan", return_value=self.plan):
            return recolor.run(self.args)

    def test_jpeg_crop_rgb_and_interleaved_frame_order_preserve_native_data(self):
        before = self.cache.read_bytes()
        decoded = {name: cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                   for name, jpeg in self.jpeg.items()}
        # Crop origin (1,1) maps these retained pixels to raw JPEG coordinates.
        early = decoded["cam0/100.000000000.jpg"]
        late = decoded["cam0/102.000000000.jpg"]
        expected = np.array([late[2, 2, ::-1], early[1, 2, ::-1],
                             late[1, 1, ::-1], early[2, 1, ::-1]])
        result = self.run_fixture()
        actual = np.load(self.args.output_dir / "colors.npy", allow_pickle=False)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.uint8)
        self.assertEqual(self.cache.read_bytes(), before)
        self.assertEqual(result["points"], 4)
        self.assertEqual(result["source_xyz_sha256"], hashlib.sha256(self.arrays["points"].astype("<f4").tobytes()).hexdigest())
        self.assertEqual(result["source_rgb_sha256"], hashlib.sha256(self.arrays["rgb"].tobytes()).hexdigest())
        associations = json.loads((self.args.output_dir / "frame-associations.json").read_text())
        self.assertEqual([row["frame_index"] for row in associations], [0, 2])
        self.assertEqual(sum(row["points"] for row in associations), 4)
        self.assertEqual([row["timestamp_delta_s"] for row in associations], [0., 0.])

    def test_missing_image_is_rejected_before_any_output(self):
        del self.jpeg["cam0/102.000000000.jpg"]
        self.save_archive()
        with self.assertRaisesRegex(ValueError, "missing cam0"):
            self.run_fixture()
        self.assertFalse(self.args.output_dir.exists())

    def test_two_members_within_tolerance_are_rejected_as_ambiguous(self):
        self.jpeg["cam0/100.000000500.jpg"] = self.jpeg["cam0/100.000000000.jpg"]
        self.save_archive()
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.run_fixture()

    def test_decimal_timestamp_boundary_accepts_one_us_and_rejects_larger_delta(self):
        image = self.jpeg.pop("cam0/100.000000000.jpg")
        self.jpeg["cam0/100.000001000.jpg"] = image
        self.save_archive()
        self.run_fixture()
        self.args.output_dir = self.root / "outside-tolerance"
        del self.jpeg["cam0/100.000001000.jpg"]
        self.jpeg["cam0/100.000001001.jpg"] = image
        self.save_archive()
        with self.assertRaisesRegex(ValueError, "missing cam0"):
            self.run_fixture()

    def test_wrong_preprocessing_grid_is_rejected(self):
        self.plan.output_roi = (0, 0, 3, 2)
        with self.assertRaisesRegex(ValueError, "Depth grid"):
            self.run_fixture()

    def test_wrong_calibration_image_resolution_is_rejected(self):
        okay, image = cv2.imencode(".jpg", np.zeros((2, 2, 3), dtype=np.uint8))
        self.assertTrue(okay)
        self.jpeg["cam0/100.000000000.jpg"] = image.tobytes()
        self.save_archive()
        with self.assertRaisesRegex(ValueError, "calibration resolution"):
            self.run_fixture()

    def test_modified_cache_hash_is_rejected(self):
        with self.cache.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for cache"):
            self.run_fixture()

    def test_modified_calibration_hash_is_rejected(self):
        self.calibration.write_text("different camera")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for images.calibration"):
            self.run_fixture()

    def test_native_and_cache_grid_metadata_must_agree(self):
        self.manifest["geometry"]["depth_grid"] = [3, 2]
        self.save_native()
        with self.assertRaisesRegex(ValueError, "native/cache geometry"):
            self.run_fixture()

    def test_every_point_timestamp_and_pixel_is_validated(self):
        self.arrays["timestamps_camera"][2] = 101.
        self.save_native()
        with self.assertRaisesRegex(ValueError, "disagree on timestamp"):
            self.run_fixture()
        self.arrays["timestamps_camera"][2] = 102.
        self.arrays["pixel_rows"][2] = -1
        self.save_native()
        with self.assertRaisesRegex(ValueError, "pixel_rows outside"):
            self.run_fixture()

    def test_cached_camera_intrinsics_must_match_preprocessing(self):
        self.arrays["camera_intrinsics"][2, 0, 0] += .01
        self.save_native()
        with self.assertRaisesRegex(ValueError, "cached model intrinsics"):
            self.run_fixture()

    def test_opencv_version_must_match_native_export(self):
        self.metadata["environment"]["opencv"] = "0.0.0"
        self.manifest["environment"] = copy.deepcopy(self.metadata["environment"])
        self.save_native()
        with self.assertRaisesRegex(ValueError, "OpenCV version"):
            self.run_fixture()

    def test_existing_results_are_not_overwritten(self):
        self.run_fixture()
        with self.assertRaisesRegex(ValueError, "already exist"):
            self.run_fixture()

    def make_time_only(self, opencv=None):
        """Mirror a render without inputs.images: no RGB, preprocessing, or OpenCV."""
        del self.arrays["rgb"]
        self.metadata.update(
            colors={"source": "unavailable; time-only cache"},
            inputs={},
            environment={"opencv": opencv},
        )
        for key in ("colors", "inputs", "environment"):
            self.manifest[key] = copy.deepcopy(self.metadata[key])
        # A runtime-scale render labels its geometry differently.
        for record in (self.metadata, self.manifest):
            record["geometry"]["scale_source"] = "runtime_pose_depth_scale"
        self.save_native()
        self.args.calibration, self.args.estimator_config = self.calibration, self.config

    def test_time_only_cache_is_recolored_with_bound_supplied_preprocessing(self):
        native = self.run_fixture()
        native_colors = np.load(self.args.output_dir / "colors.npy", allow_pickle=False)
        self.make_time_only()
        self.args.output_dir = self.root / "time-only"
        result = self.run_fixture()
        colors = np.load(self.args.output_dir / "colors.npy", allow_pickle=False)
        np.testing.assert_array_equal(colors, native_colors)
        self.assertIsNone(result["source_rgb_sha256"])
        self.assertEqual(result["source_xyz_sha256"], native["source_xyz_sha256"])
        preprocessing = result["provenance"]["preprocessing"]
        self.assertEqual(preprocessing["opencv"], cv2.__version__)
        self.assertEqual(preprocessing["intrinsics"], [2., 2., .5, .5])
        self.assertEqual(
            preprocessing["inputs"],
            {
                "images.calibration": {
                    "path": str(self.calibration.resolve()),
                    "sha256": recolor.preprocess.sha256_file(self.calibration),
                },
                "images.estimator_config": {
                    "path": str(self.config.resolve()),
                    "sha256": recolor.preprocess.sha256_file(self.config),
                },
            },
        )

    def test_preprocessing_inputs_are_supplied_only_for_time_only_caches(self):
        self.args.calibration, self.args.estimator_config = self.calibration, self.config
        with self.assertRaisesRegex(ValueError, "omit --calibration"):
            self.run_fixture()
        self.make_time_only()
        for calibration, config in ((None, None), (self.calibration, None)):
            self.args.calibration, self.args.estimator_config = calibration, config
            with self.subTest(calibration=calibration), self.assertRaisesRegex(
                ValueError, "supply --calibration and --estimator-config"
            ):
                self.run_fixture()
        self.assertFalse(self.args.output_dir.exists())

    def test_time_only_cache_keeps_camera_and_recorded_opencv_checks(self):
        self.make_time_only(opencv="0.0.0")
        with self.assertRaisesRegex(ValueError, "OpenCV version"):
            self.run_fixture()
        self.metadata["environment"] = {"opencv": None}
        self.manifest["environment"] = {"opencv": None}
        self.arrays["camera_intrinsics"][1, 1, 1] += .01
        self.save_native()
        with self.assertRaisesRegex(ValueError, "cached model intrinsics"):
            self.run_fixture()


if __name__ == "__main__":
    unittest.main()
