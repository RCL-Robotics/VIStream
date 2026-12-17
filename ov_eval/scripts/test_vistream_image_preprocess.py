#!/usr/bin/env python3
"""Tests for the shared camera image preprocessing of the display tools."""

import hashlib
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import vistream_image_preprocess as preprocess

try:
    import cv2  # noqa: F401
    import yaml  # noqa: F401
except ImportError:  # pragma: no cover - optional test dependencies
    cv2 = None

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]


def runner_intrinsics(runner):
    """The default model-input intrinsics MODEL_FX, MODEL_FY, MODEL_CX, MODEL_CY of a run script."""
    text = (SCRIPTS / runner).read_text(encoding="utf-8")
    values = []
    for name in ("MODEL_FX", "MODEL_FY", "MODEL_CX", "MODEL_CY"):
        match = re.search(r"^%s=\$\{%s:-([0-9.]+)\}" % (name, name), text, re.M)
        assert match, (runner, name)
        values.append(float(match.group(1)))
    return values


@unittest.skipIf(cv2 is None, "OpenCV and PyYAML are required")
class PreprocessPlanTests(unittest.TestCase):
    def plan(self, profile):
        config = REPO_ROOT / "config" / profile
        return preprocess.make_image_preprocess_plan(
            config / "kalibr_imucam_chain.yaml", config / "estimator_config.yaml"
        )

    def test_profiles_reproduce_the_model_grid_of_their_runner(self):
        for profile, runner, grid in (
            ("oxford_spires", "run_oxford_stream.sh", (518, 392)),
            ("tum_vi", "run_stream.sh", (518, 518)),
            ("uma_vi", "run_uma_vi_stream.sh", (518, 322)),
        ):
            with self.subTest(profile=profile):
                plan = self.plan(profile)
                self.assertEqual(plan.output_roi, (0, 0) + grid)
                self.assertEqual(plan.resized_size, grid)
                np.testing.assert_allclose(plan.output_intrinsics, runner_intrinsics(runner), atol=1e-8)

    def test_scarf_model_intrinsics_match_the_one_command_profile(self):
        import vistream_oneclick

        plan = self.plan("scarf")
        self.assertEqual(plan.output_roi, (0, 0, 518, 504))
        environment = vistream_oneclick.DATASETS["scarf"].run_environment
        expected = [float(environment[name]) for name in ("MODEL_FX", "MODEL_FY", "MODEL_CX", "MODEL_CY")]
        np.testing.assert_allclose(plan.output_intrinsics, expected, atol=1e-8)

    def test_applied_plan_returns_the_model_grid(self):
        plan = self.plan("tum_vi")
        image = np.zeros((plan.input_size[1], plan.input_size[0], 3), np.uint8)
        image[:, :, 1] = 200
        processed = preprocess.apply_image_preprocess_plan(plan, image)
        self.assertEqual(processed.shape, (plan.output_roi[3], plan.output_roi[2], 3))
        centre = processed[processed.shape[0] // 2, processed.shape[1] // 2]
        np.testing.assert_array_equal(centre, [0, 200, 0])
        with self.assertRaisesRegex(ValueError, "calibration resolution"):
            preprocess.apply_image_preprocess_plan(plan, image[:-1])


@unittest.skipIf(cv2 is None, "OpenCV is required")
class CameraColorTests(unittest.TestCase):
    def test_colors_follow_the_sample_pixels_of_the_synchronized_images(self):
        plan = preprocess.ImagePreprocessPlan(
            input_size=(4, 3), square_size=(4, 3), resized_size=(4, 3), output_roi=(0, 0, 4, 3),
            map_x=None, map_y=None, output_intrinsics=np.ones(4), image_topic="/cam0/image_raw",
        )

        def image(value):
            pixels = np.zeros((3, 4, 3), np.uint8)
            pixels[..., 0] = value              # blue channel in BGR
            pixels[1, 2] = (value, 1, 2)
            return pixels

        def message(stamp):
            header = SimpleNamespace(stamp=SimpleNamespace(to_sec=lambda: stamp))
            return SimpleNamespace(header=header, encoding="bgr8", _type="sensor_msgs/Image", stamp=stamp)

        bag = mock.MagicMock()
        bag.__enter__.return_value.read_messages.return_value = [
            (plan.image_topic, message(1.0), None), (plan.image_topic, message(2.0), None),
        ]
        bridge = SimpleNamespace(imgmsg_to_cv2=lambda msg, desired_encoding: image(int(msg.stamp * 10)))
        modules = {
            "rosbag": SimpleNamespace(Bag=lambda *args: bag),
            "cv_bridge": SimpleNamespace(CvBridge=lambda: bridge),
        }
        samples = [
            SimpleNamespace(timestamp=2.0, pixel_rows=np.array([1, 0]), pixel_columns=np.array([2, 0])),
            SimpleNamespace(timestamp=1.0, pixel_rows=np.array([1]), pixel_columns=np.array([2])),
        ]
        identity = lambda _plan, pixels: pixels  # noqa: E731
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(preprocess, "apply_image_preprocess_plan", identity):
            colors, metadata = preprocess.load_original_camera_colors(Path("unused.bag"), plan, samples)
        np.testing.assert_array_equal(colors, [[2, 1, 20], [0, 0, 20], [2, 1, 10]])
        self.assertEqual(metadata["image_topic"], plan.image_topic)
        self.assertEqual(metadata["preprocessed_grid"], [4, 3])

        samples.append(SimpleNamespace(timestamp=3.0, pixel_rows=np.array([0]), pixel_columns=np.array([0])))
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(preprocess, "apply_image_preprocess_plan", identity), \
                self.assertRaisesRegex(ValueError, "missing 1 synchronized"):
            preprocess.load_original_camera_colors(Path("unused.bag"), plan, samples)


class FileTests(unittest.TestCase):
    def test_binary_ply_round_trip(self):
        points = np.array([[0.0, 1.0, 2.0], [-1.5, 0.25, 4.0]])
        colors = np.array([[1, 2, 3], [250, 251, 252]], np.uint8)
        times = np.array([0.5, 1.5])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"
            preprocess.write_binary_ply(path, points, colors, times, ["frame world"])
            data = path.read_bytes()
            header, body = data.split(b"end_header\n", 1)
            self.assertIn(b"comment frame world", header)
            self.assertIn(b"element vertex 2", header)
            vertices = np.frombuffer(body, np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"),
                                                     ("green", "u1"), ("blue", "u1"), ("time_s", "<f4")]))
            np.testing.assert_allclose(np.stack([vertices["x"], vertices["y"], vertices["z"]], 1), points)
            np.testing.assert_array_equal(np.stack([vertices["red"], vertices["green"], vertices["blue"]], 1), colors)
            np.testing.assert_allclose(vertices["time_s"], times)
            self.assertEqual(preprocess.sha256_file(path), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    unittest.main()
