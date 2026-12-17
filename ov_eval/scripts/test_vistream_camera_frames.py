"""Regress camera-frame placement, handedness, scale, and input contracts."""

import unittest

import numpy as np

from vistream_camera_frames import (
    AXIS_COLORS,
    DEFAULTS,
    camera_segments,
    validate_settings,
)


class CameraFramesTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.eye(4)[None]
        self.k = np.array([[400.0, 17.0, 319.5], [0.0, 420.0, 239.5], [0.0, 0.0, 1.0]])
        self.grid = [480, 640]

    def test_nonidentity_pose_rotates_axes_once_and_preserves_metric_origin(self):
        self.pose[0, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        self.pose[0, :3, 3] = [10, 20, 30]
        result = camera_segments(
            self.pose, None, None, {"camera_style": "axes", "camera_size_m": 2}
        )
        np.testing.assert_equal(result["segments"][:, 0], [[10, 20, 30]] * 3)
        np.testing.assert_allclose(
            result["segments"][:, 1], [[10, 22, 30], [8, 20, 30], [10, 20, 32]]
        )
        self.assertEqual(result["colors"], list(AXIS_COLORS))
        self.assertEqual(result["segments"].dtype, np.dtype("float64"))

    def test_frustum_reprojects_to_sensor_borders_with_positive_z_and_camera_up_chevron(
        self,
    ):
        size = 0.7
        result = camera_segments(self.pose, self.k, self.grid, {"camera_size_m": size})
        segments = result["segments"]
        self.assertEqual(segments.shape, (10, 2, 3))
        np.testing.assert_equal(segments[:4, 0], np.zeros((4, 3)))
        corners = segments[:4, 1]
        np.testing.assert_allclose(corners[:, 2], size)
        pixels = corners @ self.k.T
        pixels = pixels[:, :2] / pixels[:, 2:]
        np.testing.assert_allclose(
            pixels,
            [[-0.5, -0.5], [639.5, -0.5], [639.5, 479.5], [-0.5, 479.5]],
            atol=1e-10,
        )
        self.assertTrue(np.all(corners[:2, 1] < 0))
        self.assertTrue(np.all(corners[2:, 1] > 0))
        apex = segments[8, 1]
        self.assertLess(apex[1], corners[0, 1])
        self.assertAlmostEqual(apex[2], size)
        np.testing.assert_equal(segments[9, 0], apex)
        for index in range(4):
            np.testing.assert_equal(
                segments[4 + index], [corners[index], corners[(index + 1) % 4]]
            )

    def test_frustum_world_placement_and_metric_size_do_not_scale_pose_translation(
        self,
    ):
        self.pose[0, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        origin = np.array([100.0, -40.0, 70.0])
        self.pose[0, :3, 3] = origin
        first = camera_segments(
            self.pose, self.k, self.grid, {"camera_style": "both", "camera_size_m": 0.5}
        )
        second = camera_segments(
            self.pose,
            self.k,
            self.grid,
            {"camera_style": "both", "camera_size_m": 1.0, "model_scale": 1000},
        )
        self.assertEqual(first["segments"].shape, (13, 2, 3))
        np.testing.assert_allclose(
            second["segments"] - origin, 2 * (first["segments"] - origin), atol=1e-13
        )
        np.testing.assert_equal(second["segments"][:4, 0], [origin] * 4)
        local = (first["segments"] - origin) @ self.pose[0, :3, :3]
        np.testing.assert_allclose(local[:4, 1, 2], 0.5)
        np.testing.assert_allclose(
            np.linalg.norm(first["segments"][-3:, 1] - origin, axis=1), 0.5
        )

    def test_stride_includes_endpoint_once_and_batched_intrinsics_match_each_pose(self):
        poses = np.tile(np.eye(4), (6, 1, 1))
        poses[:, 0, 3] = np.arange(6)
        matrices = np.tile(self.k, (6, 1, 1))
        matrices[-1, 0, 0] *= 2
        result = camera_segments(poses, matrices, self.grid, {"camera_stride": 2})
        np.testing.assert_equal(result["pose_indices"], [0, 2, 4, 5])
        self.assertEqual(result["segments"].shape[0], 40)
        np.testing.assert_equal(result["segments"][30:34, 0], [[5, 0, 0]] * 4)
        corners = result["segments"][30:34, 1] - [5, 0, 0]
        pixels = corners @ matrices[-1].T
        np.testing.assert_allclose(
            pixels[:, :2] / pixels[:, 2:],
            [[-0.5, -0.5], [639.5, -0.5], [639.5, 479.5], [-0.5, 479.5]],
            atol=1e-10,
        )
        included = camera_segments(poses[:5], self.k, self.grid, {"camera_stride": 2})
        np.testing.assert_equal(included["pose_indices"], [0, 2, 4])

    def test_none_needs_no_pose_or_intrinsics_and_axes_need_no_intrinsics(self):
        disabled = camera_segments(None, None, None, {"camera_style": "none"})
        self.assertEqual(disabled["segments"].shape, (0, 2, 3))
        self.assertEqual(disabled["colors"], [])
        self.assertEqual(disabled["pose_indices"].shape, (0,))
        axes = camera_segments(self.pose, None, None, {"camera_style": "axes"})
        self.assertEqual(axes["segments"].shape, (3, 2, 3))

    def test_time_colors_follow_nonuniform_acquisition_times_not_pose_indices(self):
        from matplotlib import colormaps

        poses = np.tile(np.eye(4), (4, 1, 1))
        times = np.array([100.0, 101.0, 125.0, 200.0])
        result = camera_segments(
            poses,
            self.k,
            self.grid,
            {"camera_stride": 1, "camera_color_source": "time"},
            times,
        )
        expected = colormaps["turbo"]([0.0, 0.01, 0.25, 1.0])[:, :3]
        np.testing.assert_allclose(
            np.asarray(result["colors"]).reshape(4, 10, 3),
            np.repeat(expected[:, None], 10, axis=1),
        )
        self.assertEqual(result["camera_time_range"], [100.0, 200.0])
        self.assertFalse(np.allclose(expected[1], colormaps["turbo"](1 / 3)[:3]))

    def test_time_range_and_common_pose_colors_are_invariant_to_stride_and_include_endpoint(
        self,
    ):
        poses = np.tile(np.eye(4), (6, 1, 1))
        times = np.array([100.0, 100.1, 102.0, 103.0, 106.0, 120.0])
        dense = camera_segments(
            poses,
            self.k,
            self.grid,
            {"camera_stride": 1, "camera_color_source": "time"},
            times,
        )
        sparse = camera_segments(
            poses,
            self.k,
            self.grid,
            {"camera_stride": 2, "camera_color_source": "time"},
            times,
        )
        np.testing.assert_equal(sparse["pose_indices"], [0, 2, 4, 5])
        self.assertEqual(dense["camera_time_range"], sparse["camera_time_range"])
        np.testing.assert_allclose(
            np.asarray(sparse["colors"]).reshape(4, 10, 3),
            np.asarray(dense["colors"]).reshape(6, 10, 3)[[0, 2, 4, 5]],
        )

    def test_time_coloring_preserves_axes_and_geometry_and_handles_single_camera(self):
        from matplotlib import colormaps

        fixed = camera_segments(self.pose, self.k, self.grid, {"camera_style": "both"})
        timed = camera_segments(
            self.pose,
            self.k,
            self.grid,
            {"camera_style": "both", "camera_color_source": "time"},
            [23.0],
        )
        np.testing.assert_equal(timed["segments"], fixed["segments"])
        self.assertEqual(timed["colors"][-3:], list(AXIS_COLORS))
        np.testing.assert_allclose(
            timed["colors"][:10], np.tile(colormaps["turbo"](0.0)[:3], (10, 1))
        )
        self.assertEqual(timed["camera_time_range"], [23.0, 23.0])
        self.assertIsNone(fixed["camera_time_range"])
        axes = camera_segments(
            self.pose,
            None,
            None,
            {"camera_style": "axes", "camera_color_source": "time"},
        )
        self.assertEqual(axes["colors"], list(AXIS_COLORS))
        self.assertIsNone(axes["camera_time_range"])
        none = camera_segments(
            None, None, None, {"camera_style": "none", "camera_color_source": "time"}
        )
        self.assertIsNone(none["camera_time_range"])

    def test_invalid_time_color_settings_and_timestamps_are_rejected(self):
        for settings in (
            {"camera_color_source": "index"},
            {"camera_time_cmap": "invalid-map"},
            {"camera_time_cmap": None},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                validate_settings(settings)
        poses = np.tile(np.eye(4), (3, 1, 1))
        for times in (
            None,
            [0.0, 1.0],
            [[0.0, 1.0, 2.0]],
            [0.0, 1.0, np.nan],
            [0.0, 1.0, np.inf],
            [0.0, 1.0, 1.0],
            [0.0, 2.0, 1.0],
        ):
            with self.subTest(times=times), self.assertRaises(ValueError):
                camera_segments(
                    poses, self.k, self.grid, {"camera_color_source": "time"}, times
                )

    def test_invalid_rendering_settings_are_rejected(self):
        invalid = [
            {"camera_style": "trajectory"},
            {"camera_stride": True},
            {"camera_stride": 1.5},
            {"camera_stride": 0},
            {"camera_size_m": 0},
            {"camera_size_m": float("inf")},
            {"camera_linewidth": -1},
            {"camera_alpha": 1.1},
            {"camera_alpha": float("nan")},
            {"camera_color": "bad-color"},
        ]
        for settings in invalid:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                validate_settings(settings)
        self.assertEqual(validate_settings({}), DEFAULTS)

    def test_nonfinite_or_nonrigid_pose_and_invalid_camera_intrinsics_fail(self):
        for index, value in [((0, 0, 0), -1), ((0, 3, 0), 1), ((0, 0, 3), np.nan)]:
            pose = self.pose.copy()
            pose[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                camera_segments(pose, self.k, self.grid, {})
        for index, value in [
            ((0, 0), 0),
            ((1, 1), -1),
            ((2, 0), 0.1),
            ((1, 0), 0.1),
            ((0, 1), np.inf),
        ]:
            k = self.k.copy()
            k[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                camera_segments(self.pose, k, self.grid, {})
        for grid in ([0, 640], [480.5, 640], [480], [True, False]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                camera_segments(self.pose, self.k, grid, {})
        with self.assertRaises(ValueError):
            camera_segments(self.pose, np.tile(self.k, (2, 1, 1)), self.grid, {})


if __name__ == "__main__":
    unittest.main()
