import unittest

import numpy as np

from render_vistream_fullres import footprint, splat, splat_footprint


class FullResolutionRasterTests(unittest.TestCase):
    def canvas(self):
        return np.full((4, 4, 3), 255, np.uint8), np.full((4, 4), np.inf)

    def test_orthographic_occlusion_uses_nearest_color_without_sampling(self):
        points = np.array([[1.5, 2.5, 1], [1.5, 2.5, 2], [1.5, 2.5, 0]])
        colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
        image, depth = self.canvas()
        counts = splat(
            points,
            colors,
            np.ones(3, bool),
            image,
            depth,
            False,
            np.array([0.0, 4.0, 0.0, 4.0]),
            0.05,
        )
        self.assertEqual(counts, (3, 3))
        np.testing.assert_array_equal(image[1, 1], [0, 255, 0])
        self.assertEqual(depth[1, 1], -2)

    def test_chunk_boundaries_preserve_occlusion_and_stable_ties(self):
        points = np.array(
            [[0.0, 0.0, 2.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
        )
        colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 0, 0]], np.uint8)
        bounds = np.array([1.0, 1.0, 2.0, 2.0])
        full, full_depth = self.canvas()
        self.assertEqual(
            splat(
                points, colors, np.ones(4, bool), full, full_depth, True, bounds, 0.05
            ),
            (4, 3),
        )
        chunked, chunked_depth = self.canvas()
        for i in range(len(points)):
            splat(
                points[i : i + 1],
                colors[i : i + 1],
                np.ones(1, bool),
                chunked,
                chunked_depth,
                True,
                bounds,
                0.05,
            )
        np.testing.assert_array_equal(full, chunked)
        np.testing.assert_array_equal(full_depth, chunked_depth)
        np.testing.assert_array_equal(full[2, 2], [0, 255, 0])

    def test_explicit_filter_and_frustum_have_separate_counts(self):
        points = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [100.0, 0.0, 1.0]])
        colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
        image, depth = self.canvas()
        counts = splat(
            points,
            colors,
            np.array([False, True, True]),
            image,
            depth,
            True,
            np.array([1.0, 1.0, 2.0, 2.0]),
            0.05,
        )
        self.assertEqual(counts, (2, 1))
        np.testing.assert_array_equal(image[2, 2], [0, 255, 0])

    def test_footprint_sizes(self):
        self.assertEqual(footprint(1).tolist(), [[0, 0]])
        self.assertEqual(len(footprint(2)), 4)
        self.assertEqual(len(footprint(3)), 9)
        self.assertEqual(len(footprint(4)), 12)

    def test_footprint_size_one_matches_single_pixel_splat(self):
        rng = np.random.default_rng(0)
        points = rng.uniform([0, 0, -1], [4, 4, 1], (50, 3))
        colors = rng.integers(0, 256, (50, 3)).astype(np.uint8)
        bounds = np.array([0.0, 4.0, 0.0, 4.0])
        a, da = self.canvas()
        b, db = self.canvas()
        splat(points, colors, np.ones(50, bool), a, da, False, bounds, 0.05)
        splat_footprint(points, colors, np.ones(50, bool), b, db, False, bounds, 0.05, footprint(1))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(da, db)

    def test_footprint_is_depth_tested_per_pixel(self):
        # A far red point at pixel (1, 1) grows to 3x3; a near green point at (2, 2) keeps its own pixel.
        points = np.array([[1.5, 2.5, 0.0], [2.5, 1.5, 1.0]])
        colors = np.array([[255, 0, 0], [0, 255, 0]], np.uint8)
        image, depth = self.canvas()
        counts = splat_footprint(
            points, colors, np.ones(2, bool), image, depth, False, np.array([0.0, 4.0, 0.0, 4.0]), 0.05, footprint(3)
        )
        self.assertEqual(counts, (2, 2))
        np.testing.assert_array_equal(image[0, 0], [255, 0, 0])
        np.testing.assert_array_equal(image[2, 2], [0, 255, 0])
        np.testing.assert_array_equal(image[3, 3], [0, 255, 0])
        np.testing.assert_array_equal(image[3, 0], [255, 255, 255])


if __name__ == "__main__":
    unittest.main()
