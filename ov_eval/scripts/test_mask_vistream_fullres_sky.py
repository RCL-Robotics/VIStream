#!/usr/bin/env python3
import unittest
import numpy as np
from mask_vistream_fullres_sky import (
    sky_interior,
    point_keep_mask,
    normalize_sky_scores,
)


class SkyDisplayMaskTest(unittest.TestCase):
    def test_unknown_and_disconnected_regions_survive(self):
        scores = np.zeros((12, 12), np.float32)
        scores[:5, :5] = 1
        scores[8:, 8:] = 1
        scores[0, 8] = np.nan
        scores[0, 9] = np.inf
        scores[0, 10] = 0.98
        remove = sky_interior(scores, 0.99, 0)
        self.assertTrue(remove[:5, :5].all())
        self.assertFalse(remove[8:, 8:].any())
        self.assertFalse(remove[0, 8:].any())

    def test_upstream_normalization_cannot_turn_unknown_into_sky(self):
        raw = np.full((12, 12), 0.5, np.float32)
        raw[:6, :6] = np.inf
        raw[0, 8] = np.nan
        raw[0, 9] = -np.inf

        def upstream_normalizer(values):
            return np.clip(np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)

        self.assertTrue(sky_interior(upstream_normalizer(raw)).any())
        safe = normalize_sky_scores(raw, upstream_normalizer)
        self.assertTrue(np.isnan(safe[:6, :6]).all())
        self.assertTrue(np.isnan(safe[0, 8:10]).all())
        self.assertFalse(sky_interior(safe).any())

    def test_boundary_buffer_preserves_scene_edge(self):
        scores = np.zeros((12, 12), np.float32)
        scores[:6, :6] = 1
        remove = sky_interior(scores, 0.99, 2)
        self.assertTrue(remove[:4, :4].all())
        self.assertEqual(int(remove.sum()), 16)

    def test_sparse_pixel_mapping_keeps_identity(self):
        remove = np.zeros((3, 4), bool)
        remove[0, 1] = remove[2, 3] = True
        np.testing.assert_array_equal(
            point_keep_mask(remove, np.array([1, 5, 11], np.uint32)),
            [False, True, False],
        )
        for invalid in ([5, 1], [1, 1], [1, 12], [-1, 3]):
            with self.assertRaises(ValueError):
                point_keep_mask(remove, np.array(invalid))


if __name__ == "__main__":
    unittest.main()
