"""ScaRF-SLAM range rule ported to VIStream Depth frames."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import vistream_range_filter as range_filter


def definition(**changes):
    return dict(range_filter.DEFAULT_DEFINITION, **changes)


class BatchRangeTests(unittest.TestCase):
    def test_single_frame_uses_the_spacing_floor(self):
        rule = range_filter.BatchRange(definition())
        entry = rule.threshold([0, 0, 0], np.array([1.0, 2.0, 3.0]))
        self.assertEqual(entry["spacing_m"], 0.0)
        self.assertAlmostEqual(entry["distance_cap_m"], 20 * 0.3)
        self.assertEqual(entry["batch_median_depth_m"], 2.0)
        self.assertAlmostEqual(entry["threshold_m"], 6.0)

    def test_median_depth_wins_in_open_scenes(self):
        rule = range_filter.BatchRange(definition())
        entry = rule.threshold([0, 0, 0], np.array([10.0, 30.0, 40.0]))
        self.assertEqual(entry["threshold_m"], 30.0)

    def test_spacing_and_cap_follow_the_latest_batch(self):
        rule = range_filter.BatchRange(definition(batch_frames=3))
        depths = np.array([1.0])
        rule.threshold([0, 0, 0], depths)
        rule.threshold([1, 0, 0], depths)
        entry = rule.threshold([3, 0, 0], depths)
        # Spacings 1 and 2 m: median 1.5 m, cap 30 m.
        self.assertAlmostEqual(entry["spacing_m"], 1.5)
        self.assertAlmostEqual(entry["distance_cap_m"], 30.0)
        # The first frame leaves the batch: spacings 2 and 10 m, capped at 50 m.
        entry = rule.threshold([13, 0, 0], depths)
        self.assertEqual(entry["batch_frames"], 3)
        self.assertAlmostEqual(entry["spacing_m"], 6.0)
        self.assertAlmostEqual(entry["distance_cap_m"], 50.0)

    def test_median_pools_the_whole_batch(self):
        rule = range_filter.BatchRange(definition(batch_frames=2, maximum_distance_m=0.1))
        rule.threshold([0, 0, 0], np.array([1.0, 2.0]))
        entry = rule.threshold([0, 0, 0], np.array([10.0, 20.0, 30.0]))
        self.assertEqual(entry["batch_median_depth_m"], 10.0)
        self.assertEqual(entry["threshold_m"], 10.0)

    def test_definitions_are_checked(self):
        for bad in (
            dict(definition(), type="other"),
            dict(definition(), batch_frames=0),
            dict(definition(), batch_frames=True),
            dict(definition(), maximum_distance_m=-1.0),
            dict(definition(), extra=1),
            {k: v for k, v in definition().items() if k != "minimum_spacing_m"},
        ):
            with self.assertRaises(ValueError):
                range_filter.validate_definition(bad)
        range_filter.validate_definition(dict(definition(), name="scarf_range"))


if __name__ == "__main__":
    unittest.main()
