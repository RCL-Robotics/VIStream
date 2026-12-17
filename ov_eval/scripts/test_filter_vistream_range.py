"""ScaRF range rule on a saved full-resolution display cloud."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import filter_vistream_range as display
import vistream_range_filter as range_filter

SCRIPT = Path(__file__).parent / "filter_vistream_range.py"


def write_export(root):
    """Three frames looking along +z from x = 0, 1, 2 m, listed out of time order."""
    rng = np.random.default_rng(3)
    frames, chunks, start = [], [], 0
    for index, (x, time) in enumerate(((0.0, 10.0), (2.0, 10.4), (1.0, 10.2))):
        pose = np.eye(4)
        pose[0, 3] = x
        depth = rng.uniform(1.0, 40.0, 50)
        chunks.append(np.stack([np.full(50, x), np.zeros(50), depth], 1))
        frames.append(dict(frame_index=index, timestamp_camera=time, start=start,
                           count=50, T_G_C=pose.tolist()))
        start += 50
    xyz = np.concatenate(chunks).astype(np.float32)
    np.save(root / "xyz.npy", xyz)
    (root / "frames.json").write_text(json.dumps(frames))
    (root / "manifest.json").write_text(json.dumps(
        dict(arrays=dict(xyz=dict(shape=list(xyz.shape), sha256="x" * 64)))))
    return xyz, frames


class DisplayRangeTests(unittest.TestCase):
    def test_mask_follows_the_rule_in_time_order_and_chains(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            xyz, frames = write_export(root)
            earlier = np.ones(len(xyz), bool)
            earlier[::7] = False
            np.save(root / "earlier.npy", earlier)
            subprocess.run([sys.executable, str(SCRIPT), "--export", str(root),
                            "--output-dir", str(root / "range"),
                            "--input-keep", str(root / "earlier.npy"),
                            "--batch-frames", "2"], check=True, capture_output=True)
            keep = np.load(root / "range/keep.npy")
            rule = range_filter.BatchRange(
                dict(range_filter.DEFAULT_DEFINITION, batch_frames=2))
            expected = np.zeros(len(xyz), bool)
            for frame in sorted(frames, key=lambda f: f["timestamp_camera"]):
                rows = slice(frame["start"], frame["start"] + 50)
                depth = xyz[rows, 2].astype(np.float64)
                tau = rule.threshold(np.asarray(frame["T_G_C"])[:3, 3], depth)["threshold_m"]
                expected[rows] = depth <= tau
            np.testing.assert_array_equal(keep, expected & earlier)
            result = json.loads((root / "range/manifest.json").read_text())
            self.assertEqual(result["kept_points"], int((expected & earlier).sum()))
            self.assertEqual(result["range_kept_points"], int(expected.sum()))
            self.assertEqual(result["definition"]["batch_frames"], 2)
            self.assertTrue(0 < keep.sum() < len(keep))

    def test_pool_mask_sets_the_median_and_the_output(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            xyz, frames = write_export(root)
            pool = xyz[:, 2] < 20.0
            np.save(root / "pool.npy", pool)
            subprocess.run([sys.executable, str(SCRIPT), "--export", str(root),
                            "--output-dir", str(root / "range"), "--pool-keep", str(root / "pool.npy"),
                            "--batch-frames", "2", "--maximum-distance-m", "1.0"],
                           check=True, capture_output=True)
            keep = np.load(root / "range/keep.npy")
            rule = range_filter.BatchRange(dict(range_filter.DEFAULT_DEFINITION, batch_frames=2,
                                                maximum_distance_m=1.0))
            expected = np.zeros(len(xyz), bool)
            for frame in sorted(frames, key=lambda f: f["timestamp_camera"]):
                rows = slice(frame["start"], frame["start"] + 50)
                depth = xyz[rows, 2].astype(np.float64)
                tau = rule.threshold(np.asarray(frame["T_G_C"])[:3, 3], depth[pool[rows]])["threshold_m"]
                expected[rows] = (depth <= tau) & pool[rows]
            np.testing.assert_array_equal(keep, expected)
            # The pooled median is below 20 m, so the rule keeps fewer than the pool.
            self.assertTrue(0 < keep.sum() < pool.sum())


if __name__ == "__main__":
    unittest.main()
