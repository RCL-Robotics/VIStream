"""ScaRF-SLAM confidence rule ported to VIStream Depth frames and display exports."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import filter_vistream_confidence as display
import vistream_confidence_filter as confidence_filter


def definition(**changes):
    return dict(confidence_filter.DEFAULT_DEFINITION, **changes)


class BatchConfidenceTests(unittest.TestCase):
    def test_percentile_of_the_pooled_batch(self):
        rule = confidence_filter.BatchConfidence(definition(percentile=20.0))
        entry = rule.threshold(np.arange(1.0, 11.0))
        self.assertAlmostEqual(entry["confidence_threshold"], np.percentile(np.arange(1.0, 11.0), 20))
        entry = rule.threshold(np.arange(11.0, 21.0))
        self.assertAlmostEqual(entry["confidence_threshold"], np.percentile(np.arange(1.0, 21.0), 20))
        self.assertEqual(entry["batch_frames"], 2)

    def test_only_the_latest_frames_count(self):
        rule = confidence_filter.BatchConfidence(definition(batch_frames=2, percentile=0.0))
        rule.threshold([1.0])
        rule.threshold([5.0])
        self.assertEqual(rule.threshold([9.0])["confidence_threshold"], 5.0)

    def test_empty_pool_keeps_nothing(self):
        rule = confidence_filter.BatchConfidence(definition())
        self.assertEqual(rule.threshold([])["confidence_threshold"], float("inf"))

    def test_definitions_are_checked(self):
        for bad in (dict(definition(), type="other"), dict(definition(), percentile=100.0),
                    dict(definition(), batch_frames=0), dict(definition(), extra=1)):
            with self.assertRaises(ValueError):
                confidence_filter.validate_definition(bad)
        confidence_filter.validate_definition(dict(definition(), name="scarf_confidence"))


class DisplayTests(unittest.TestCase):
    def test_pool_masks_define_the_percentile_and_input_masks_do_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            export = tmp / "fullres"
            export.mkdir()
            confidence = np.array([1, 2, 3, 4, 100, 5, 6, 7, 8, 9], np.float32)
            np.save(export / "confidence.npy", confidence)
            frames = [dict(frame_index=0, start=0, count=5, timestamp_camera=0.0),
                      dict(frame_index=1, start=5, count=5, timestamp_camera=1.0)]
            (export / "frames.json").write_text(json.dumps(frames))
            (export / "manifest.json").write_text(json.dumps(dict(arrays=dict(confidence=dict(
                path="confidence.npy", shape=[10], sha256="x")))))
            # The far point of frame 0 (confidence 100) is outside the pool (range).
            pool = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1], bool)
            consistency = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 0], bool)
            np.save(tmp / "pool.npy", pool)
            np.save(tmp / "consistency.npy", consistency)
            subprocess.run([sys.executable, display.__file__, "--export", str(export), "--output-dir",
                            str(tmp / "out"), "--pool-keep", str(tmp / "pool.npy"), "--input-keep",
                            str(tmp / "consistency.npy"), "--percentile", "50", "--batch-frames", "2"],
                           check=True, capture_output=True)
            keep = np.load(tmp / "out" / "keep.npy")
            # Frame 0 pool {1,2,3,4}: median 2.5. Frame 1 pool {1..9 minus 100}: median 5.
            expected = np.array([0, 0, 1, 0, 0, 0, 1, 1, 1, 0], bool)
            np.testing.assert_array_equal(keep, expected)
            manifest = json.loads((tmp / "out" / "manifest.json").read_text())
            self.assertEqual(manifest["pool_and_confidence_points"], 6)
            self.assertEqual(manifest["kept_points"], 4)


if __name__ == "__main__":
    unittest.main()
