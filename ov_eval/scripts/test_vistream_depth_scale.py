#!/usr/bin/env python3
"""Tests for the Depth scale state source of the display flow (no ROS)."""

import unittest
from types import SimpleNamespace

import numpy as np

import vistream_depth_scale as depth_scale


def message(values, label=depth_scale.LAYOUT_PREFIX + ":" + ",".join(depth_scale.COLUMNS)):
    return SimpleNamespace(layout=SimpleNamespace(dim=[SimpleNamespace(label=label)]), data=list(values))


class ParseTest(unittest.TestCase):
    def test_decodes_the_v1_layout(self):
        record = depth_scale.parse_depth_scale_message(message([10.5, 2, 11.7, np.log(1.4), 1.4, 23, 1, 4]))
        self.assertEqual(record.timestamp_camera, 10.5)
        self.assertEqual(record.chunk_id, 2)
        self.assertAlmostEqual(record.age, 1.2)
        self.assertAlmostEqual(record.scale, 1.4)
        self.assertEqual(record.landmarks, 23)
        self.assertTrue(record.observed)
        self.assertEqual(record.updates, 4)

    def test_rejects_other_layouts_and_lengths(self):
        with self.assertRaises(ValueError):
            depth_scale.parse_depth_scale_message(message([0] * 8, label="vistream.feature-depth.v1:x"))
        with self.assertRaises(ValueError):
            depth_scale.parse_depth_scale_message(message([0] * 7))


class SourceTest(unittest.TestCase):
    def record(self, t, newest, scale, landmarks=30):
        return depth_scale.DepthScaleRecord(t, 1, newest, float(np.log(scale)), scale, landmarks, landmarks >= 10, 1)

    def test_status_follows_the_delay_rule(self):
        source = depth_scale.DepthScaleStateSource(dict(delay_s=1.0))
        self.assertEqual(source.status(5.0), ("wait", None))
        source.add(self.record(5.0, 5.5, 1.3))
        self.assertEqual(source.status(5.0)[0], "wait")
        source.add(self.record(5.0, 6.0, 1.35))
        status, record = source.status(5.0)
        self.assertEqual(status, "ready")
        self.assertAlmostEqual(record.scale, 1.35)
        # A record of another frame past the delay releases an older frame without a state, not a newer one.
        self.assertEqual(source.status(4.8), ("ready", None))
        self.assertEqual(source.status(5.2)[0], "wait")

    def test_keeps_the_newest_record_per_frame(self):
        source = depth_scale.DepthScaleStateSource()
        source.add(self.record(1.0, 2.5, 1.2))
        source.add(self.record(1.0, 2.0, 1.1))   # older update arriving late
        self.assertAlmostEqual(source.status(1.0)[1].scale, 1.2)

    def test_scale_and_fallback(self):
        source = depth_scale.DepthScaleStateSource(dict(fallback_memory=3))
        scale, info = source.scale(1.5, self.record(1.0, 2.0, 1.8, landmarks=4))
        self.assertAlmostEqual(scale, 1.8)
        self.assertEqual(info["source"], "state")
        self.assertFalse(info["observed"])
        scale, info = source.scale(2.0, None)
        self.assertAlmostEqual(scale, 2.4)   # runtime times the recent state / runtime ratio 1.2
        self.assertEqual(info["source"], "fallback")
        empty = depth_scale.DepthScaleStateSource()
        self.assertAlmostEqual(empty.scale(2.0, None)[0], 2.0)


class OfflineReplayTest(unittest.TestCase):
    """The display flow's replay of recorded states over a run file's Depth frames."""

    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.run = self._tmp.name + "/run.vistream.h5"

    def tearDown(self):
        self._tmp.cleanup()

    def write_run(self, times, runtime, valid):
        import h5py

        with h5py.File(self.run, "w") as h5:
            h5.create_dataset("reconstruction/timestamp_camera", data=np.asarray(times, np.float64))
            h5.create_dataset("reconstruction/pose_depth_scale", data=np.asarray(runtime, np.float64))
            h5.create_dataset("reconstruction/pose_depth_scale_valid", data=np.asarray(valid, np.uint8))

    def record(self, t, newest, scale):
        return depth_scale.DepthScaleRecord(t, 1, newest, float(np.log(scale)), scale, 20, True, 1)

    def test_each_frame_takes_the_record_live_at_its_release(self):
        # Run rows out of time order; row 3 has no valid runtime scale and is left out.
        self.write_run([2.0, 1.0, 3.0, 2.5], [2.0, 1.0, 1.0, 9.0], [1, 1, 1, 0])
        records = [self.record(1.0, 1.5, 1.10),   # frame 1.0 not yet 1 s old
                   self.record(1.0, 2.0, 1.20),   # releases frame 1.0 with 1.20
                   self.record(1.0, 2.5, 1.30),   # later update of frame 1.0: too late for the display
                   self.record(2.0, 3.0, 2.40)]   # releases frame 2.0; frame 3.0 never gets a state
        frames = depth_scale.run_frame_states(self.run, records)
        np.testing.assert_array_equal(frames["frame_index"], [1, 0, 2])
        np.testing.assert_allclose(frames["state_scale"][:2], [1.20, 2.40])
        np.testing.assert_array_equal(frames["observed"], [1, 1, 0])
        np.testing.assert_allclose(frames["age"][:2], [1.0, 1.0])
        # Fallback: runtime 1.0 times the median state / runtime ratio of the earlier frames (1.2 and 1.2).
        self.assertAlmostEqual(frames["state_scale"][2], 1.2)

    def test_a_frame_waits_for_its_own_record_of_the_same_update(self):
        # One update publishes both frames' states; the record of frame 2.0 arrives first and already shows the
        # optimizer 1 s past frame 1.0, but frame 1.0 still takes its own record of that update.
        self.write_run([1.0, 2.0], [1.0, 1.0], [1, 1])
        records = [self.record(1.0, 1.5, 1.1), self.record(2.0, 2.0, 1.6), self.record(1.0, 2.0, 1.3)]
        frames = depth_scale.run_frame_states(self.run, records)
        self.assertAlmostEqual(frames["state_scale"][0], 1.3)

    def test_frames_still_waiting_at_the_end_take_their_newest_record(self):
        self.write_run([1.0, 2.0], [1.0, 1.0], [1, 1])
        frames = depth_scale.run_frame_states(self.run, [self.record(1.0, 2.0, 1.5), self.record(2.0, 2.4, 1.7)])
        np.testing.assert_allclose(frames["state_scale"], [1.5, 1.7])
        np.testing.assert_array_equal(frames["observed"], [1, 1])

    def test_held_runtime_scale_joins_the_frame_and_stays_out_of_the_memory(self):
        # The estimator gave no scale to the frames at 1 s (before the first), 3 s and 4 s.
        self.write_run([1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 1.0, 0.0, 0.0, 2.0], [0, 1, 0, 0, 1])
        records = [self.record(2.0, 3.0, 1.2),    # releases frame 2.0: state / runtime 1.2
                   self.record(3.0, 4.0, 1.8)]    # releases frame 3.0, whose runtime scale is held
        plain = depth_scale.run_frame_states(self.run, records)
        np.testing.assert_array_equal(plain["frame_index"], [1, 4])
        self.assertFalse(plain["held"].any())
        frames = depth_scale.run_frame_states(self.run, records, hold_previous=True)
        np.testing.assert_array_equal(frames["frame_index"], [1, 2, 3, 4])
        np.testing.assert_array_equal(frames["held"], [0, 1, 1, 0])
        np.testing.assert_allclose(frames["runtime_scale"], [1.0, 1.0, 1.0, 2.0])
        # 4 s and 5 s fall back with the ratio of frame 2.0 alone: the held frame at 3 s (1.8) added none.
        np.testing.assert_allclose(frames["state_scale"], [1.2, 1.8, 1.2, 2.4])
        np.testing.assert_array_equal(frames["observed"], [1, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
