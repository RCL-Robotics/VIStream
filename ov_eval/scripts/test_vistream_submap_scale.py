"""ScaRF-SLAM submap scale optimization ported to VIStream Depth frames."""

from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import vistream_submap_scale as submap_scale


def definition(**changes):
    return dict(submap_scale.DEFAULT_DEFINITION, **changes)


def wall_run(frames=30, step_m=0.35, distorted_from=15, factor=1.1, epochs=None):
    """A camera translating along x in front of a wall at z = 10 m; Depth of the
    frames from distorted_from on is scaled by factor."""
    height, width = 24, 32
    k = np.array([[20.0, 0, width / 2], [0, 20.0, height / 2], [0, 0, 1]])
    poses = np.repeat(np.eye(4)[None], frames, axis=0)
    poses[:, 0, 3] = step_m * np.arange(frames)
    depth = np.full((frames, height, width), 10.0, np.float32)
    depth[distorted_from:] *= factor
    return dict(
        frame_index=np.arange(frames),
        timestamp_camera=0.4 * np.arange(frames),
        epoch=np.zeros(frames, np.int64) if epochs is None else np.asarray(epochs),
        depth=depth,
        confidence=np.ones_like(depth),
        intrinsics=np.repeat(k[None], frames, axis=0),
        T_G_C=poses,
        runtime_scale=np.ones(frames),
    )


class SubmapScaleTests(unittest.TestCase):
    def test_submaps_follow_scarf_keyframes(self):
        run = wall_run()
        d = definition()
        selected = submap_scale.keyframes(run, d)
        np.testing.assert_array_equal(selected, np.arange(30))
        maps = submap_scale.submaps(run, selected, d)
        self.assertEqual([m["start"] for m in maps], [0, 5, 10, 15, 20, 25])
        self.assertEqual(maps[-1]["end"], 30)

    def test_short_moves_are_not_keyframes(self):
        run = wall_run(step_m=0.11)
        selected = submap_scale.keyframes(run, definition())
        # 0.11 m per 0.4 s: every third frame reaches 0.3 m.
        np.testing.assert_array_equal(selected[:4], [0, 3, 6, 9])

    def test_epochs_split_submaps(self):
        run = wall_run(epochs=[0] * 12 + [1] * 18)
        d = definition()
        maps = submap_scale.submaps(run, submap_scale.keyframes(run, d), d)
        self.assertEqual([m["start"] for m in maps], [0, 5, 10, 12, 17, 22, 27])
        edges = submap_scale.links(run, maps, submap_scale.Associator(run, d), d)
        self.assertNotIn((2, 3), {(a, b) for a, b, *_ in edges})

    def test_a_scale_step_between_submaps_is_removed(self):
        run = wall_run()
        sigma, submap, record = submap_scale.correct(run, definition())
        corrected = run["depth"][:, 0, 0] * sigma
        # The step of 10 % becomes a constant scale over the whole run.
        self.assertLess(np.ptp(corrected) / np.median(corrected), 0.01)
        self.assertEqual(record["submaps"], 6)
        self.assertEqual(record["adjacent_links"], 20)
        np.testing.assert_array_equal(submap, np.repeat(np.arange(6), 5))

    def test_consistent_scales_stay_put(self):
        run = wall_run(factor=1.0)
        sigma, _, _ = submap_scale.correct(run, definition(final_global=False))
        np.testing.assert_allclose(sigma, 1.0, atol=1e-6)

    def test_load_run_keeps_scaled_frames_in_time_order(self):
        run = wall_run(frames=4, factor=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.vistream.h5"
            order = [2, 0, 3, 1]
            with h5py.File(path, "w") as h5:
                rec = h5.create_group("reconstruction")
                rec["depth_model"] = run["depth"][order] / 2
                rec["confidence"] = run["confidence"][order]
                rec["intrinsics"] = run["intrinsics"][order]
                rec["T_G_C"] = run["T_G_C"][order]
                rec["timestamp_camera"] = run["timestamp_camera"][order]
                rec["pose_depth_scale"] = np.array([2.0, 2.0, np.nan, 2.0])
                rec["pose_depth_scale_valid"] = np.array([1, 1, 1, 0], np.uint8)
                policy = h5.create_group("pose_depth_scale")
                policy["timestamp_camera"] = run["timestamp_camera"]
                policy["model_session_epoch"] = np.array([5, 5, 6, 6], np.uint32)
            loaded = submap_scale.load_run(path)
        # Row 2 has no finite scale and row 3 none at all.
        np.testing.assert_array_equal(loaded["frame_index"], [1, 0])
        np.testing.assert_array_equal(loaded["epoch"], [5, 6])
        np.testing.assert_allclose(loaded["depth"], 10.0)
        self.assertFalse(loaded["held"].any())

    def test_load_run_holds_the_scale_of_frames_without_a_record(self):
        run = wall_run(frames=6, factor=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.vistream.h5"
            with h5py.File(path, "w") as h5:
                rec = h5.create_group("reconstruction")
                rec["depth_model"] = run["depth"] / 2
                rec["confidence"] = run["confidence"]
                rec["intrinsics"] = run["intrinsics"]
                rec["T_G_C"] = run["T_G_C"]
                rec["timestamp_camera"] = run["timestamp_camera"]
                rec["pose_depth_scale"] = np.array([np.nan, 2.0, np.nan, np.nan, 2.0, np.nan])
                rec["pose_depth_scale_valid"] = np.array([0, 1, 0, 0, 1, 0], np.uint8)
                # Records for rows 1 and 4 only; row 4 opens model session 6.
                policy = h5.create_group("pose_depth_scale")
                policy["timestamp_camera"] = run["timestamp_camera"][[1, 4]]
                policy["model_session_epoch"] = np.array([5, 6], np.uint32)
            plain = submap_scale.load_run(path)
            loaded = submap_scale.load_run(path, hold_previous=True)
        np.testing.assert_array_equal(plain["frame_index"], [1, 4])
        # Rows 2 and 3 lie between the records of two sessions and may belong to the later one, so they
        # stay out; row 5 follows the last record and holds its scale in its session.
        np.testing.assert_array_equal(loaded["frame_index"], [1, 4, 5])
        np.testing.assert_array_equal(loaded["held"], [0, 0, 1])
        np.testing.assert_array_equal(loaded["epoch"], [5, 6, 6])
        np.testing.assert_allclose(loaded["depth"], 10.0)

    def test_definitions_are_checked(self):
        for bad in (
            dict(definition(), type="other"),
            dict(definition(), final_global=1),
            dict(definition(), keyframes_per_submap=0),
            dict(definition(), iterations=True),
            dict(definition(), huber_log=-1.0),
            dict(definition(), extra=1),
            {k: v for k, v in definition().items() if k != "depth_gate"},
        ):
            with self.assertRaises(ValueError):
                submap_scale.validate_definition(bad)
        submap_scale.validate_definition(dict(definition(), name="submap_scale"))


if __name__ == "__main__":
    unittest.main()
