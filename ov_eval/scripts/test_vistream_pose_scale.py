"""Behavior checks for the runtime Pose-derived Depth scale of reconstruction."""

import copy
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import vistream_pose_scale as shared

RUNTIME_SCHEMA = (
    "vistream.pose-depth-scale.v1:timestamp_camera,model_session_epoch,window_intervals,"
    "minimum_vio_displacement_m,step_available,vio_displacement_m,model_displacement,"
    "step_admissible,window_admissible_steps,window_scale,applied_scale,applied_valid,"
    "decision"
)


def write_runtime_scale(h5, scales, valid, window=10, minimum=0.05):
    """Store runtime scales as package_vistream_run.py does (one record per row here).

    Records follow reconstruction/timestamp_camera when its length matches.
    """
    scales = np.asarray(scales, dtype=np.float64)
    valid = np.asarray(valid, dtype=np.uint8)
    rec = h5.require_group("reconstruction")
    rec["pose_depth_scale"], rec["pose_depth_scale_valid"] = scales, valid
    group = h5.create_group("pose_depth_scale")
    group.attrs["schema"] = RUNTIME_SCHEMA
    group.attrs["window_intervals"] = np.uint32(window)
    group.attrs["minimum_vio_displacement_m"] = minimum
    group.attrs["decision_names"] = (
        "no_previous_pair,accepted,no_admissible_step,out_of_order,invalid_input"
    )
    group.attrs["definition"] = "Runtime causal path-length window (test fixture)."
    count, first = len(scales), np.arange(len(scales)) == 0
    times = rec["timestamp_camera"][:] if "timestamp_camera" in rec else []
    applied = np.where(valid == 1, scales, np.nan)
    columns = {
        "timestamp_camera": times if len(times) == count else np.arange(count, dtype=float),
        "model_session_epoch": np.full(count, 7, dtype=np.uint32),
        "step_available": (~first).astype(np.uint8),
        "vio_displacement_m": np.where(first, np.nan, 0.1),
        "model_displacement": np.where(first, np.nan, 0.05),
        "step_admissible": (~first).astype(np.uint8),
        "window_admissible_steps": np.minimum(np.arange(count), window).astype(np.uint32),
        "window_scale": applied,
        "applied_scale": applied,
        "applied_valid": valid,
        "decision": np.where(first, 0, np.where(valid == 1, 1, 2)).astype(np.uint8),
    }
    for name, values in columns.items():
        group[name] = values


def poses_from_displacements(vio_distances, hs_distances):
    count = len(vio_distances) + 1
    hs = np.tile(np.eye(4), (count, 1, 1))
    vio = hs.copy()
    hs[:, 0, 3] = np.r_[0.0, np.cumsum(hs_distances)]
    vio[:, 0, 3] = np.r_[0.0, np.cumsum(vio_distances)]
    return dict(
        T_hs=hs,
        T_vio=vio,
        timestamps_camera=np.arange(count, dtype=float),
        model_indices=np.arange(9, 9 + count),
    )


def pose_sidecar(count=3):
    hs = np.tile(np.eye(4), (count, 1, 1))
    vio = hs.copy()
    hs[:, 0, 3] = 0.5 * np.arange(count)
    vio[:, 0, 3] = np.arange(count, dtype=float)
    return dict(
        T_hs=hs,
        T_vio=vio,
        timestamps_camera=np.arange(count, dtype=float),
        model_indices=np.arange(9, 9 + count),
    )


class MaterializeTests(unittest.TestCase):
    def test_materialize_scales_local_depth_and_preserves_metric_translation(self):
        pose = np.array([[0, -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 30], [0, 0, 0, 1.0]])
        rays = np.array([[1.0, 0, 1], [0, 1.0, 1]])
        points = shared.materialize(rays, np.array([2.0, 4.0]), 3.0, pose)
        np.testing.assert_array_equal(points, [[10, 26, 36], [-2, 20, 42]])
        self.assertEqual(points.dtype, np.float32)
        self.assertEqual(
            shared.materialize(rays[:0], np.empty(0), 3, pose).shape, (0, 3)
        )


class PoseSidecarValidationTests(unittest.TestCase):
    def test_validates_without_modifying_inputs(self):
        poses = pose_sidecar()
        poses["timestamps_imu"] = poses["timestamps_camera"] + 0.01
        original = copy.deepcopy(poses)
        self.assertIsNone(shared.validate_pose_sidecar(poses))
        for name in poses:
            np.testing.assert_array_equal(poses[name], original[name])

    def test_rejects_wrong_shape_clock_and_nonrigid_poses(self):
        original = pose_sidecar()
        mutations = [
            ("timestamps_camera", np.array([0.0, np.nan, 2])),
            ("timestamps_camera", np.array([0.0, 1, 1])),
            ("model_indices", np.array([0, 1, 3])),
            ("model_indices", np.array([0.0, 1.0, 2.0])),
            ("timestamps_imu", np.array([0.0, 1])),
            ("T_hs", np.tile(np.eye(4), (2, 1, 1))),
        ]
        for name, value in mutations:
            with self.subTest(name=name), self.assertRaises(ValueError):
                shared.validate_pose_sidecar({**original, name: value})
        for name in ("T_vio", "T_hs"):
            for row, column, value in [
                (0, 3, np.nan),
                (3, 0, 1),
                (0, 0, -1),
                (0, 0, 2),
            ]:
                poses = copy.deepcopy(original)
                poses[name][1, row, column] = value
                with self.subTest(name=name, value=value), self.assertRaises(
                    ValueError
                ):
                    shared.validate_pose_sidecar(poses)


class RuntimeScaleTests(unittest.TestCase):
    """The per-Depth-frame scale packaged in the run HDF5 by the estimator."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "run.h5"

    def write(self, scales, valid, rows=5):
        with h5py.File(self.path, "w") as h5:
            h5.create_group("reconstruction")["timestamp_camera"] = 100 + np.arange(
                rows
            ) * 0.2
            write_runtime_scale(h5, scales, valid)

    def load(self, function=shared.runtime_frame_scales):
        with h5py.File(self.path, "r") as h5:
            return function(h5)

    def test_valid_scales_are_unchanged_and_invalid_rows_are_nan(self):
        # Stored values of invalid rows, even nonpositive ones, are never used.
        self.write([7.0, 1.25, 0.5, -3.0, 2.0], [0, 1, 1, 0, 1])
        scales, policy = self.load()
        self.assertEqual(scales.dtype, np.float64)
        np.testing.assert_array_equal(scales, [np.nan, 1.25, 0.5, np.nan, 2.0])
        self.assertEqual(
            policy,
            {
                "schema": RUNTIME_SCHEMA,
                "window_intervals": 10,
                "minimum_vio_displacement_m": 0.05,
                "definition": "Runtime causal path-length window (test fixture).",
            },
        )
        self.assertIs(type(policy["window_intervals"]), int)

    def test_shapes_and_validity_masks_are_checked(self):
        cases = [
            ([1.0] * 4, [1] * 4, 5, "one value per Depth row"),
            ([1.0] * 5, [1] * 5, 4, "one value per Depth row"),
            ([1.0] * 5, [1, 1, 2, 1, 1], 5, "0/1 valid mask"),
        ]
        for scales, valid, rows, message in cases:
            with self.subTest(message=message, rows=rows):
                self.write(scales, valid, rows)
                with self.assertRaisesRegex(ValueError, message):
                    self.load()
        self.write([1.0] * 5, [1] * 5)
        with h5py.File(self.path, "a") as h5:
            del h5["reconstruction/pose_depth_scale_valid"]
            h5["reconstruction/pose_depth_scale_valid"] = np.ones((5, 1), np.uint8)
        with self.assertRaisesRegex(ValueError, "one value per Depth row"):
            self.load()

    def test_nonpositive_or_nonfinite_valid_entries_are_rejected(self):
        for bad in (0.0, -1.0, np.inf, np.nan):
            with self.subTest(bad=bad):
                self.write([1.0, bad, 1.0, 1.0, 1.0], [1] * 5)
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    self.load()

    def test_missing_runtime_data_and_invalid_policies_are_rejected(self):
        # No runtime scale at all, or no reconstruction.
        for with_reconstruction in (True, False):
            with self.subTest(with_reconstruction=with_reconstruction):
                with h5py.File(self.path, "w") as h5:
                    if with_reconstruction:
                        group = h5.create_group("reconstruction")
                        group["timestamp_camera"] = np.arange(3.0)
                with self.assertRaisesRegex(ValueError, shared.MISSING_RUNTIME_SCALE):
                    self.load()
        self.write([1.0] * 5, [1] * 5)
        with h5py.File(self.path, "a") as h5:
            del h5["reconstruction/pose_depth_scale"]
        with self.assertRaisesRegex(ValueError, shared.MISSING_RUNTIME_SCALE):
            self.load()
        for name, message in (
            ("pose_depth_scale", "lacks the packaged /pose_depth_scale policy group"),
            ("reconstruction/pose_depth_scale_valid", "lacks pose_depth_scale_valid"),
        ):
            with self.subTest(name=name):
                self.write([1.0] * 5, [1] * 5)
                with h5py.File(self.path, "a") as h5:
                    del h5[name]
                with self.assertRaisesRegex(ValueError, message):
                    self.load()
        for name, value, message in [
            ("schema", "vistream.pose-depth-scale.v2:x", "unsupported"),
            ("window_intervals", np.uint32(0), "positive integer"),
            ("window_intervals", 2.5, "positive integer"),
            ("minimum_vio_displacement_m", 0.0, "finite and positive"),
            ("minimum_vio_displacement_m", np.nan, "finite and positive"),
            ("schema", None, "lacks the schema attribute"),
        ]:
            with self.subTest(name=name, value=value):
                self.write([1.0] * 5, [1] * 5)
                with h5py.File(self.path, "a") as h5:
                    attrs = h5["pose_depth_scale"].attrs
                    if value is None:
                        del attrs[name]
                    else:
                        attrs[name] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.load()

    def test_history_rows_decode_the_packaged_records(self):
        self.write([np.nan, 1.25, -1.0], [0, 1, 0], rows=3)
        history = self.load(shared.runtime_scale_history)
        self.assertEqual(len(history), 3)
        self.assertEqual(
            list(history[0]), ["record_index"] + list(shared.RUNTIME_HISTORY_COLUMNS)
        )
        self.assertEqual(
            [row["decision"] for row in history],
            ["no_previous_pair", "accepted", "no_admissible_step"],
        )
        self.assertEqual([row["record_index"] for row in history], [0, 1, 2])
        self.assertIsNone(history[0]["vio_displacement_m"])
        self.assertIsNone(history[2]["applied_scale"])
        self.assertEqual(history[1]["applied_scale"], 1.25)
        self.assertEqual(history[1]["applied_valid"], 1)
        self.assertEqual(history[1]["model_session_epoch"], 7)
        self.assertAlmostEqual(history[2]["timestamp_camera"], 100.4)
        with h5py.File(self.path, "a") as h5:
            h5["pose_depth_scale/decision"][1] = 5
        with self.assertRaisesRegex(ValueError, "unknown decision"):
            self.load(shared.runtime_scale_history)
        with h5py.File(self.path, "a") as h5:
            del h5["pose_depth_scale/decision"]
            h5["pose_depth_scale/decision"] = np.array([0, -1, 2], dtype=np.int8)
        with self.assertRaisesRegex(ValueError, "unknown decision"):
            self.load(shared.runtime_scale_history)
        with h5py.File(self.path, "a") as h5:
            del h5["pose_depth_scale"]
        with self.assertRaisesRegex(ValueError, "no packaged runtime"):
            self.load(shared.runtime_scale_history)

    def test_configuration_names_and_compares_the_scale_policy(self):
        # The runtime scale is the only source; scale.source may restate it.
        self.assertEqual(shared.scale_source({}), "runtime")
        self.assertEqual(shared.scale_source({"source": "runtime"}), "runtime")
        for source in ("poses", "model", None, ["runtime"]):
            with self.subTest(source=source), self.assertRaisesRegex(
                ValueError, "scale.source must be runtime"
            ):
                shared.scale_source({"source": source})
        self.assertEqual(
            shared.scale_policy({"timestamp_tolerance_s": 1}), {"source": "runtime"}
        )
        self.assertEqual(
            shared.scale_policy({"source": "runtime", "window_intervals": 10}),
            {"source": "runtime"},
        )
        # Pose-window keys restate the run's packaged policy and never replace it.
        policy = {"window_intervals": 10, "minimum_vio_displacement_m": 0.05}
        shared.check_runtime_configuration({"source": "runtime"}, policy)
        shared.check_runtime_configuration(dict(policy, source="runtime"), policy)
        shared.check_runtime_configuration(dict(policy), policy)
        for key, value in (("window_intervals", 5), ("minimum_vio_displacement_m", 0.1)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                shared.check_runtime_configuration({key: value}, policy)


def write_held_run(path, times, scales, record_rows, sessions):
    """A run file whose estimator gave a scale record only to ``record_rows``.

    ``scales`` holds NaN for a row without a valid scale; ``sessions`` names the
    model session of each record. The other rows have Depth but no record, as
    the frames of a dropped Depth answer.
    """
    scales = np.asarray(scales, dtype=np.float64)
    valid = np.isfinite(scales)
    with h5py.File(path, "w") as h5:
        h5.create_group("reconstruction")["timestamp_camera"] = np.asarray(times, float)
        write_runtime_scale(h5, np.where(valid, scales, 0.0), valid)
        group = h5["pose_depth_scale"]
        rows = np.asarray(record_rows, dtype=int)
        for name in list(group):
            values = group[name][:][rows]
            del group[name]
            group[name] = values
        del group["model_session_epoch"]
        group["model_session_epoch"] = np.asarray(sessions, dtype=np.uint32)


class HoldPreviousScaleTests(unittest.TestCase):
    """Depth frames the estimator left without a scale take an earlier frame's."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "run.h5"

    def test_rows_take_the_newest_earlier_scale_and_leading_rows_stay_out(self):
        nan = np.nan
        scales, held = shared.hold_previous_scale(
            np.arange(7.0), [nan, 2.0, nan, nan, 3.0, nan, 4.0]
        )
        np.testing.assert_array_equal(scales, [nan, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0])
        np.testing.assert_array_equal(held, [0, 0, 1, 1, 0, 1, 0])
        # Time decides, not the row order.
        scales, held = shared.hold_previous_scale([3.0, 1.0, 2.0], [nan, 5.0, nan])
        np.testing.assert_array_equal(scales, [5.0, 5.0, 5.0])
        np.testing.assert_array_equal(held, [1, 0, 1])
        with self.assertRaisesRegex(ValueError, "one time and one scale"):
            shared.hold_previous_scale([0.0, 1.0], [1.0])

    def test_a_scale_is_held_only_inside_its_model_session(self):
        nan = np.nan
        scales, held = shared.hold_previous_scale(
            np.arange(6.0), [2.0, nan, nan, 3.0, nan, nan], [7, 7, 8, 8, 8, 7]
        )
        np.testing.assert_array_equal(scales, [2.0, 2.0, nan, 3.0, 3.0, 2.0])
        np.testing.assert_array_equal(held, [0, 1, 0, 0, 1, 1])

    def test_run_rows_hold_within_the_session_their_records_bound(self):
        nan = np.nan
        times = 100 + 0.2 * np.arange(10)
        #        row: 0    1    2    3    4    5    6    7    8    9
        scales = [nan, 0.8, nan, nan, 0.9, nan, nan, 1.5, nan, nan]
        # Records: rows 0 (invalid), 1, 4 in session 7; row 6 (invalid) and 7 in session 8.
        write_held_run(self.path, times, scales, [0, 1, 4, 6, 7], [7, 7, 7, 8, 8])
        with h5py.File(self.path, "r") as h5:
            plain, policy = shared.runtime_frame_scales(h5)
            with_hold, hold_policy = shared.runtime_frame_scales(h5, True)
            held = shared.runtime_held_rows(h5, with_hold)
            sessions = shared.runtime_row_sessions(h5, times)
            rows = shared.runtime_scale_rows(h5, True)
            plain_rows = shared.runtime_scale_rows(h5)
        np.testing.assert_array_equal(plain, scales)
        self.assertEqual(policy, hold_policy)
        np.testing.assert_array_equal(sessions, [7, 7, 7, 7, 7, 8, 8, 8, 8, 8])
        # Row 0 precedes the first scale; rows 2 and 3 lie inside session 7; row 5
        # may already belong to session 8, whose first scale comes later; rows 8
        # and 9 follow the last record and stay in its session.
        np.testing.assert_array_equal(
            with_hold, [nan, 0.8, 0.8, 0.8, 0.9, nan, nan, 1.5, 1.5, 1.5]
        )
        np.testing.assert_array_equal(held, [0, 0, 1, 1, 0, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(rows[0], [1, 2, 3, 4, 7, 8, 9])
        np.testing.assert_array_equal(rows[1], times[rows[0]])
        np.testing.assert_array_equal(rows[2], [0.8, 0.8, 0.8, 0.9, 1.5, 1.5, 1.5])
        np.testing.assert_array_equal(rows[3], [0, 1, 1, 0, 0, 1, 1])
        np.testing.assert_array_equal(plain_rows[0], [1, 4, 7])
        np.testing.assert_array_equal(plain_rows[2], [0.8, 0.9, 1.5])
        self.assertFalse(plain_rows[3].any())

    def test_the_option_names_its_policy(self):
        self.assertFalse(shared.hold_previous_configured({}))
        self.assertTrue(shared.hold_previous_configured({"hold_previous": True}))
        self.assertEqual(
            shared.scale_policy({"hold_previous": True}),
            {"source": "runtime", "hold_previous": True},
        )
        self.assertEqual(
            shared.scale_policy({"hold_previous": False}), {"source": "runtime"}
        )
        with self.assertRaisesRegex(ValueError, "must be true or false"):
            shared.hold_previous_configured({"hold_previous": 1})


if __name__ == "__main__":
    unittest.main()
