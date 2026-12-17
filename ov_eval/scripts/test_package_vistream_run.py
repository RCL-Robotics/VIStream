#!/usr/bin/env python3

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


SCRIPT = Path(__file__).with_name("package_vistream_run.py")
SPEC = importlib.util.spec_from_file_location("package_vistream_run", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

EVALUATOR_SCRIPT = Path(__file__).with_name("evaluate_vistream_reconstruction.py")
EVALUATOR_SPEC = importlib.util.spec_from_file_location(
    "evaluate_vistream_reconstruction_for_packaging_test", EVALUATOR_SCRIPT
)
EVALUATOR = importlib.util.module_from_spec(EVALUATOR_SPEC)
sys.modules[EVALUATOR_SPEC.name] = EVALUATOR
EVALUATOR_SPEC.loader.exec_module(EVALUATOR)


def tracking_record(timestamp, scale, translation=(0.0, 0.0, 0.0)):
    pose = np.eye(4)
    pose[:3, 3] = translation
    return MODULE.TrackingRecord(
        timestamp_camera=timestamp,
        timestamp_imu=timestamp + 0.01,
        q_GtoI_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
        p_IinG_m=np.asarray(translation, dtype=np.float64),
        v_IinG_mps=np.zeros(3),
        bg_radps=np.zeros(3),
        ba_mps2=np.zeros(3),
        model_to_metric=scale,
        model_to_metric_valid=True,
        T_G_C=pose,
    )


class MessageParsingTest(unittest.TestCase):
    def test_runtime_trajectory_timestamps_define_tracking_evaluation_population(self):
        text = """
# Est Traj
2.01000 0 0 0 0 0 0 1
3.01000 1 0 0 0 0 0 1
"""
        timestamps = MODULE.parse_estimate_trajectory_timestamps(text)
        np.testing.assert_allclose(timestamps, [2.01, 3.01])
        mask = MODULE.tracking_evaluation_mask(
            [
                tracking_record(1.0, 1.0),
                tracking_record(2.0, 1.0),
                tracking_record(3.0, 1.0),
            ],
            timestamps,
        )
        np.testing.assert_array_equal(mask, [0, 1, 1])

    def test_output_state_v1_is_parsed(self):
        data = np.zeros(36)
        data[0] = 1.25
        data[1] = 1.26
        data[5] = 1.0
        data[18] = 2.5
        data[19] = 1.0
        data[20:36] = np.eye(4).reshape(-1)
        message = SimpleNamespace(
            data=data.tolist(),
            layout=SimpleNamespace(
                dim=[
                    SimpleNamespace(
                        label=MODULE.OUTPUT_STATE_SCHEMA_LABEL,
                        size=MODULE.OUTPUT_STATE_SIZE,
                        stride=MODULE.OUTPUT_STATE_SIZE,
                    )
                ],
                data_offset=0,
            ),
        )
        record = MODULE.parse_output_state_message(message)
        self.assertEqual(record.timestamp_camera, 1.25)
        self.assertEqual(record.timestamp_imu, 1.26)
        self.assertEqual(record.model_to_metric, 2.5)
        self.assertTrue(record.model_to_metric_valid)
        np.testing.assert_array_equal(record.T_G_C, np.eye(4))

    def test_output_state_rejects_an_unknown_layout(self):
        message = SimpleNamespace(
            data=np.zeros(36),
            layout=SimpleNamespace(dim=[SimpleNamespace(label="unknown")]),
        )
        with self.assertRaisesRegex(ValueError, "schema label"):
            MODULE.parse_output_state_message(message)

    def test_output_state_rejects_mismatched_layout_size(self):
        message = SimpleNamespace(
            data=np.zeros(36),
            layout=SimpleNamespace(
                dim=[
                    SimpleNamespace(
                        label=MODULE.OUTPUT_STATE_SCHEMA_LABEL,
                        size=35,
                        stride=36,
                    )
                ],
                data_offset=0,
            ),
        )
        with self.assertRaisesRegex(ValueError, "size/stride"):
            MODULE.parse_output_state_message(message)

    def test_model_pose_message_extracts_intrinsics(self):
        values = [
            4.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            100.0,
            110.0,
            20.0,
            30.0,
        ]
        records = MODULE.parse_model_pose_message(SimpleNamespace(data=values))
        self.assertEqual(len(records), 1)
        np.testing.assert_array_equal(
            records[0].intrinsics,
            [[100.0, 0.0, 20.0], [0.0, 110.0, 30.0], [0.0, 0.0, 1.0]],
        )

    def test_depth_message_respects_row_padding(self):
        image = np.array(
            [[[1.0, 0.1], [2.0, 0.2]], [[3.0, 0.3], [4.0, 0.4]]], dtype="<f4"
        )
        padding = b"12345678"
        raw = image[0].tobytes() + padding + image[1].tobytes() + padding
        message = SimpleNamespace(
            encoding="32FC2",
            height=2,
            width=2,
            step=24,
            data=raw,
            is_bigendian=False,
            header=SimpleNamespace(stamp=1.5, frame_id="cam0"),
        )
        record = MODULE.parse_depth_message(message)
        np.testing.assert_allclose(record.depth_model, [[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(record.confidence, [[0.1, 0.2], [0.3, 0.4]])

    def test_depth_message_accepts_tagged_model_session(self):
        image = np.array([[[1.0, 0.4], [2.0, 0.8]]], dtype="<f4")
        message = SimpleNamespace(
            encoding="32FC2",
            height=1,
            width=2,
            step=16,
            data=image.tobytes(),
            is_bigendian=False,
            header=SimpleNamespace(
                stamp=1.5, frame_id="cam7;session=4294967295"
            ),
        )

        record = MODULE.parse_depth_message(message)

        self.assertEqual(record.camera_id, 7)
        np.testing.assert_allclose(record.depth_model, [[1.0, 2.0]])
        np.testing.assert_allclose(record.confidence, [[0.4, 0.8]])

    def test_depth_message_rejects_invalid_model_session_tag(self):
        message = SimpleNamespace(
            encoding="32FC1",
            height=1,
            width=1,
            step=4,
            data=np.array([[1.0]], dtype="<f4").tobytes(),
            is_bigendian=False,
            header=SimpleNamespace(
                stamp=1.5, frame_id="cam0;session=4294967296"
            ),
        )

        with self.assertRaisesRegex(ValueError, "session exceeds uint32"):
            MODULE.parse_depth_message(message)


@unittest.skipUnless(
    importlib.util.find_spec("h5py") is not None, "h5py is unavailable"
)
class ArtifactWriterTest(unittest.TestCase):
    def test_writer_creates_one_depth_only_continuous_artifact(self):
        import h5py

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initialization = root / "estimate.txt"
            manifest = root / "run_manifest.env"
            output = root / "run.vistream.h5"
            initialization.write_text(
                "# Est Traj\n"
                "1.01000 0 0 0 0 0 0 1\n"
                "2.01000 0 0 0 0 0 0 1\n",
                encoding="utf-8",
            )
            manifest.write_text("status=complete\n", encoding="utf-8")
            tracking = [
                tracking_record(1.0, 2.0),
                tracking_record(2.0, 3.0, (10.0, 0.0, 0.0)),
            ]
            intrinsics = np.eye(3)
            model_frames = [
                MODULE.ModelFrameRecord(1.0, intrinsics, 0),
                MODULE.ModelFrameRecord(2.0, intrinsics, 0),
            ]
            depth = [
                MODULE.DepthRecord(
                    1.0,
                    np.ones((1, 1), dtype=np.float32),
                    np.ones((1, 1), dtype=np.float32),
                    0,
                ),
                MODULE.DepthRecord(
                    2.0,
                    np.ones((1, 1), dtype=np.float32),
                    np.ones((1, 1), dtype=np.float32),
                    0,
                ),
            ]
            summary = MODULE.write_artifact(
                output,
                initialization,
                manifest,
                tracking,
                model_frames,
                iter(depth),
            )
            self.assertEqual(
                summary,
                {
                    "tracking_records": 2,
                    "tracking_evaluation_records": 2,
                    "depth_frames": 2,
                    "source_depth_messages": 2,
                    "skipped_unposed_depth_frames": 0,
                    "duplicate_depth_updates": 0,
                },
            )
            with h5py.File(str(output), "r") as handle:
                self.assertEqual(handle.attrs["schema_name"], MODULE.RUN_SCHEMA_NAME)
                self.assertIn("initialization/summary_text", handle)
                self.assertIn("tracking/model_to_metric", handle)
                self.assertIn("tracking/timestamp_imu", handle)
                np.testing.assert_array_equal(
                    handle["tracking/evaluation_eligible"][:], [1, 1]
                )
                self.assertIn("reconstruction/depth_model", handle)
                self.assertNotIn("pointcloud", handle["reconstruction"])
                self.assertNotIn("accepted", handle["reconstruction"])
                self.assertNotIn("chunk_id", handle["tracking"])
                self.assertEqual(
                    int(handle["reconstruction"].attrs["chunk_partitioned"]), 0
                )
                np.testing.assert_allclose(
                    handle["tracking/model_to_metric"][:], [2.0, 3.0]
                )

            materialized = EVALUATOR.materialize_artifact(output)
            np.testing.assert_allclose(
                materialized.points_m,
                [[0.0, 0.0, 3.0], [10.0, 0.0, 3.0]],
            )

    def test_duplicate_tracking_timestamp_keeps_last_optimizer_value(self):
        records = MODULE.deduplicate_tracking(
            [tracking_record(1.0, 1.5), tracking_record(1.0, 2.5)]
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].model_to_metric, 2.5)

    def test_writer_skips_rejected_attempt_depth_and_updates_duplicates(self):
        import h5py

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initialization = root / "estimate.txt"
            output = root / "run.vistream.h5"
            initialization.write_text("# Est Traj\n", encoding="utf-8")
            summary = MODULE.write_artifact(
                output,
                initialization,
                None,
                [tracking_record(2.0, 3.0)],
                [
                    MODULE.ModelFrameRecord(1.0, np.eye(3), 0),
                    MODULE.ModelFrameRecord(2.0, np.eye(3), 0),
                ],
                [
                    MODULE.DepthRecord(1.0, np.ones((1, 1)), np.ones((1, 1)), 0),
                    MODULE.DepthRecord(2.0, np.ones((1, 1)), np.ones((1, 1)), 0),
                    MODULE.DepthRecord(2.0, 4.0 * np.ones((1, 1)), np.ones((1, 1)), 0),
                ],
                tracking_evaluation_timestamps_imu=[2.01],
            )
            self.assertEqual(summary["depth_frames"], 1)
            self.assertEqual(summary["source_depth_messages"], 3)
            self.assertEqual(summary["skipped_unposed_depth_frames"], 1)
            self.assertEqual(summary["duplicate_depth_updates"], 1)
            with h5py.File(str(output), "r") as handle:
                reconstruction = handle["reconstruction"]
                np.testing.assert_allclose(reconstruction["depth_model"][:], [[[4.0]]])
                self.assertEqual(
                    int(reconstruction.attrs["skipped_depth_without_tracking_pose"]),
                    1,
                )
                self.assertEqual(
                    int(reconstruction.attrs["duplicate_depth_update_count"]), 1
                )

    def test_writer_rejects_pose_association_outside_tolerance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initialization = root / "estimate.txt"
            output = root / "run.vistream.h5"
            initialization.write_text("# Est Traj\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "associated tracking poses"):
                MODULE.write_artifact(
                    output,
                    initialization,
                    None,
                    [tracking_record(1.0, 2.0)],
                    [MODULE.ModelFrameRecord(2.0, np.eye(3), 0)],
                    [MODULE.DepthRecord(2.0, np.ones((1, 1)), np.ones((1, 1)), 0)],
                    pose_tolerance_s=1.0e-6,
                    tracking_evaluation_timestamps_imu=[1.01],
                )
            self.assertFalse(output.exists())


def pose_depth_scale_message(values, label=None, size=None):
    size = MODULE.POSE_DEPTH_SCALE_SIZE if size is None else size
    return SimpleNamespace(
        data=list(values),
        layout=SimpleNamespace(
            dim=[
                SimpleNamespace(
                    label=MODULE.POSE_DEPTH_SCALE_SCHEMA_LABEL if label is None else label,
                    size=size,
                    stride=size,
                )
            ],
            data_offset=0,
        ),
    )


def pose_depth_scale_values(timestamp, scale, decision=1, valid=1.0):
    nan = float("nan")
    window_scale = scale if decision == 1 else nan
    return [timestamp, 4.0, 10.0, 0.05, 1.0, 0.4, 0.2, 1.0, 3.0, window_scale, scale, valid, float(decision)]


class PoseDepthScaleTest(unittest.TestCase):
    def test_runtime_record_is_parsed(self):
        record = MODULE.parse_pose_depth_scale_message(
            pose_depth_scale_message(pose_depth_scale_values(1.5, 2.0))
        )
        self.assertEqual(record.timestamp_camera, 1.5)
        self.assertEqual(record.model_session_epoch, 4)
        self.assertEqual(record.window_intervals, 10)
        self.assertEqual(MODULE.POSE_DEPTH_SCALE_DECISIONS[record.decision], "accepted")
        self.assertTrue(record.applied_valid)
        self.assertEqual(record.applied_scale, 2.0)

    def test_runtime_record_rejects_unknown_layout_and_inconsistent_values(self):
        with self.assertRaisesRegex(ValueError, "schema label"):
            MODULE.parse_pose_depth_scale_message(
                pose_depth_scale_message(pose_depth_scale_values(1.0, 2.0), label="unknown")
            )
        with self.assertRaisesRegex(ValueError, "contain 13"):
            MODULE.parse_pose_depth_scale_message(
                pose_depth_scale_message(pose_depth_scale_values(1.0, 2.0)[:12], size=12)
            )
        values = pose_depth_scale_values(1.0, 2.0)
        values[9] = 1.9
        with self.assertRaisesRegex(ValueError, "accepted"):
            MODULE.parse_pose_depth_scale_message(pose_depth_scale_message(values))
        values = pose_depth_scale_values(1.0, float("nan"), decision=2, valid=1.0)
        with self.assertRaisesRegex(ValueError, "valid applied"):
            MODULE.parse_pose_depth_scale_message(pose_depth_scale_message(values))
        values = pose_depth_scale_values(1.0, 2.0)
        values[12] = 9.0
        with self.assertRaisesRegex(ValueError, "decision"):
            MODULE.parse_pose_depth_scale_message(pose_depth_scale_message(values))

    def test_writer_stores_records_and_aligns_frame_scales(self):
        import h5py

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initialization = root / "estimate.txt"
            output = root / "run.vistream.h5"
            initialization.write_text(
                "# Est Traj\n"
                "1.01000 0 0 0 0 0 0 1\n2.01000 0 0 0 0 0 0 1\n3.01000 0 0 0 0 0 0 1\n",
                encoding="utf-8",
            )
            tracking = [tracking_record(t, 2.0) for t in (1.0, 2.0, 3.0)]
            model_frames = [MODULE.ModelFrameRecord(t, np.eye(3), 0) for t in (1.0, 2.0, 3.0)]
            depth = [
                MODULE.DepthRecord(
                    t, np.ones((1, 1), dtype=np.float32), np.ones((1, 1), dtype=np.float32), 0
                )
                for t in (1.0, 2.0, 3.0)
            ]
            parse = lambda values: MODULE.parse_pose_depth_scale_message(
                pose_depth_scale_message(values)
            )
            records = [
                parse(pose_depth_scale_values(1.0, float("nan"), decision=0, valid=0.0)),
                parse(pose_depth_scale_values(2.0, 1.25)),
                parse(pose_depth_scale_values(2.0, 9.0, decision=3)),  # rejected duplicate
            ]
            summary = MODULE.write_artifact(
                output,
                initialization,
                None,
                tracking,
                model_frames,
                iter(depth),
                pose_depth_scale_records=records,
            )
            self.assertEqual(summary["pose_depth_scale_records"], 3)
            self.assertEqual(summary["pose_depth_scale_frames"], 1)
            with h5py.File(str(output), "r") as handle:
                group = handle["pose_depth_scale"]
                self.assertEqual(int(group.attrs["window_intervals"]), 10)
                np.testing.assert_array_equal(group["decision"][:], [0, 1, 3])
                frame_scale = handle["reconstruction/pose_depth_scale"][:]
                np.testing.assert_array_equal(
                    handle["reconstruction/pose_depth_scale_valid"][:], [0, 1, 0]
                )
                self.assertTrue(np.isnan(frame_scale[0]))
                self.assertEqual(frame_scale[1], 1.25)
                self.assertTrue(np.isnan(frame_scale[2]))

    def test_writer_rejects_mixed_window_policies(self):
        first = MODULE.parse_pose_depth_scale_message(
            pose_depth_scale_message(pose_depth_scale_values(1.0, 2.0))
        )
        values = pose_depth_scale_values(2.0, 2.0)
        values[2] = 5.0
        second = MODULE.parse_pose_depth_scale_message(pose_depth_scale_message(values))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initialization = root / "estimate.txt"
            initialization.write_text("# Est Traj\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mix window"):
                MODULE.write_artifact(
                    root / "run.vistream.h5",
                    initialization,
                    None,
                    [],
                    [],
                    iter([]),
                    pose_depth_scale_records=[first, second],
                )


if __name__ == "__main__":
    unittest.main()
