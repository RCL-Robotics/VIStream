"""The maintained new-run pose extractor: completeness, matching and identity.

The module also builds the small packaged runs used by the new-run evaluator
tests: package_vistream_run.write_artifact writes their run.vistream.h5.
"""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import extract_vistream_run_poses as extractor
import package_vistream_run as package
from evaluate_vistream_reconstruction import sha256_file


K = np.array([[8.0, 0.0, 4.0], [0.0, 8.0, 3.0], [0.0, 0.0, 1.0]])
SHAPE = (6, 8)
FOLDER = "2024-03-12-keble-college-02"
SOURCE_BAG = "sequences/%s/raw/rosbag/1710255615_0.bag" % FOLDER
COMMIT = "0123456789abcdef0123456789abcdef01234567"
WINDOW, MINIMUM = 3, 0.05
MODEL_ROTATION = Rotation.from_rotvec([0.0, 0.3, 0.1]).as_matrix()


def frame_times(count):
    return 100.0 + 0.2 * np.arange(count)


def camera_centres(count):
    """Metric camera centres; the step into frame 7 is below the motion gate."""
    steps = np.tile([0.3, 0.02, 0.0], (count - 1, 1))
    steps[6:7] = [0.01, 0.0, 0.0]
    return np.vstack((np.zeros(3), np.cumsum(steps, axis=0)))


def true_scales(count):
    return 1.2 + 0.05 * np.sin(np.arange(count))


def vio_poses(count):
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, :3, 3] = camera_centres(count)
    return poses


def model_poses(count):
    """Captured model camera-to-world poses in their own frame and units."""
    steps = np.diff(camera_centres(count), axis=0) / true_scales(count)[1:, None]
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, :3, :3] = MODEL_ROTATION
    poses[1:, :3, 3] = np.cumsum(steps, axis=0) @ MODEL_ROTATION.T
    return poses


def model_rows(times, poses):
    """Recorded model rows: time, world-to-camera rotation/translation, fx fy cx cy."""
    rows = np.zeros((len(times), 17))
    rows[:, 0] = times
    for row, pose in zip(rows, poses):
        rotation = pose[:3, :3].T
        row[1:10] = rotation.ravel()
        row[10:13] = -rotation @ pose[:3, 3]
        row[13:17] = K[[0, 1, 0, 1], [0, 1, 2, 2]]
    return rows


def model_sessions(count):
    """An abandoned initializer session, then the selected stream session."""
    times = frame_times(count)
    stream = model_rows(times, model_poses(count))
    early = model_rows(times[:3] - 50.0, model_poses(3))
    groups = [early, stream]
    sessions = [
        extractor.ModelPoseSession(
            index,
            rows[:, 0],
            extractor.invert_model_poses(rows)[:, :3, 3],
            len(rows),
        )
        for index, rows in enumerate(groups)
    ]
    return groups, sessions


def runtime_record(timestamp, decision, applied, valid=True):
    """One packaged runtime Pose-derived Depth scale decision."""
    return package.PoseDepthScaleRecord(
        timestamp_camera=float(timestamp),
        model_session_epoch=7,
        window_intervals=WINDOW,
        minimum_vio_displacement_m=MINIMUM,
        step_available=decision != 0,
        vio_displacement_m=0.3,
        model_displacement=0.25,
        step_admissible=decision == 1,
        window_admissible_steps=int(decision == 1),
        window_scale=applied if decision == 1 else float("nan"),
        applied_scale=applied if valid else float("nan"),
        applied_valid=bool(valid),
        decision=decision,
    )


def manifest_text(bag="/data/OxfordSpires/" + SOURCE_BAG, ending=None):
    lines = [
        "status=started",
        "commit=" + COMMIT,
        "branch=main",
        "repository_dirty=true",
        "bag=" + bag,
        "bag_processing_scope=full_sequence",
    ]
    lines += ending or [
        "status=complete",
        "serial_completed=true",
        "async_log_validation=passed",
    ]
    return "\n".join(lines) + "\n"


def write_run(
    directory,
    depths,
    *,
    runtime_records=None,
    eligible=None,
    state_valid_from=4,
    depth_order=None,
):
    """Package a complete run; Depth rows follow ``depth_order`` (arrival order).

    Tracking frames in ``eligible`` (default: from frame 2 on) form the runtime
    trajectory; the optimizer scale is valid from ``state_valid_from``.
    """
    count = len(depths)
    times = frame_times(count)
    poses = vio_poses(count)
    eligible = range(2, count) if eligible is None else eligible
    directory.mkdir(parents=True)
    initialization = directory / "estimate.txt"
    initialization.write_text(
        "# Est Traj\n"
        + "".join("%.5f 0 0 0 0 0 0 1\n" % (times[k] + 0.01) for k in eligible)
    )
    tracking = [
        package.TrackingRecord(
            timestamp_camera=float(t),
            timestamp_imu=float(t) + 0.01,
            q_GtoI_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            p_IinG_m=pose[:3, 3].copy(),
            v_IinG_mps=np.zeros(3),
            bg_radps=np.zeros(3),
            ba_mps2=np.zeros(3),
            model_to_metric=1.15 + 0.01 * k,
            model_to_metric_valid=k >= state_valid_from,
            T_G_C=pose,
        )
        for k, (t, pose) in enumerate(zip(times, poses))
    ]
    frames = [package.ModelFrameRecord(float(t), K.copy(), 0) for t in times]
    order = range(count) if depth_order is None else depth_order
    depth_records = (
        package.DepthRecord(
            float(times[k]), depths[k].astype(np.float32), np.ones(SHAPE, np.float32), 0
        )
        for k in order
    )
    package.write_artifact(
        directory / "run.vistream.h5",
        initialization,
        None,
        tracking,
        frames,
        depth_records,
        pose_depth_scale_records=runtime_records,
    )
    (directory / "capture.bag").write_bytes(b"capture of %d predictions" % count)
    (directory / "run_manifest.env").write_text(manifest_text())
    (directory / "completed.marker").write_text("")


def extract_sidecar(run_dir, output, count):
    with patch.object(extractor, "read_sessions", return_value=model_sessions(count)):
        return extractor.extract(run_dir, output, 1e-5, "/ff3d/poses")


class ManifestTests(unittest.TestCase):
    def test_last_assignment_wins_and_complete_run_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "run_manifest.env").write_text(manifest_text())
            (run / "completed.marker").write_text("")
            manifest = extractor.require_complete_run(run)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["commit"], COMMIT)

    def test_incomplete_runs_fail_closed(self):
        endings = [
            ["status=complete", "serial_completed=true", "async_log_validation=passed"]
            + ["status=failed"],
            ["status=complete", "serial_completed=false", "async_log_validation=passed"],
            ["status=complete", "serial_completed=true", "async_log_validation=failed"],
            ["status=complete", "serial_completed=true"],
            [],
        ]
        for ending in endings:
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as directory:
                run = Path(directory)
                (run / "run_manifest.env").write_text(
                    manifest_text(ending=ending or ["status=started"])
                )
                (run / "completed.marker").write_text("")
                with self.assertRaisesRegex(ValueError, "Incomplete run"):
                    extractor.require_complete_run(run)

    def test_missing_manifest_or_marker_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            with self.assertRaisesRegex(ValueError, "run_manifest"):
                extractor.require_complete_run(run)
            (run / "run_manifest.env").write_text(manifest_text())
            with self.assertRaisesRegex(ValueError, "completed.marker"):
                extractor.require_complete_run(run)


class ExtractionTests(unittest.TestCase):
    COUNT = 10

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run = self.root / "keble02"
        depths = np.full((self.COUNT, *SHAPE), 4.0, np.float32)
        # Frame 1 arrives after frame 2, like a late initialization Depth.
        order = [0, 2, 1, *range(3, self.COUNT)]
        write_run(self.run, depths, depth_order=order)

    def tearDown(self):
        self.temporary.cleanup()

    def test_matches_the_eligible_span_and_binds_the_run_outputs(self):
        provenance = extract_sidecar(self.run, self.root / "poses", self.COUNT)
        with np.load(self.root / "poses/poses.npz") as archive:
            poses = dict(archive)
        np.testing.assert_array_equal(poses["model_indices"], np.arange(2, self.COUNT))
        np.testing.assert_array_equal(
            poses["timestamps_camera"], frame_times(self.COUNT)[2:]
        )
        np.testing.assert_allclose(
            poses["timestamps_imu"], frame_times(self.COUNT)[2:] + 0.01, rtol=0, atol=0
        )
        np.testing.assert_array_equal(poses["T_vio"], vio_poses(self.COUNT)[2:])
        np.testing.assert_allclose(
            poses["T_hs"], model_poses(self.COUNT)[2:], rtol=0, atol=1e-12
        )
        self.assertEqual(
            provenance["inputs"],
            {
                name: sha256_file(self.run / name)
                for name in ("run.vistream.h5", "capture.bag")
            },
        )
        self.assertEqual(provenance["output_sha256"], sha256_file(self.root / "poses/poses.npz"))
        self.assertEqual(provenance["selection"]["selected_session_index"], 1)
        self.assertEqual(provenance["matched_depth_frames"], self.COUNT - 2)
        self.assertFalse(provenance["gt_used_for_selection"])
        self.assertEqual(provenance["run_manifest"]["status"], "complete")
        stored = json.loads((self.root / "poses/provenance.json").read_text())
        self.assertEqual(stored, provenance)

    def test_incomplete_run_writes_nothing(self):
        with (self.run / "run_manifest.env").open("a") as stream:
            stream.write("status=failed\n")
        with self.assertRaisesRegex(ValueError, "Incomplete run"):
            extract_sidecar(self.run, self.root / "poses", self.COUNT)
        self.assertFalse((self.root / "poses").exists())

    def test_existing_sidecar_is_never_overwritten(self):
        (self.root / "poses").mkdir()
        with self.assertRaises(FileExistsError):
            extract_sidecar(self.run, self.root / "poses", self.COUNT)

    def test_gap_in_the_eligible_span_fails(self):
        run = self.root / "gap"
        depths = np.full((self.COUNT, *SHAPE), 4.0, np.float32)
        write_run(run, depths, eligible=[k for k in range(2, self.COUNT) if k != 5])
        with self.assertRaisesRegex(ValueError, "not continuous"):
            extract_sidecar(run, self.root / "poses", self.COUNT)
        self.assertFalse((self.root / "poses").exists())

    def test_intrinsics_must_match_the_model_rows(self):
        groups, sessions = model_sessions(self.COUNT)
        groups[1][:, 13] += 1e-6
        with h5py.File(self.run / "run.vistream.h5", "r") as h5:
            with self.assertRaises(AssertionError):
                extractor.match_predictions(groups, sessions, h5, 1e-5)

    def test_pose_protocol_follows_inheritance(self):
        pose = self.root / "pose.yaml"
        pose.write_text(
            "camera_timestamp_tolerance_s: 0.00001\nmodel_pose_topic: /model/poses\n"
        )
        child = self.root / "child.yaml"
        child.write_text("inherits_pose_protocol: pose.yaml\n")
        self.assertEqual(extractor.pose_protocol(child), (1e-5, "/model/poses"))


if __name__ == "__main__":
    unittest.main()
