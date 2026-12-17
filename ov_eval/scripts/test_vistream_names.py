#!/usr/bin/env python3
"""Tests for the public run names and their pre-rename fallbacks (vistream_names.py and its offline readers)."""

import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import vistream_names as names

SCRIPTS = Path(__file__).resolve().parent


class FakeBag:
    """rosbag.Bag stand-in holding (topic, message) pairs; read_messages filters like rosbag."""

    messages = []

    def __init__(self, *_arguments, **_keywords):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_arguments):
        return False

    def read_messages(self, topics):
        for topic, message in self.messages:
            if topic in topics:
                yield topic, message, None


def fake_rosbag(messages):
    FakeBag.messages = list(messages)
    return mock.patch.dict(sys.modules, {"rosbag": types.SimpleNamespace(Bag=FakeBag)})


class TopicTests(unittest.TestCase):
    def test_current_topics_map_to_their_legacy_names(self):
        self.assertEqual(names.legacy_topic("/ff3d/poses"), "/vggtinitializer/vggt_poses")
        self.assertEqual(names.legacy_topic("/ff3d/depth"), "/vggtinitializer/depth")
        self.assertEqual(names.legacy_topic("/vistream_estimator/pose_imu"), "/ros1_serial_msckf/poseimu_mean")
        self.assertEqual(names.legacy_topic("/vistream_estimator/vistream_depth_scale"),
                         "/ros1_serial_msckf/vistream_depth_scale")
        self.assertIsNone(names.legacy_topic("/model/poses"))

    def test_aliases_accept_either_name_and_put_the_current_one_first(self):
        expected = ["/ff3d/poses", "/vggtinitializer/vggt_poses"]
        self.assertEqual(names.topic_aliases("/ff3d/poses"), expected)
        self.assertEqual(names.topic_aliases("/vggtinitializer/vggt_poses"), expected)
        self.assertEqual(names.current_topic("/ros1_serial_msckf/vistream_output_state"),
                         "/vistream_estimator/vistream_output_state")
        self.assertEqual(names.topic_aliases("/model/poses"), ["/model/poses"])

    def test_pose_extractor_reads_a_legacy_capture(self):
        import extract_vistream_run_poses as extractor

        rows = [[t, 1, 0, 0, 0, 1, 0, 0, 0, 1, t, 0, 0, 500, 500, 259, 259] for t in (1.0, 2.0, 3.0)]   # t, R, p, K
        messages = [("/vggtinitializer/vggt_poses", types.SimpleNamespace(data=sum(rows, [])))]
        with fake_rosbag(messages):
            groups, sessions = extractor.read_sessions(Path("capture.bag"), "/ff3d/poses")
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(sessions), 1)

    def test_depth_scale_reader_reads_a_legacy_capture(self):
        import vistream_depth_scale as depth_scale

        with fake_rosbag([("/ros1_serial_msckf/vistream_depth_scale", "old"),
                          ("/vistream_estimator/vistream_depth_scale", "new"),
                          ("/other", "ignored")]), \
                mock.patch.object(depth_scale, "parse_depth_scale_message", side_effect=lambda message: message):
            self.assertEqual(depth_scale.read_records(Path("capture.bag")), ["old", "new"])

    def test_packager_reads_legacy_tracking_and_pose_topics(self):
        import package_vistream_run as package

        messages = [("/ros1_serial_msckf/vistream_output_state", "state"),
                    ("/vggtinitializer/vggt_poses", "poses"),
                    ("/vggtinitializer/depth", "depth"),
                    ("/ros1_serial_msckf/vistream_pose_depth_scale", "scale")]
        with fake_rosbag(messages), \
                mock.patch.object(package, "parse_output_state_message", return_value="T"), \
                mock.patch.object(package, "parse_model_pose_message", return_value=["M"]), \
                mock.patch.object(package, "parse_depth_message", side_effect=lambda message: message), \
                mock.patch.object(package, "parse_pose_depth_scale_message", side_effect=lambda message: message), \
                mock.patch.object(package, "deduplicate_tracking", side_effect=list), \
                mock.patch.object(package, "deduplicate_model_frames", side_effect=list):
            arguments = package.make_parser().parse_args(["--run-dir", "/tmp/run"])
            tracking, frames = package.collect_bag_metadata(
                Path("capture.bag"), arguments.tracking_topic, arguments.model_pose_topic)
            depth = list(package.iter_bag_depth(Path("capture.bag"), arguments.depth_topic))
            scale = package.collect_pose_depth_scale(Path("capture.bag"), arguments.pose_depth_scale_topic)
        self.assertEqual((tracking, frames, depth, scale), (["T"], ["M"], ["depth"], ["scale"]))


class RunFileTests(unittest.TestCase):
    def test_new_names_win_and_legacy_files_are_found(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            self.assertEqual(names.run_file(run, names.CAPTURE_BAG), run / "capture.bag")    # neither: the new name
            (run / "model_cloud.bag").write_bytes(b"")
            (run / "ov_estimate.txt").write_text("")
            self.assertEqual(names.run_file(run, names.CAPTURE_BAG), run / "model_cloud.bag")
            self.assertEqual(names.run_file(run, names.ESTIMATE), run / "ov_estimate.txt")
            self.assertEqual(names.run_file(run, names.CAPTURE_INFO), run / "capture.info.txt")
            (run / "capture.bag").write_bytes(b"")
            (run / "estimate.txt").write_text("")
            self.assertEqual(names.run_file(run, names.CAPTURE_BAG), run / "capture.bag")
            self.assertEqual(names.run_file(run, names.ESTIMATE), run / "estimate.txt")
            self.assertEqual(names.run_file(run, "run.vistream.h5"), run / "run.vistream.h5")

    def test_packager_defaults_to_the_legacy_files_of_an_old_run(self):
        import package_vistream_run as package

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "model_cloud.bag").write_bytes(b"")
            (run / "ov_estimate.txt").write_text("")
            arguments = package.make_parser().parse_args(["--run-dir", str(run)])
            with mock.patch.object(package, "collect_bag_metadata", return_value=([], [])), \
                    mock.patch.object(package, "collect_pose_depth_scale", return_value=[]), \
                    mock.patch.object(package, "write_artifact", return_value={}) as write:
                package.run(arguments)
        self.assertEqual(Path(write.call_args[0][1]).name, "ov_estimate.txt")
        self.assertEqual(Path(write.call_args[1]["source_bag_path"]).name, "model_cloud.bag")

    def test_eval_odom_takes_a_run_directory_of_either_age(self):
        script = (SCRIPTS / "eval_odom.sh").read_text(encoding="utf-8")
        block = script[script.index('if [ -d "$EST" ]'):script.index('if [ ! -f "$EST" ]')]
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            resolve = ["bash", "-c", 'EST="$1"\n' + block + 'printf "%s" "$EST"', "resolve", str(run)]
            (run / "ov_estimate.txt").write_text("")
            self.assertEqual(subprocess.check_output(resolve).decode(), str(run / "ov_estimate.txt"))
            (run / "estimate.txt").write_text("")
            self.assertEqual(subprocess.check_output(resolve).decode(), str(run / "estimate.txt"))


class EnvironmentTests(unittest.TestCase):
    def test_new_variable_wins_and_legacy_variable_is_the_fallback(self):
        self.assertEqual(names.environment_value("MODEL_PYTHON", {"HS_PYTHON": "/old"}), ("/old", "HS_PYTHON"))
        self.assertEqual(names.environment_value("MODEL_PYTHON", {"HS_PYTHON": "/old", "MODEL_PYTHON": "/new"}),
                         ("/new", "MODEL_PYTHON"))
        self.assertEqual(names.environment_value("LD_PRELOAD_MODEL", {"LD_PRELOAD_HS": "/ffi"}),
                         ("/ffi", "LD_PRELOAD_HS"))
        self.assertEqual(names.environment_value("VISTREAM_LAPACK_LIBRARY", {"OV_MARGIN_LAPACK_LIBRARY": "/mkl"}),
                         ("/mkl", "OV_MARGIN_LAPACK_LIBRARY"))
        self.assertEqual(names.environment_value("MODEL_PIP_INSTALL", {"HS_PIP_INSTALL": "1"}),
                         ("1", "HS_PIP_INSTALL"))
        self.assertEqual(names.environment_value("MODEL_PYTHON", {"MODEL_PYTHON": " "}), ("", "MODEL_PYTHON"))
        self.assertEqual(names.environment_value("CUDA_DEVICE", {}), ("", "CUDA_DEVICE"))

    def runner_defaults(self, runner, environment):
        text = (SCRIPTS / runner).read_text(encoding="utf-8")
        header = text[: text.index("\nfail() {")]
        script = header + '\nprintf "%s|" "$MODEL_PYTHON" "$LD_PRELOAD_MODEL" "${VISTREAM_LAPACK_LIBRARY:-}" ' \
                          '"${VISTREAM_LAPACK_BACKEND:-}"'
        base = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CATKIN_WS": "/ws"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / runner
            path.write_text(script, encoding="utf-8")
            output = subprocess.check_output(["bash", str(path)], env=dict(base, **environment))
        return output.decode().split("|")[:4]

    def test_runners_accept_the_legacy_environment(self):
        legacy = {"HS_PYTHON": "/old/python", "LD_PRELOAD_HS": "/ffi.so", "OV_MARGIN_LAPACK_LIBRARY": "/mkl.so",
                  "OV_MARGIN_LAPACK_BACKEND": "mkl"}
        current = {"MODEL_PYTHON": "/new/python", "LD_PRELOAD_MODEL": "/new/ffi.so",
                   "VISTREAM_LAPACK_LIBRARY": "/new/mkl.so", "VISTREAM_LAPACK_BACKEND": "mkl"}
        for runner in ("run_stream.sh", "run_oxford_stream.sh"):
            with self.subTest(runner=runner):
                self.assertEqual(self.runner_defaults(runner, {}), ["python3", "", "", ""])
                self.assertEqual(self.runner_defaults(runner, legacy), ["/old/python", "/ffi.so", "/mkl.so", "mkl"])
                self.assertEqual(self.runner_defaults(runner, dict(legacy, **current)),
                                 ["/new/python", "/new/ffi.so", "/new/mkl.so", "mkl"])


if __name__ == "__main__":
    unittest.main()
