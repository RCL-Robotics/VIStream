#!/usr/bin/env python3
"""Tests of the one-command entry point vistream_oneclick.py (no ROS master, no model, no GPU)."""

import argparse
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # also when started from the repository root
import vistream_oneclick as oneclick  # noqa: E402


def arguments(**overrides):
    values = dict(dataset="tumvi", bag="/data/TUM_VI/dataset-room1_512_16.bag", gt=None, name="run", output=None,
                  run_dir=None, config=None, start=0, duration=-1, rate=None, images_zip=None, skip=[],
                  dry_run=True, offline=True, offline_appearance=False, check=False)
    values.update(overrides)
    return argparse.Namespace(**values)


def _has_offline_modules():
    try:
        import gtsam, torch  # noqa: F401
        return True
    except ImportError:
        return False


ENVIRONMENT = {"VISTREAM_WS": "/ws", "VISTREAM_OUTPUT": "/runs", "MODEL_PYTHON": "/hs/python",
               "HORIZONSTREAM_SOURCE_PATH": "/hs/src", "CUDA_DEVICE": "1"}


class SequenceNameTests(unittest.TestCase):
    def test_names_follow_each_dataset_layout(self):
        cases = {
            ("tumvi", "/d/dataset-corridor4_512_16.bag"): "corridor4",
            ("uma-vi", "/d/bags/conference-csc1_2019-03-07-14-03-51_IllChange_cam2.bag"):
                "conference-csc1_2019-03-07-14-03-51_IllChange",
            ("kitti360", "/d/2013_05_28_drive_0009_sync.bag"): "0009",
            ("oxford", "/d/sequences/2024-03-12-keble-college-02/raw/rosbag/1710255615_0.bag"):
                "2024-03-12-keble-college-02",
            ("oxford", "/d/other/keble.bag"): "keble",
            ("scarf", "/d/ScaRF/bags/r02.bag"): "r02",
        }
        for (dataset, bag), expected in cases.items():
            self.assertEqual(oneclick.sequence_name(oneclick.DATASETS[dataset], Path(bag)), expected)

    def test_ground_truth_is_found_beside_the_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bag = root / "sequences/s1/raw/rosbag/a.bag"
            truth = root / "sequences/s1/processed/trajectory/gt-tum.txt"
            uma_bag = root / "uma/bags/hall1_cam2.bag"
            uma_truth = root / "uma/sequences/hall1/imu0_trajectory.csv"
            for path in (bag, truth, uma_bag, uma_truth):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("")
            self.assertEqual(oneclick.default_ground_truth(oneclick.DATASETS["oxford"], bag), truth.resolve())
            self.assertEqual(oneclick.default_ground_truth(oneclick.DATASETS["uma-vi"], uma_bag), uma_truth.resolve())
            self.assertIsNone(oneclick.default_ground_truth(oneclick.DATASETS["kitti360"], bag))

    def test_kitti360_ground_truth_defaults_to_the_shipped_drives(self):
        kitti = oneclick.DATASETS["kitti360"]
        for drive in ("0003", "0007"):
            bag = Path("/data/KITTI-360/bags/2013_05_28_drive_{}_sync.bag".format(drive))
            expected = oneclick.REPO_ROOT / "ov_data/kitti360/dataset-{}.txt".format(drive)
            self.assertTrue(expected.is_file())
            self.assertEqual(oneclick.default_ground_truth(kitti, bag), expected)
        self.assertIsNone(oneclick.default_ground_truth(kitti, Path("/d/2013_05_28_drive_0009_sync.bag")))
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(oneclick, "KITTI360_GROUND_TRUTH", Path(directory)):
            self.assertIsNone(oneclick.default_ground_truth(kitti, Path("/d/2013_05_28_drive_0003_sync.bag")))
        with mock.patch.dict(os.environ, ENVIRONMENT, clear=False):
            plan = oneclick.make_plan(arguments(dataset="kitti360", bag="/d/2013_05_28_drive_0007_sync.bag"))
            self.assertEqual(plan.ground_truth.name, "dataset-0007.txt")
            given = oneclick.make_plan(arguments(dataset="kitti360", bag="/d/2013_05_28_drive_0007_sync.bag",
                                                 gt="/elsewhere/gt.txt"))
            self.assertEqual(given.ground_truth, Path("/elsewhere/gt.txt"))


class PlanTests(unittest.TestCase):
    def plan(self, **overrides):
        with mock.patch.dict(os.environ, ENVIRONMENT, clear=False):
            return oneclick.make_plan(arguments(**overrides))

    def test_defaults_take_the_default_profile_and_the_whole_bag(self):
        plan = self.plan()
        self.assertEqual(plan.config, oneclick.REPO_ROOT / "config/tum_vi" / oneclick.PROFILE_NAME)
        self.assertEqual(plan.run_dir, Path("/runs/run"))
        self.assertEqual(plan.log_dir, Path("/runs/run.oneclick"))
        self.assertEqual((plan.start, plan.duration, plan.rate), ("0", "-1", "1.0"))
        self.assertEqual(plan.stages, oneclick.STAGES)
        self.assertEqual(self.plan(dataset="oxford").rate, "1.0")
        self.assertEqual(self.plan(rate=0.5).rate, "0.5")
        self.assertTrue(plan.offline)
        self.assertEqual(plan.work_name, "work-offline")
        self.assertEqual(self.plan(offline=False).work_name, "work")
        self.assertEqual(plan.sequence_file, Path("/runs/run/display/sequence-offline.yaml"))
        self.assertEqual(self.plan(offline=False).sequence_file, Path("/runs/run/display/sequence.yaml"))
        self.assertFalse(oneclick.make_parser().parse_args(["tumvi", "a.bag", "--no-offline"]).offline)
        self.assertTrue(oneclick.make_parser().parse_args(["tumvi", "a.bag"]).offline)

    def test_the_sequence_file_turns_the_offline_refinement_on(self):
        import yaml

        with tempfile.TemporaryDirectory() as directory:
            environment = dict(ENVIRONMENT, OFFLINE_PYTHON="/offline/python", RENDER_PYTHON="/render/python")
            with mock.patch.dict(os.environ, environment, clear=False):
                (Path(directory) / "display").mkdir()
                plan = oneclick.make_plan(arguments(run_dir=directory))
                written = yaml.safe_load(oneclick.write_sequence_file(plan, Path("i.zip"), Path("p")).read_text())
                self.assertEqual(written["chain"], {"range": oneclick.TUMVI_RANGE, "offline": {"enabled": True}})
                self.assertEqual(written["work_dir"], "work-offline")
                self.assertEqual(written["execution"]["python_overrides"],
                                 {"render": "/render/python", "offline": "/offline/python"})
                plan = oneclick.make_plan(arguments(run_dir=directory, offline=False))
                written = yaml.safe_load(oneclick.write_sequence_file(plan, Path("i.zip"), Path("p")).read_text())
                self.assertEqual(written["chain"], {"range": oneclick.TUMVI_RANGE})
                self.assertEqual(written["work_dir"], "work")
                self.assertNotIn("offline", written["execution"]["python_overrides"])
                plan = oneclick.make_plan(arguments(run_dir=directory, dataset="oxford", bag="/d/keble.bag"))
                written = yaml.safe_load(oneclick.write_sequence_file(plan, Path("i.zip"), Path("p")).read_text())
                self.assertEqual(written["chain"], {"offline": {"enabled": True}})   # outdoors: the default range rule
                plan = oneclick.make_plan(arguments(run_dir=directory, dataset="uma-vi",
                                                    bag="/data/UMA_VI/bags/hall1_cam2.bag"))
                written = yaml.safe_load(oneclick.write_sequence_file(plan, Path("i.zip"), Path("p")).read_text())
                self.assertEqual(written["chain"]["range"], oneclick.INDOOR_RANGE)
                self.assertEqual(oneclick.TUMVI_RANGE["maximum_distance_m"], 3)
                # ScaRF: the indoor range rule and the offline refinement by default.
                plan = oneclick.make_plan(arguments(run_dir=directory, dataset="scarf", bag="/d/ScaRF/bags/r02.bag"))
                written = yaml.safe_load(oneclick.write_sequence_file(plan, Path("i.zip"), Path("p")).read_text())
                self.assertEqual(written["chain"], {"range": oneclick.INDOOR_RANGE, "offline": {"enabled": True}})
                self.assertEqual(written["name"], "scarf-r02")

    def test_offline_appearance_turns_on_place_recognition(self):
        import yaml

        parser = oneclick.make_parser()
        self.assertFalse(parser.parse_args(["kitti360", "a.bag"]).offline_appearance)
        self.assertTrue(parser.parse_args(["kitti360", "a.bag", "--offline-appearance"]).offline_appearance)
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            oneclick.main(["kitti360", "a.bag", "--offline-appearance", "--no-offline"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "display").mkdir()
            environment = dict(ENVIRONMENT, SALAD_BACKBONE="/w/dinov2_vitb14_pretrain.pth",
                               SALAD_WEIGHTS="/w/dino_salad.ckpt")
            with mock.patch.dict(os.environ, environment, clear=False):
                plan = oneclick.make_plan(arguments(run_dir=directory, dataset="kitti360", bag="/d/drive_0003.bag",
                                                    offline_appearance=True))
                self.assertTrue(plan.appearance)
                path = oneclick.write_sequence_file(plan, Path("i.zip"), Path("p"))
                written = yaml.safe_load(path.read_text())
            self.assertEqual(written["chain"]["offline"], {"enabled": True, "appearance": True})
            self.assertEqual(written["assets"]["salad_backbone"], "/w/dinov2_vitb14_pretrain.pth")
            self.assertEqual(written["assets"]["salad_weights"], "/w/dino_salad.ckpt")
            import vistream_display     # the display flow accepts the file
            self.assertTrue(vistream_display.Sequence(path).chain["offline"]["appearance"])
            with mock.patch.dict(os.environ, ENVIRONMENT, clear=False):
                plain = oneclick.make_plan(arguments(run_dir=directory, dataset="kitti360", bag="/d/drive_0003.bag"))
                self.assertFalse(plain.appearance)
                written = yaml.safe_load(oneclick.write_sequence_file(plain, Path("i.zip"), Path("p")).read_text())
            self.assertEqual(written["chain"]["offline"], {"enabled": True})
            self.assertNotIn("salad_backbone", written["assets"])

    def test_skip_and_resume(self):
        self.assertEqual(self.plan(skip=["build", "display"]).stages, ("run", "evaluate"))
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "completed.marker").write_text("")
            self.assertEqual(self.plan(run_dir=directory).stages, ("build", "evaluate", "display"))

    def test_runner_environment(self):
        plan = self.plan(dataset="uma-vi", bag="/data/UMA_VI/bags/hall1_cam2.bag")
        with mock.patch.dict(os.environ, dict(ENVIRONMENT, VISTREAM_LAPACK_LIBRARY="/mkl.so"), clear=False):
            environment = oneclick.runner_environment(plan)
        self.assertEqual(environment["UMA_VI_ROOT"], "/data/UMA_VI")
        self.assertEqual(environment["UMA_VI_SEQUENCE"], "hall1")
        self.assertEqual(environment["CATKIN_WS"], "/ws")
        self.assertEqual(environment["RUN_DIR"], "/runs/run")
        self.assertEqual(environment["CUDA_DEVICE"], "1")
        self.assertEqual(environment["VISTREAM_LAPACK_BACKEND"], "mkl")
        with mock.patch.dict(os.environ, dict(ENVIRONMENT, VISTREAM_LAPACK_LIBRARY="/mkl.so"), clear=False):
            oxford = oneclick.runner_environment(self.plan(dataset="oxford"))
            kitti = oneclick.runner_environment(self.plan(dataset="kitti360"))
        self.assertEqual(oxford["VISTREAM_LAPACK_BACKEND"], "mkl")     # every dataset uses the same runtime setup
        self.assertEqual(oxford["VISTREAM_LAPACK_LIBRARY"], "/mkl.so")
        with mock.patch.dict(os.environ, ENVIRONMENT, clear=False):
            os.environ.pop("VISTREAM_LAPACK_LIBRARY", None)
            plain = oneclick.runner_environment(self.plan(dataset="oxford"))
        self.assertNotIn("VISTREAM_LAPACK_BACKEND", plain)
        self.assertEqual(plain["VISTREAM_LAPACK_LIBRARY"], "")       # an exported value must not reach the runner
        self.assertEqual(kitti["MODEL_CY"], "177.807110957")
        self.assertTrue(kitti["CONFIG"].endswith("kitti360/" + oneclick.PROFILE_NAME))

    def test_optional_settings_reach_the_runner_only_when_set(self):
        with mock.patch.dict(os.environ, ENVIRONMENT, clear=False):
            for name in ("LD_PRELOAD_MODEL", "CUDA_DEVICE", "MODEL_CHECKPOINT"):
                os.environ.pop(name, None)
            plain = oneclick.runner_environment(self.plan(dataset="oxford"))
            os.environ["LD_PRELOAD_MODEL"] = "/lib/libffi.so.7"
            preloaded = oneclick.runner_environment(self.plan(dataset="oxford"))
        self.assertNotIn("LD_PRELOAD_MODEL", plain)
        self.assertNotIn("LD_PRELOAD", plain)
        self.assertNotIn("MODEL_CHECKPOINT", plain)
        self.assertEqual(plain["CUDA_DEVICE"], "0")
        self.assertEqual(preloaded["LD_PRELOAD_MODEL"], "/lib/libffi.so.7")

    def test_legacy_environment_names_are_accepted(self):
        legacy = dict(ENVIRONMENT, HS_PYTHON="/old/python", LD_PRELOAD_HS="/lib/libffi.so.7",
                      OV_MARGIN_LAPACK_LIBRARY="/mkl.so")
        legacy.pop("MODEL_PYTHON")
        with mock.patch.dict(os.environ, legacy, clear=False):
            for name in ("MODEL_PYTHON", "LD_PRELOAD_MODEL", "VISTREAM_LAPACK_LIBRARY", "VISTREAM_LAPACK_BACKEND"):
                os.environ.pop(name, None)
            self.assertEqual(oneclick.setting("MODEL_PYTHON"), "/old/python")
            environment = oneclick.runner_environment(self.plan(dataset="oxford"))
            os.environ["MODEL_PYTHON"] = "/new/python"       # the new name wins over the legacy one
            self.assertEqual(oneclick.setting("MODEL_PYTHON"), "/new/python")
        self.assertEqual(environment["MODEL_PYTHON"], "/old/python")
        self.assertEqual(environment["LD_PRELOAD_MODEL"], "/lib/libffi.so.7")
        self.assertEqual(environment["VISTREAM_LAPACK_LIBRARY"], "/mkl.so")
        self.assertEqual(environment["VISTREAM_LAPACK_BACKEND"], "mkl")
        # Resolved legacy values are blanked so that the runner's own fallback cannot bring them back.
        for name in ("HS_PYTHON", "LD_PRELOAD_HS", "OV_MARGIN_LAPACK_LIBRARY"):
            self.assertEqual(environment[name], "")

    def test_indoor_renders_cut_the_ceiling(self):
        self.assertTrue(oneclick.indoor(self.plan()))
        self.assertTrue(oneclick.indoor(self.plan(dataset="uma-vi", bag="/u/bags/hall1_x_Indoor_cam2.bag")))
        self.assertFalse(oneclick.indoor(self.plan(dataset="uma-vi", bag="/u/bags/park_x_Outdoor_cam2.bag")))
        self.assertFalse(oneclick.indoor(self.plan(dataset="oxford")))
        self.assertTrue(oneclick.indoor(self.plan(dataset="scarf", bag="/d/ScaRF/bags/r02.bag")))

    def test_scarf_profile(self):
        plan = self.plan(dataset="scarf", bag="/d/ScaRF/bags/r02.bag")
        self.assertEqual(plan.config, oneclick.REPO_ROOT / "config/scarf" / oneclick.PROFILE_NAME)
        self.assertTrue(plan.config.is_file())
        self.assertTrue(plan.offline)
        self.assertIsNone(plan.ground_truth)
        environment = oneclick.runner_environment(plan)
        self.assertEqual(environment["EXPERIMENT_PROFILE"], "scarf")
        self.assertEqual(environment["CONFIG"], str(plan.config))
        self.assertEqual([environment[name] for name in ("MODEL_FX", "MODEL_FY", "MODEL_CX", "MODEL_CY")],
                         ["217.705105625", "216.178798688", "259.0", "252.0"])

    def test_help_names_the_benchmark_and_the_reconstruction_profiles(self):
        self.assertEqual(set(oneclick.BENCHMARK_DATASETS) | set(oneclick.RECONSTRUCTION_DATASETS),
                         set(oneclick.DATASETS))
        self.assertEqual(oneclick.BENCHMARK_DATASETS, ("oxford", "uma-vi", "kitti360"))
        self.assertEqual(oneclick.RECONSTRUCTION_DATASETS, ("tumvi", "scarf"))
        text = " ".join(oneclick.make_parser().format_help().split())
        self.assertIn("paper benchmark profiles: oxford, uma-vi, kitti360", text)
        self.assertIn("indoor reconstruction profiles: tumvi, scarf", text)

    def test_every_dataset_has_its_profile_and_runner(self):
        for dataset in oneclick.DATASETS.values():
            self.assertTrue((oneclick.REPO_ROOT / "config" / dataset.config_dir / oneclick.PROFILE_NAME).is_file())
            self.assertTrue((oneclick.SCRIPT_DIR / dataset.runner).is_file())
        import evaluate_vistream_run
        for dataset in oneclick.DATASETS.values():
            self.assertIn(dataset.evaluator_profile, evaluate_vistream_run.PROFILE_TRACKING_PROTOCOLS)


class RecordTests(unittest.TestCase):
    def test_a_resumed_call_keeps_the_earlier_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.dict(os.environ, ENVIRONMENT, clear=False):
                plan = oneclick.make_plan(arguments(run_dir=str(Path(directory) / "run")))
            plan.log_dir.mkdir(parents=True)
            (plan.log_dir / "oneclick.json").write_text(json.dumps(
                {"dataset": "tumvi", "commit": "abc", "command": ["first"], "stages": {"run": {"seconds": 1}}}))
            record = oneclick.load_record(plan)
            self.assertEqual(record["stages"], {"run": {"seconds": 1}})
            self.assertEqual(record["invocations"], [{"commit": "abc", "command": ["first"], "stages": ["run"]}])
            self.assertEqual(plan.stage_key("display"), "display-offline")
            self.assertEqual(plan.stage_key("run"), "run")


class RenderTests(unittest.TestCase):
    def test_a_render_of_an_earlier_cloud_is_moved_aside_and_drawn_again(self):
        import yaml

        with tempfile.TemporaryDirectory() as directory:
            display = Path(directory)
            figures, config = display / "work" / "figures", display / "work" / "config"
            figures.mkdir(parents=True)
            config.mkdir()
            stem = "room1-view-az-90-el90-top"
            for suffix in (".png", ".json"):
                (figures / (stem + suffix)).write_text("")
            (config / ("render-" + stem + ".yaml")).write_text(yaml.safe_dump(
                {"manifest": "work/fullres-offline-cap4/manifest.json", "keep_mask": {"sha256": "k"}}))
            sequence = display / "sequence.yaml"
            with mock.patch.object(oneclick, "view_cloud", return_value=(display / "work/fullres-offline-cap4", "k")):
                self.assertTrue(oneclick.current_render(sequence, figures, "top"))
            with mock.patch.object(oneclick, "view_cloud",
                                   return_value=(display / "work/fullres-offline-cap4-max3", "k")):
                self.assertFalse(oneclick.current_render(sequence, figures, "top"))
            earlier = figures / "earlier-fullres-offline-cap4"
            self.assertEqual(sorted(p.name for p in earlier.iterdir()),
                             sorted([stem + ".json", stem + ".png", "render-" + stem + ".yaml"]))
            self.assertFalse(list(figures.glob("*.png")))
            self.assertFalse(oneclick.current_render(sequence, figures, "top"))   # nothing left to skip


class CheckTests(unittest.TestCase):
    def test_a_workspace_of_another_checkout_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = root / "ws/.catkin_tools/profiles/default/config.yaml"
            profile.parent.mkdir(parents=True)
            profile.write_text("source_space: {}\n".format(root / "elsewhere"))
            bag = root / "a.bag"
            bag.write_text("")
            for name in ("hs", "src"):
                (root / name).mkdir()
            environment = dict(ENVIRONMENT, VISTREAM_WS=str(root / "ws"), MODEL_PYTHON=str(root / "hs"),
                               HORIZONSTREAM_SOURCE_PATH=str(root / "src"), VISTREAM_OUTPUT=str(root / "runs"))
            with mock.patch.dict(os.environ, environment, clear=False), \
                    mock.patch.object(oneclick, "offline_modules_missing", return_value=None):
                plan = oneclick.make_plan(arguments(bag=str(bag)))
                problems = oneclick.check_environment(plan)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn("not this checkout", problems[0])
                profile.write_text("source_space: {}\n".format(oneclick.REPO_ROOT))
                self.assertEqual(oneclick.check_environment(plan), [])
                (root / "runs/run").mkdir(parents=True)
                self.assertIn("already exists", " ".join(oneclick.check_environment(plan)))
            (root / "runs/run").rmdir()
            profile.write_text("source_space: {}\n".format(oneclick.REPO_ROOT))
            with mock.patch.dict(os.environ, environment, clear=False), \
                    mock.patch.object(oneclick, "offline_modules_missing",
                                      return_value="ModuleNotFoundError: No module named 'gtsam'"):
                problems = oneclick.check_environment(oneclick.make_plan(arguments(bag=str(bag))))
                self.assertEqual(len(problems), 1, problems)
                self.assertIn("--no-offline", problems[0])
                self.assertEqual(oneclick.check_environment(oneclick.make_plan(arguments(bag=str(bag), offline=False))),
                                 [])
                self.assertEqual(oneclick.check_environment(oneclick.make_plan(
                    arguments(bag=str(bag), skip=["display"]))), [])

    def test_a_new_workspace_is_created_but_not_inside_another_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bag = root / "a.bag"
            bag.write_text("")
            for name in ("hs", "src"):
                (root / name).mkdir()
            environment = dict(ENVIRONMENT, VISTREAM_WS=str(root / "new_ws"), MODEL_PYTHON=str(root / "hs"),
                               HORIZONSTREAM_SOURCE_PATH=str(root / "src"), VISTREAM_OUTPUT=str(root / "runs"))
            with mock.patch.dict(os.environ, environment, clear=False), \
                    mock.patch.object(oneclick, "offline_modules_missing", return_value=None):
                self.assertEqual(oneclick.check_environment(oneclick.make_plan(arguments(bag=str(bag)))), [])
                problems = oneclick.check_environment(oneclick.make_plan(arguments(bag=str(bag), skip=["build"])))
                self.assertIn("VISTREAM_WS does not exist", " ".join(problems))
                (root / ".catkin_tools").mkdir()                   # the folder above is a catkin workspace
                problems = oneclick.check_environment(oneclick.make_plan(arguments(bag=str(bag))))
                self.assertEqual(len(problems), 1, problems)
                self.assertIn("inside the catkin workspace", problems[0])

    def test_mapping_only_needs_a_finished_run_but_no_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            run.mkdir()
            (run / "completed.marker").write_text("")
            environment = dict(ENVIRONMENT, VISTREAM_WS=str(root / "missing_ws"), MODEL_PYTHON="/missing/python",
                               HORIZONSTREAM_SOURCE_PATH="/missing/src")
            with mock.patch.dict(os.environ, environment, clear=False), \
                    mock.patch.object(oneclick, "offline_modules_missing", return_value=None):
                plan = oneclick.make_plan(arguments(bag=str(root / "a.bag"), run_dir=str(run),
                                                    skip=["build", "run", "evaluate"]))
                self.assertEqual(plan.stages, ("display",))
                self.assertEqual(oneclick.check_environment(plan), [])
                plan = oneclick.make_plan(arguments(bag=str(root / "a.bag"), run_dir=str(run),
                                                    skip=["build", "run", "evaluate"], offline_appearance=True))
                self.assertIn("SALAD_BACKBONE and SALAD_WEIGHTS", " ".join(oneclick.check_environment(plan)))

    def test_the_offline_import_check(self):
        self.assertIsNotNone(oneclick.offline_modules_missing("/nonexistent/python"))
        if _has_offline_modules():
            self.assertIsNone(oneclick.offline_modules_missing(sys.executable))
        else:
            self.assertIn("No module named", oneclick.offline_modules_missing(sys.executable))


class PreflightTests(unittest.TestCase):
    """vistream.sh --check: every tool and setting, with fake executables in a temporary folder."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name in ("catkin", "roslaunch"):
            self.executable(self.bin / name, "exit 0")
        self.good_python = self.executable(self.root / "python", "exit 0")
        self.ros_setup = self.root / "ros/setup.bash"
        self.ros_setup.parent.mkdir()
        self.ros_setup.write_text("")
        source = self.root / "HorizonStream"
        (source / "horizonstream").mkdir(parents=True)
        (source / "checkpoints").mkdir()
        (source / "checkpoints/HorizonStream.pt").write_text("")
        env_file = self.root / "vistream.env"
        env_file.write_text("")
        self.environment = {
            "PATH": str(self.bin), "VISTREAM_ENV_FILE": str(env_file), "VISTREAM_WS": str(self.root / "ws"),
            "HORIZONSTREAM_SOURCE_PATH": str(source), "VISTREAM_PYTHON": str(self.good_python),
            "MODEL_PYTHON": str(self.good_python), "RENDER_PYTHON": "", "OFFLINE_PYTHON": str(self.good_python),
            "MODEL_CHECKPOINT": "", "LD_PRELOAD_MODEL": "", "VISTREAM_LAPACK_LIBRARY": "",
            "SALAD_BACKBONE": "", "SALAD_WEIGHTS": ""}

    def tearDown(self):
        self.directory.cleanup()

    @staticmethod
    def executable(path, body):
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)
        return path

    def checks(self, offline=True, appearance=False, **overrides):
        with mock.patch.dict(os.environ, dict(self.environment, **overrides), clear=False), \
                mock.patch.object(oneclick, "ROS_SETUP", self.ros_setup):
            return {check.name: check for check in oneclick.run_checks(offline, appearance)}

    def test_a_complete_setup_passes(self):
        checks = self.checks()
        self.assertTrue(all(check.ok for check in checks.values()), [c for c in checks.values() if not c.ok])
        for name in ("vistream.env", "ROS Noetic", "roslaunch", "catkin", "VISTREAM_WS", "HORIZONSTREAM_SOURCE_PATH",
                     "checkpoint", "VISTREAM_PYTHON", "MODEL_PYTHON", "RENDER_PYTHON", "OFFLINE_PYTHON"):
            self.assertIn(name, checks)
        self.assertNotIn("LD_PRELOAD_MODEL", checks)          # optional: checked only when set
        self.assertNotIn("SALAD_BACKBONE", checks)
        self.assertNotIn("OFFLINE_PYTHON", self.checks(offline=False))
        with mock.patch("sys.stdout"):
            self.assertEqual(oneclick.report_checks(list(checks.values())), 0)

    def test_every_failure_is_reported_with_its_fix(self):
        bad_python = self.executable(self.root / "bad_python",
                                     "echo \"ModuleNotFoundError: No module named 'torch'\" >&2; exit 1")
        (self.bin / "catkin").unlink()
        self.ros_setup.unlink()
        checks = self.checks(appearance=True, MODEL_PYTHON=str(bad_python), OFFLINE_PYTHON=str(self.root / "none"),
                             HORIZONSTREAM_SOURCE_PATH=str(self.root / "missing"), MODEL_CHECKPOINT="",
                             LD_PRELOAD_MODEL=str(self.root / "libffi.so.7"), VISTREAM_ENV_FILE=str(self.root / "no.env"))
        failed = {name for name, check in checks.items() if not check.ok}
        self.assertEqual(failed, {"vistream.env", "ROS Noetic", "catkin", "HORIZONSTREAM_SOURCE_PATH", "checkpoint",
                                  "MODEL_PYTHON", "OFFLINE_PYTHON", "LD_PRELOAD_MODEL", "SALAD_BACKBONE", "SALAD_WEIGHTS"})
        self.assertIn("No module named 'torch'", checks["MODEL_PYTHON"].detail)
        self.assertIn("python3-catkin-tools", checks["catkin"].fix)
        self.assertIn("--no-offline", checks["OFFLINE_PYTHON"].fix)
        self.assertIn("huggingface.co", checks["checkpoint"].fix)
        for check in checks.values():
            self.assertTrue(check.ok or check.fix, check.name)
        with mock.patch("sys.stdout", new_callable=__import__("io").StringIO) as output:
            self.assertEqual(oneclick.report_checks(list(checks.values())), 1)
        printed = output.getvalue()
        self.assertIn("10 of {} checks failed".format(len(checks)), printed)
        self.assertIn("fix: sudo apt install python3-catkin-tools", printed)

    def test_main_runs_the_check_without_a_bag(self):
        with mock.patch.dict(os.environ, dict(self.environment, PATH=str(self.root / "empty")), clear=False), \
                mock.patch.object(oneclick, "ROS_SETUP", self.ros_setup), mock.patch("sys.stdout"):
            self.assertEqual(oneclick.main(["--check"]), 1)      # neither catkin nor roslaunch
        with mock.patch.dict(os.environ, self.environment, clear=False), \
                mock.patch.object(oneclick, "ROS_SETUP", self.ros_setup), mock.patch("sys.stdout"):
            self.assertEqual(oneclick.main(["--check"]), 0)
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            oneclick.main([])                                    # a run needs DATASET and BAG

    def test_a_workspace_of_another_checkout_fails_the_check(self):
        profile = self.root / "ws/.catkin_tools/profiles/default/config.yaml"
        profile.parent.mkdir(parents=True)
        profile.write_text("source_space: {}\n".format(self.root / "elsewhere"))
        self.assertFalse(self.checks()["VISTREAM_WS"].ok)


class ImageTests(unittest.TestCase):
    def image(self, encoding, array):
        return SimpleNamespace(encoding=encoding, height=array.shape[0], width=array.shape[1], is_bigendian=0,
                               data=array.tobytes())

    def test_decoding(self):
        import cv2

        grey = np.arange(12, dtype=np.uint16).reshape(3, 4) * 4096
        self.assertTrue(np.array_equal(oneclick.decode_image(self.image("mono16", grey), cv2, np),
                                       (grey >> 8).astype(np.uint8)))
        rgb = np.random.default_rng(0).integers(0, 256, (3, 4, 3), dtype=np.uint8)
        self.assertTrue(np.array_equal(oneclick.decode_image(self.image("rgb8", rgb), cv2, np), rgb[..., ::-1]))
        ok, png = cv2.imencode(".png", rgb)
        compressed = SimpleNamespace(format="png", data=png.tobytes())
        self.assertTrue(np.array_equal(oneclick.decode_image(compressed, cv2, np), rgb))
        with self.assertRaises(oneclick.StageError):
            oneclick.decode_image(self.image("yuv422", rgb), cv2, np)

    def test_images_zip_from_a_bag(self):
        try:
            import rosbag
            import rospy
            from sensor_msgs.msg import Image
        except ImportError:
            self.skipTest("ROS Python packages unavailable")
        with tempfile.TemporaryDirectory() as directory:
            bag_path, archive = Path(directory) / "a.bag", Path(directory) / "images.zip"
            with rosbag.Bag(str(bag_path), "w") as bag:
                for index in range(3):
                    message = Image(height=2, width=2, encoding="mono8", step=2, data=bytes([index] * 4))
                    message.header.stamp = rospy.Time(100 + index, 5)
                    bag.write("/cam0/image_raw", message, message.header.stamp)
            self.assertEqual(oneclick.write_images_zip(bag_path, "/cam0/image_raw", archive), 3)
            with zipfile.ZipFile(archive) as stored:
                self.assertEqual(stored.namelist(), ["cam0/{}.000000005.jpg".format(100 + i) for i in range(3)])
            with self.assertRaises(oneclick.StageError):
                oneclick.write_images_zip(bag_path, "/other", Path(directory) / "none.zip")
            self.assertFalse((Path(directory) / "none.zip.partial").exists())

    def test_camera_topic_reads_the_kalibr_file(self):
        for dataset, topic in (("tumvi", "/cam0/image_raw"), ("uma-vi", "/cam2/image_raw"),
                               ("scarf", "/insta/cam0/image_raw/compressed")):
            calibration = oneclick.REPO_ROOT / "config" / oneclick.DATASETS[dataset].config_dir / \
                "kalibr_imucam_chain.yaml"
            self.assertEqual(oneclick.camera_topic(calibration), topic)


if __name__ == "__main__":
    unittest.main()
