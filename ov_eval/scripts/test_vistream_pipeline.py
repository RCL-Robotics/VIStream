#!/usr/bin/env python3

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("vistream_pipeline.py")
SPEC = importlib.util.spec_from_file_location("vistream_pipeline", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class VistreamPipelineTest(unittest.TestCase):
    def parse(self, *arguments):
        return MODULE.make_parser().parse_args(arguments)

    def test_standalone_figures_do_not_require_a_runtime_profile(self):
        for action, script in (
            ("plot-pointcloud", "visualize_vistream_pointcloud.py"),
            ("plot-trajectories", "visualize_vistream_trajectories.py"),
        ):
            args = self.parse(
                action,
                "--config",
                "/tmp/figure.yaml",
                "--output-dir",
                "/tmp/figures",
                "--base-dir",
                "/tmp/data",
                "--python",
                "/tmp/env/bin/python",
            )
            invocation = MODULE.build_figure_invocation(args)
            self.assertEqual(invocation.command[0], "/tmp/env/bin/python")
            self.assertEqual(Path(invocation.command[1]).name, script)
            self.assertEqual(invocation.command[-2:], ("--base-dir", "/tmp/data"))

    def test_display_forwards_everything_to_the_display_tool(self):
        args = self.parse("display", "render", "/tmp/seq.yaml", "--view", "-", "--crop", "--cut", "-1", "0", "0", "5")
        invocation = MODULE.build_display_invocation(args)
        self.assertEqual(Path(invocation.command[1]).name, "vistream_display.py")
        self.assertEqual(
            invocation.command[2:],
            ("render", "/tmp/seq.yaml", "--view", "-", "--crop", "--cut", "-1", "0", "0", "5"),
        )

    def test_pointcloud_cache_is_explicitly_forwarded(self):
        args = self.parse(
            "plot-pointcloud",
            "--config",
            "/tmp/rgb.yaml",
            "--output-dir",
            "/tmp/rerender",
            "--cache",
            "/tmp/previous/cloud.npz",
        )
        invocation = MODULE.build_figure_invocation(args)
        self.assertEqual(
            invocation.command[-2:], ("--cache", "/tmp/previous/cloud.npz")
        )

    def test_profiles_cover_the_supported_experiments(self):
        self.assertEqual(set(MODULE.PROFILES), {"oxford", "tumvi", "uma-vi", "kitti360", "scarf"})
        for profile in MODULE.PROFILES.values():
            self.assertNotIn("VIStream", profile.description)

    def test_kitti360_profile_matches_the_one_command_entry_point(self):
        import vistream_oneclick

        run = MODULE.build_run_invocation(self.parse("run", "kitti360", "--dry-run"))
        dataset = vistream_oneclick.DATASETS["kitti360"]
        self.assertEqual(Path(run.command[0]).name, dataset.runner)
        self.assertTrue(Path(run.command[0]).is_file())
        self.assertEqual(run.environment["EXPERIMENT_PROFILE"], "kitti360")
        self.assertEqual(run.environment["MODEL_CY"], dataset.run_environment["MODEL_CY"])
        config = Path(run.environment["CONFIG"])
        self.assertEqual(config.parent.name, dataset.config_dir)
        self.assertTrue(config.is_file())
        evaluate = MODULE.build_evaluate_invocation(
            self.parse("evaluate", "kitti360", "--run-dir", "/tmp/run", "--ground-truth", "/tmp/gt.txt")
        )
        self.assertEqual(evaluate.command[2], "kitti360")
        visualize = MODULE.build_visualize_invocation(
            self.parse("visualize", "kitti360", "--run-dir", "/tmp/run")
        )
        self.assertIn("export_vistream_pointcloud.py", visualize.command[1])

    def test_scarf_profile_matches_the_one_command_entry_point(self):
        import vistream_oneclick

        run = MODULE.build_run_invocation(self.parse("run", "scarf", "--dry-run"))
        dataset = vistream_oneclick.DATASETS["scarf"]
        self.assertEqual(Path(run.command[0]).name, dataset.runner)
        self.assertEqual(run.environment["EXPERIMENT_PROFILE"], "scarf")
        for name in ("MODEL_FX", "MODEL_FY", "MODEL_CX", "MODEL_CY"):
            self.assertEqual(run.environment[name], dataset.run_environment[name])
        config = Path(run.environment["CONFIG"])
        self.assertEqual(config.parent.name, "scarf")
        self.assertTrue(config.is_file())
        evaluate = MODULE.build_evaluate_invocation(
            self.parse("evaluate", "scarf", "--run-dir", "/tmp/run", "--ground-truth", "/tmp/gt.txt")
        )
        self.assertEqual(evaluate.command[2], "scarf")

    def runner_defaults(self, invocation):
        """OUTPUT_ROOT, RUN_DIR and EXPERIMENT_LABEL as the runner resolves them from its defaults block."""
        runner = Path(invocation.command[0]).read_text(encoding="utf-8")
        header = runner[: runner.index("\nfail() {")]
        environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CATKIN_WS": "/ws"}
        environment.update(invocation.environment)
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "defaults.sh"
            script.write_text(header + '\nprintf "%s\\n" "$OUTPUT_ROOT" "$RUN_DIR" "$EXPERIMENT_LABEL"\n')
            output = subprocess.run(
                ["bash", str(script)], env=environment, check=True, stdout=subprocess.PIPE,
                universal_newlines=True,
            ).stdout.splitlines()
        return output[0], output[1], output[2]

    def test_shared_runner_writes_into_the_profile_output_directory(self):
        for profile in ("kitti360", "scarf", "tumvi"):
            with self.subTest(profile=profile):
                run = MODULE.build_run_invocation(self.parse("run", profile, "--dry-run"))
                self.assertEqual(Path(run.command[0]).name, "run_stream.sh")
                output_root, run_dir, label = self.runner_defaults(run)
                self.assertEqual(output_root, "/ws/output/vistream/" + profile)
                self.assertTrue(run_dir.startswith("/ws/output/vistream/{}/{}_".format(profile, profile)))
                self.assertEqual(label, profile + " VIStream")

    def test_uma_vi_profile_uses_dataset_runner_and_unified_evaluator(self):
        run = MODULE.build_run_invocation(self.parse("run", "uma-vi", "--dry-run"))
        self.assertEqual(Path(run.command[0]).name, "run_uma_vi_stream.sh")
        self.assertEqual(run.environment["EXPERIMENT_PROFILE"], "uma-vi")
        self.assertEqual(
            Path(run.environment["CONFIG"]).name,
            "estimator_config.yaml",
        )
        self.assertEqual(run.environment["DRY_RUN"], "1")

        config = Path(run.environment["CONFIG"])
        text = config.read_text(encoding="utf-8")
        self.assertIn("init_ff3d_feature_pc_constraint_weight: 0.5", text)

        wrapper = Path(run.command[0]).read_text(encoding="utf-8")
        self.assertIn("estimator_config.yaml", wrapper)

        evaluate = MODULE.build_evaluate_invocation(
            self.parse(
                "evaluate",
                "uma-vi",
                "--run-dir",
                "/tmp/run",
                "--ground-truth",
                "/tmp/gt.csv",
            )
        )
        self.assertEqual(Path(evaluate.command[1]).name, "evaluate_vistream_run.py")
        self.assertEqual(evaluate.command[2], "uma-vi")

        unsupported = self.parse(
            "evaluate",
            "uma-vi",
            "--run-dir",
            "/tmp/run",
            "--ground-truth",
            "/tmp/gt.csv",
            "--alignments",
            "posyaw",
        )
        with self.assertRaisesRegex(ValueError, "only se3 and sim3"):
            MODULE.build_evaluate_invocation(unsupported)

    def test_named_run_options_and_advanced_environment_are_forwarded(self):
        invocation = MODULE.build_run_invocation(
            self.parse(
                "run",
                "oxford",
                "--run-dir",
                "/tmp/run",
                "--bag-duration",
                "45",
                "--set",
                "VERBOSITY=INFO",
            )
        )
        self.assertEqual(invocation.environment["RUN_DIR"], "/tmp/run")
        self.assertEqual(invocation.environment["BAG_DURATION"], "45.0")
        self.assertEqual(invocation.environment["VERBOSITY"], "INFO")

    def test_oxford_profile_defaults_to_the_stable_profile(self):
        invocation = MODULE.build_run_invocation(
            self.parse("run", "oxford", "--dry-run")
        )
        self.assertEqual(
            Path(invocation.environment["CONFIG"]).name,
            "estimator_config.yaml",
        )
        config = Path(invocation.environment["CONFIG"]).read_text(encoding="utf-8")
        self.assertIn("opt_scale_filter_measurement_sigma: 0.03", config)
        runner = Path(invocation.command[0]).read_text(encoding="utf-8")
        self.assertIn("validate_model_protocol", runner)

    def test_tumvi_evaluation_uses_unified_single_file_evaluator(self):
        invocation = MODULE.build_evaluate_invocation(
            self.parse(
                "evaluate",
                "tumvi",
                "--run-dir",
                "/tmp/run",
                "--alignments",
                "se3",
                "sim3",
            )
        )
        self.assertEqual(Path(invocation.command[1]).name, "evaluate_vistream_run.py")
        alignment_index = invocation.command.index("--alignments")
        self.assertEqual(
            invocation.command[alignment_index + 1 : alignment_index + 3],
            ("se3", "sim3"),
        )

    def test_unified_evaluation_forwards_reconstruction_protocol(self):
        invocation = MODULE.build_evaluate_invocation(
            self.parse(
                "evaluate",
                "oxford",
                "--run-dir",
                "/tmp/run",
                "--reconstruction-ground-truth",
                "/tmp/surface.ply",
                "--reconstruction-threshold",
                "0.05",
                "--reconstruction-threshold",
                "0.1",
                "--reconstruction-voxel-size",
                "0.02",
                "--reconstruction-max-points",
                "200000",
            )
        )
        self.assertEqual(invocation.command.count("--reconstruction-threshold"), 2)
        self.assertEqual(
            invocation.command[
                invocation.command.index("--reconstruction-ground-truth") + 1
            ],
            "/tmp/surface.ply",
        )
        self.assertEqual(
            invocation.command[
                invocation.command.index("--reconstruction-max-points") + 1
            ],
            "200000",
        )

    def test_reconstruction_evaluation_uses_canonical_artifact_and_explicit_protocol(
        self,
    ):
        invocation = MODULE.build_reconstruction_evaluate_invocation(
            self.parse(
                "evaluate-reconstruction",
                "oxford",
                "--run-file",
                "/tmp/run/run.vistream.h5",
                "--ground-truth",
                "/tmp/gt.npy",
                "--threshold",
                "0.05",
                "--threshold",
                "0.1",
                "--primary-threshold",
                "0.05",
                "--voxel-size",
                "0.02",
                "--pixel-stride",
                "4",
                "--python",
                "/usr/bin/python3",
            )
        )
        self.assertEqual(invocation.command[0], "/usr/bin/python3")
        self.assertIn("evaluate_vistream_reconstruction.py", invocation.command[1])
        self.assertEqual(
            invocation.command[invocation.command.index("--run") + 1],
            "/tmp/run/run.vistream.h5",
        )
        self.assertEqual(
            invocation.command[invocation.command.index("--dataset-profile") + 1],
            "oxford",
        )
        self.assertEqual(invocation.command.count("--threshold"), 2)
        self.assertEqual(
            invocation.command[invocation.command.index("--output") + 1],
            "/tmp/run/reconstruction_evaluation.json",
        )
        self.assertNotIn("--prediction-to-reference", invocation.command)

    def test_package_action_builds_a_single_artifact_invocation(self):
        invocation = MODULE.build_package_invocation(
            self.parse(
                "package",
                "--run-dir",
                "/tmp/run",
                "--output",
                "/tmp/output.vistream.h5",
                "--pose-tolerance",
                "0.00001",
                "--force",
                "--python",
                "/usr/bin/python3",
            )
        )
        self.assertEqual(invocation.command[0], "/usr/bin/python3")
        self.assertIn("package_vistream_run.py", invocation.command[1])
        self.assertEqual(
            invocation.command[invocation.command.index("--run-dir") + 1], "/tmp/run"
        )
        self.assertEqual(
            invocation.command[invocation.command.index("--output") + 1],
            "/tmp/output.vistream.h5",
        )
        self.assertIn("--force", invocation.command)

    def test_pointcloud_export_is_an_explicit_lazy_action(self):
        invocation = MODULE.build_reconstruction_export_invocation(
            self.parse(
                "export-reconstruction",
                "--run-file",
                "/tmp/run/run.vistream.h5",
                "--output",
                "/tmp/run/reconstruction.ply",
                "--scale-mode",
                "final",
                "--pixel-stride",
                "4",
                "--max-points",
                "100000",
            )
        )
        self.assertIn("export_vistream_pointcloud.py", invocation.command[1])
        self.assertEqual(
            invocation.command[invocation.command.index("--scale-mode") + 1], "final"
        )
        self.assertEqual(
            invocation.command[invocation.command.index("--max-points") + 1], "100000"
        )

    def test_visualization_defaults_to_lazy_canonical_depth_export(self):
        invocation = MODULE.build_visualize_invocation(
            self.parse("visualize", "oxford", "--run-dir", "/tmp/run")
        )
        self.assertEqual(invocation.command[0], sys.executable)
        self.assertIn("export_vistream_pointcloud.py", invocation.command[1])
        self.assertEqual(
            invocation.command[invocation.command.index("--run") + 1],
            "/tmp/run/run.vistream.h5",
        )
        self.assertEqual(
            invocation.command[invocation.command.index("--output") + 1],
            "/tmp/run/analysis/vistream_reconstruction/reconstruction.ply",
        )
        self.assertEqual(
            invocation.command[invocation.command.index("--pixel-stride") + 1], "4"
        )
        self.assertEqual(
            invocation.command[invocation.command.index("--max-points") + 1], "1000000"
        )

    def test_visualization_forwards_export_options_after_separator(self):
        arguments = MODULE.parse_cli(
            MODULE.make_parser(),
            ["visualize", "tumvi", "--run-dir", "/tmp/run", "--", "--confidence-min", "2"],
        )
        invocation = MODULE.build_visualize_invocation(arguments)
        self.assertEqual(invocation.command[-2:], ("--confidence-min", "2"))

    def test_legacy_visualizer_modes_are_gone(self):
        with self.assertRaises(SystemExit):
            self.parse("visualize", "oxford", "--run-dir", "/tmp/run", "--mode", "runtime")

    def test_invalid_environment_name_is_rejected(self):
        arguments = self.parse("run", "tumvi", "--set", "BAD-NAME=value")
        with self.assertRaisesRegex(ValueError, "invalid environment"):
            MODULE.build_run_invocation(arguments)


if __name__ == "__main__":
    unittest.main()
