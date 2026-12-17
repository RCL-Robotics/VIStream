import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import h5py
import numpy as np
import yaml

from test_vistream_pose_scale import write_runtime_scale
import visualize_vistream_pointcloud as viewer
from vistream_pose_scale import MISSING_RUNTIME_SCALE

# The estimator's runtime scale of the fixture: none for the first Depth frame.
FIXTURE_SCALES = (np.nan, 10.0, 10.0, 10.0, 10.0)
FIXTURE_VALID = (0, 1, 1, 1, 1)


def replace_runtime_scale(h5, scales, valid):
    for name in ("pose_depth_scale", "reconstruction/pose_depth_scale",
                 "reconstruction/pose_depth_scale_valid"):
        if name in h5:
            del h5[name]
    write_runtime_scale(h5, scales, valid)


class PointcloudTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.times = 100 + np.arange(5) * 0.2
        self.poses = np.tile(np.eye(4), (5, 1, 1))
        self.poses[:, 0, 3] = 10 + np.arange(5) * 0.1
        model = np.tile(np.eye(4), (5, 1, 1))
        model[:, 0, 3] = np.arange(5) * 0.01
        self.k = np.array([[2.0, 0, 1], [0, 2.0, 0.5], [0, 0, 1]])
        with h5py.File(self.root / "run.h5", "w") as h5:
            h5.attrs.update(schema_name="vistream.run", schema_version=1)
            rec, track = h5.create_group("reconstruction"), h5.create_group("tracking")
            for group in (rec, track):
                group["timestamp_camera"] = self.times
                group["T_G_C"] = self.poses
            rec["depth_model"] = np.ones((5, 2, 3), dtype=np.float32)
            rec["intrinsics"] = np.tile(self.k, (5, 1, 1))
            rec["confidence"] = np.ones((5, 2, 3), dtype=np.float32)
            track["evaluation_eligible"] = np.ones(5, dtype=np.uint8)
            write_runtime_scale(h5, FIXTURE_SCALES, FIXTURE_VALID)
        np.savez(
            self.root / "poses.npz",
            timestamps_camera=self.times,
            model_indices=np.arange(5),
            T_vio=self.poses,
            T_hs=model,
        )
        self.rgb = np.arange(5 * 2 * 3 * 3, dtype=np.uint8).reshape(5, 2, 3, 3)
        np.savez(
            self.root / "rgb.npz",
            rgb=self.rgb,
            timestamps_camera=self.times,
            intrinsics=self.k,
        )
        self.cfg = {
            "schema_version": 1,
            "inputs": {
                "run": "run.h5",
                "poses": "poses.npz",
                "images": {"mode": "model_rgb_npz", "path": "rgb.npz"},
            },
            "scale": dict(viewer.DEFAULTS["scale"]),
            "sampling": dict(
                viewer.DEFAULTS["sampling"], pixel_stride=1, max_points=100
            ),
            "rendering": dict(
                viewer.DEFAULTS["rendering"], figsize_inches=[3, 2], dpi=40
            ),
        }
        self.files = viewer.resolve_inputs(self.cfg, self.root)

    def test_materialization_scales_depth_once_and_preserves_metric_translation(self):
        rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = [10, 20, 30]
        points, rows, cols = viewer.frame_points(
            np.array([[2.0]]), np.eye(3), pose, 3, self.cfg["sampling"]
        )
        np.testing.assert_array_equal(points, [[16, 20, 30]])
        np.testing.assert_array_equal(rows, [0])
        np.testing.assert_array_equal(cols, [0])

    def test_orthographic_view_is_a_rigid_projection_without_geometry_rescaling(self):
        points = np.array([[1.0, 2.0, 3.0], [-1.0, 4.0, 2.0]])
        np.testing.assert_allclose(
            viewer.project_points(points, 0, 0), points[:, [1, 2, 0]]
        )
        projected = viewer.project_points(points, -60, 30)
        np.testing.assert_allclose(
            np.linalg.norm(projected, axis=1), np.linalg.norm(points, axis=1)
        )

    def test_pixel_identity_survives_confidence_and_metric_z_filter(self):
        cfg = dict(self.cfg["sampling"], confidence_min=0.5, depth_max_m=5.0)
        depth = np.array([[1.0, np.nan, 2.0], [3.0, 4.0, -1.0]])
        conf = np.array([[0.8, 0.9, 0.1], [0.9, 0.9, 0.9]])
        points, rows, cols = viewer.frame_points(
            depth, self.k, self.poses[0], 2.0, cfg, conf
        )
        np.testing.assert_array_equal(rows, [0])
        np.testing.assert_array_equal(cols, [0])
        self.assertEqual(len(points), 1)

    def test_startup_is_omitted_and_render_stride_does_not_change_scale_history(self):
        arrays, geometry, history, frames, _ = viewer.collect_geometry(
            self.cfg, self.files
        )
        self.assertEqual(geometry["initialized_depth_frames"], 4)
        self.assertEqual(set(arrays["frame_indices"]), {1, 2, 3, 4})
        np.testing.assert_allclose(arrays["scales"], 10)
        sampled = copy.deepcopy(self.cfg)
        sampled["sampling"]["frame_stride"] = 2
        _, _, sparse_history, sparse_frames, _ = viewer.collect_geometry(
            sampled, self.files
        )
        self.assertEqual(history, sparse_history)
        self.assertEqual([f["frame_index"] for f in sparse_frames], [1, 3])

    def test_original_color_matches_exact_surviving_frame_and_pixel(self):
        self.cfg["sampling"].update(max_points=9, voxel_size_m=0.01, seed=4)
        arrays, geometry, _, _, intrinsics = viewer.collect_geometry(
            self.cfg, self.files
        )
        rgb, _ = viewer.colorize_original(
            self.cfg, self.files, arrays, geometry, intrinsics
        )
        expected = self.rgb[
            arrays["frame_indices"], arrays["pixel_rows"], arrays["pixel_columns"]
        ]
        np.testing.assert_array_equal(rgb, expected)
        before = arrays["points"].copy()
        arrays["rgb"] = rgb
        viewer.point_colors(arrays, self.cfg["rendering"])
        viewer.point_colors(arrays, dict(self.cfg["rendering"], color_source="time"))
        np.testing.assert_array_equal(arrays["points"], before)

    def test_other_run_sidecar_is_rejected(self):
        with h5py.File(self.root / "run.h5", "a") as h5:
            h5["tracking/T_G_C"][2, 0, 3] += 1
        with self.assertRaisesRegex(ValueError, "does not match"):
            viewer.collect_geometry(self.cfg, self.files)

    def test_rejected_depth_frames_keep_their_scale_history(self):
        with h5py.File(self.root / "run.h5", "a") as h5:
            h5["reconstruction/accepted"] = [1, 1, 0, 1, 1]
        arrays, geometry, history, _, _ = viewer.collect_geometry(self.cfg, self.files)
        self.assertEqual(len(history), 5)
        self.assertEqual(set(arrays["frame_indices"]), {1, 3, 4})
        self.assertEqual(geometry["rejected_depth_frames"], 1)

    def rewrite_reconstruction(self, order, extra_time=None):
        """Store reconstruction rows in this file order; index -1 is an extra frame without a scale."""
        times = np.append(self.times, np.nan if extra_time is None else extra_time)
        poses = np.concatenate([self.poses, np.eye(4)[None]])
        scales = np.append(FIXTURE_SCALES, np.nan)[order]
        valid = np.append(FIXTURE_VALID, 0)[order]
        with h5py.File(self.root / "run.h5", "a") as h5:
            replace_runtime_scale(h5, scales, valid)
            rec = h5["reconstruction"]
            for name in ("timestamp_camera", "T_G_C", "depth_model", "intrinsics", "confidence"):
                del rec[name]
            rec["timestamp_camera"] = times[order]
            rec["T_G_C"] = poses[order]
            rec["depth_model"] = np.ones((len(order), 2, 3), dtype=np.float32)
            rec["intrinsics"] = np.tile(self.k, (len(order), 1, 1))
            rec["confidence"] = np.ones((len(order), 2, 3), dtype=np.float32)

    def test_out_of_order_rendered_or_duplicate_depth_is_rejected(self):
        self.rewrite_reconstruction([0, 2, 1, 3, 4])
        with self.assertRaisesRegex(ValueError, "rendered Depth timestamps"):
            viewer.collect_geometry(self.cfg, self.files)
        self.rewrite_reconstruction([0, 1, 1, 2, 3, 4])
        with self.assertRaisesRegex(ValueError, "distinct"):
            viewer.collect_geometry(self.cfg, self.files)

    def runtime_cfg(self, scales=(np.nan, 2.0, 3.0, -1.0, 5.0), valid=(0, 1, 1, 0, 1)):
        """Package runtime scales; rows 0 and 3 have none (row 3's value is unused)."""
        with h5py.File(self.root / "run.h5", "a") as h5:
            replace_runtime_scale(h5, scales, valid)
        cfg = copy.deepcopy(self.cfg)
        cfg["scale"] = {"source": "runtime", "timestamp_tolerance_s": 1e-5}
        return cfg

    def test_runtime_scale_applies_per_depth_frame(self):
        cfg = self.runtime_cfg()
        arrays, geometry, history, frames, _ = viewer.collect_geometry(cfg, self.files)
        # Runtime validity decides which frames are placed.
        self.assertEqual([f["frame_index"] for f in frames], [1, 2, 4])
        self.assertEqual([f["scale"] for f in frames], [2.0, 3.0, 5.0])
        self.assertEqual(geometry["initialized_depth_frames"], 3)
        self.assertEqual(geometry["scale_source"], "runtime_pose_depth_scale")
        self.assertEqual(geometry["scale_policy"]["window_intervals"], 10)
        self.assertEqual(geometry["scale_policy"]["minimum_vio_displacement_m"], 0.05)
        for frame in frames:
            ids = arrays["frame_indices"] == frame["frame_index"]
            np.testing.assert_array_equal(arrays["scales"][ids], frame["scale"])
            expected, _, _ = viewer.frame_points(
                np.ones((2, 3)),
                self.k,
                self.poses[frame["frame_index"]],
                frame["scale"],
                cfg["sampling"],
                np.ones((2, 3)),
            )
            np.testing.assert_array_equal(arrays["points"][ids], expected)
        self.assertEqual(len(history), 5)
        self.assertEqual(
            [row["decision"] for row in history],
            ["no_previous_pair", "accepted", "accepted", "no_admissible_step", "accepted"],
        )
        self.assertEqual(history[2]["applied_scale"], 3.0)
        # Camera glyphs and the trajectory still follow the pose sidecar.
        self.assertEqual(len(arrays["camera_poses"]), 5)

    def test_hold_previous_places_a_frame_the_estimator_left_without_a_scale(self):
        cfg = self.runtime_cfg()
        cfg["scale"]["hold_previous"] = True
        arrays, geometry, history, frames, _ = viewer.collect_geometry(cfg, self.files)
        # Row 3 takes row 2's scale; row 0 precedes the first scale and stays out.
        self.assertEqual([f["frame_index"] for f in frames], [1, 2, 3, 4])
        self.assertEqual([f["scale"] for f in frames], [2.0, 3.0, 3.0, 5.0])
        self.assertEqual([f.get("scale_held", False) for f in frames], [False, False, True, False])
        self.assertEqual(geometry["scale_held_depth_frames"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            # Only the held frame has scale_held, and it is not the first row.
            viewer.write_csv(Path(tmp) / "frames.csv", frames)
            lines = (Path(tmp) / "frames.csv").read_text().splitlines()
        self.assertTrue(lines[0].endswith(",scale_held"))
        self.assertEqual([line.endswith(",True") for line in lines[1:]], [False, False, True, False])
        ids = arrays["frame_indices"] == 3
        np.testing.assert_array_equal(arrays["scales"][ids], 3.0)
        expected, _, _ = viewer.frame_points(
            np.ones((2, 3)), self.k, self.poses[3], 3.0, cfg["sampling"], np.ones((2, 3))
        )
        np.testing.assert_array_equal(arrays["points"][ids], expected)
        # The option is recorded only when it is on.
        path = self.root / "hold.yaml"

        def effective(scale):
            path.write_text(yaml.safe_dump({"schema_version": 1, "inputs": {}, "scale": scale}))
            return viewer.configuration(path)["scale"]

        self.assertEqual(
            effective({"source": "runtime", "hold_previous": True}),
            {"source": "runtime", "timestamp_tolerance_s": 1e-5, "hold_previous": True},
        )
        self.assertEqual(
            effective({"source": "runtime", "hold_previous": False}),
            {"source": "runtime", "timestamp_tolerance_s": 1e-5},
        )
        with self.assertRaisesRegex(ValueError, "scale.source must be runtime"):
            effective({"source": "poses", "hold_previous": True})
        cfg["scale"]["hold_previous"] = False
        frames = viewer.collect_geometry(cfg, self.files)[3]
        self.assertEqual([f["frame_index"] for f in frames], [1, 2, 4])

    def test_late_runtime_depth_outside_the_pose_span_does_not_change_the_cloud(self):
        cfg = self.runtime_cfg()
        arrays, _, _, frames, _ = viewer.collect_geometry(cfg, self.files)
        for late_valid in (0, 1):
            with self.subTest(late_valid=late_valid):
                # Like an initialization frame stored after later frames.
                self.rewrite_reconstruction([0, 1, -1, 2, 3, 4], extra_time=99.5)
                with h5py.File(self.root / "run.h5", "a") as h5:
                    replace_runtime_scale(
                        h5,
                        [np.nan, 2.0, 4.0, 3.0, -1.0, 5.0],
                        [0, 1, late_valid, 1, 0, 1],
                    )
                late, geometry, _, late_frames, _ = viewer.collect_geometry(
                    cfg, self.files
                )
                self.assertEqual(geometry["depth_frames"], 6)
                self.assertEqual([f["frame_index"] for f in late_frames], [1, 3, 5])
                for key in ("timestamp_camera", "scale", "valid_pixels"):
                    self.assertEqual(
                        [f[key] for f in late_frames], [f[key] for f in frames]
                    )
                for key in ("points", "scales", "camera_poses", "camera_timestamps"):
                    np.testing.assert_array_equal(late[key], arrays[key])

    def test_runtime_time_render_writes_truthful_runtime_outputs(self):
        cfg = self.runtime_cfg()
        del cfg["inputs"]["images"]
        cfg["rendering"]["color_source"] = "time"
        config = self.root / "runtime.yaml"
        config.write_text(yaml.safe_dump(cfg))
        args = SimpleNamespace(
            config=config, output_dir=self.root / "runtime", base_dir=self.root, cache=None
        )
        manifest = viewer.run(args)
        self.assertEqual(manifest["colors"], {"source": "unavailable; time-only cache"})
        self.assertEqual(manifest["geometry"]["scale_source"], "runtime_pose_depth_scale")
        self.assertEqual(manifest["geometry"]["scale_policy"]["window_intervals"], 10)
        effective = yaml.safe_load((args.output_dir / "pointcloud.effective.yaml").read_text())
        # No pose-window settings are merged into the configuration.
        self.assertEqual(effective["scale"], {"source": "runtime", "timestamp_tolerance_s": 1e-5})
        frames = (args.output_dir / "frames.csv").read_text().splitlines()
        self.assertEqual([line.split(",")[3] for line in frames[1:]], ["2.0", "3.0", "5.0"])
        history = (args.output_dir / "scale_history.csv").read_text().splitlines()
        self.assertTrue(history[0].startswith("record_index,timestamp_camera,"))
        self.assertEqual(len(history), 6)
        self.assertIn(
            b"comment VIStream G; meters; runtime pose_depth_scale applied",
            (args.output_dir / "pointcloud.ply").read_bytes(),
        )
        with np.load(args.output_dir / "cloud.npz") as cache:
            self.assertNotIn("rgb", cache.files)
        args.output_dir, args.cache = self.root / "rerender", args.output_dir / "cloud.npz"
        cfg["rendering"]["camera_style"] = "axes"
        config.write_text(yaml.safe_dump(cfg))
        self.assertEqual(viewer.run(args)["geometry"], manifest["geometry"])

    def test_runtime_configuration_restates_but_never_overrides_the_policy(self):
        path = self.root / "config.yaml"
        for scale, expected in [
            ({"source": "runtime"}, {"source": "runtime", "timestamp_tolerance_s": 1e-5}),
            (
                {"source": "runtime", "window_intervals": 10},
                {"source": "runtime", "window_intervals": 10, "timestamp_tolerance_s": 1e-5},
            ),
            (
                {"window_intervals": 10, "minimum_vio_displacement_m": 0.05},
                {"source": "runtime", "window_intervals": 10,
                 "minimum_vio_displacement_m": 0.05, "timestamp_tolerance_s": 1e-5},
            ),
        ]:
            path.write_text(yaml.safe_dump({"schema_version": 1, "inputs": {}, "scale": scale}))
            self.assertEqual(viewer.configuration(path)["scale"], expected)
        for scale, message in [
            ({"source": "model"}, "scale.source"),
            ({"source": "poses"}, "scale.source must be runtime"),
            ({"source": "runtime", "window_intervals": 0}, "window_intervals"),
        ]:
            path.write_text(yaml.safe_dump({"schema_version": 1, "inputs": {}, "scale": scale}))
            with self.assertRaisesRegex(ValueError, message):
                viewer.configuration(path)
        cfg = self.runtime_cfg()
        cfg["scale"]["window_intervals"] = 5
        with self.assertRaisesRegex(ValueError, "differs from the run's runtime policy"):
            viewer.collect_geometry(cfg, self.files)

    def render_to(self, cfg, name):
        """Render cfg from name.yaml into the directory name; return the manifest."""
        config = self.root / (name + ".yaml")
        config.write_text(yaml.safe_dump(cfg))
        args = SimpleNamespace(
            config=config, output_dir=self.root / name, base_dir=self.root, cache=None
        )
        with contextlib.redirect_stdout(io.StringIO()):
            return viewer.run(args)

    def test_missing_source_reads_the_runtime_scale(self):
        explicit = self.runtime_cfg()
        default = copy.deepcopy(explicit)
        del default["scale"]["source"]
        manifests = {}
        for name, cfg in (("explicit", explicit), ("default", default)):
            manifests[name] = self.render_to(cfg, name)
        effective = (self.root / "default" / "pointcloud.effective.yaml").read_text()
        # The source is recorded, and no pose-window defaults are merged.
        self.assertEqual(
            yaml.safe_load(effective)["scale"],
            {"source": "runtime", "timestamp_tolerance_s": 1e-5},
        )
        for name in (
            "pointcloud.png",
            "pointcloud.ply",
            "pointcloud.cameras.json",
            "pointcloud.effective.yaml",
            "frames.csv",
            "scale_history.csv",
        ):
            self.assertEqual(
                (self.root / "default" / name).read_bytes(),
                (self.root / "explicit" / name).read_bytes(),
                name,
            )
        geometry = manifests["default"]["geometry"]
        self.assertEqual(geometry, manifests["explicit"]["geometry"])
        self.assertEqual(geometry["scale_source"], "runtime_pose_depth_scale")
        self.assertEqual(geometry["initialized_depth_frames"], 3)

    def assert_rejected(self, cfg, name):
        """Check that cfg fails on the command line, writing nothing; return stderr."""
        config, output = self.root / (name + ".yaml"), self.root / name
        config.write_text(yaml.safe_dump(cfg))
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as raised:
                viewer.main(
                    ["--config", str(config), "--output-dir", str(output)]
                    + ["--base-dir", str(self.root)]
                )
        self.assertEqual(raised.exception.code, 2)
        # No silent fallback to either scale source: nothing is written.
        self.assertEqual(list(output.glob("*")), [])
        return stderr.getvalue()

    def test_run_without_runtime_scale_is_rejected(self):
        with h5py.File(self.root / "run.h5", "a") as h5:
            for name in ("reconstruction/pose_depth_scale", "reconstruction/pose_depth_scale_valid"):
                del h5[name]
        self.assertIn(MISSING_RUNTIME_SCALE, self.assert_rejected(self.cfg, "no-runtime-scale"))

    def test_input_home_expansion_precedes_relative_base(self):
        self.cfg["inputs"]["run"] = "~/some-run/run.h5"
        files = viewer.resolve_inputs(self.cfg, self.root)
        self.assertEqual(files["run"], Path.home() / "some-run/run.h5")

    def test_voxel_index_overflow_is_rejected_without_merging_points(self):
        arrays = {
            "points": np.array([[1e20, 0, 0], [2e20, 0, 0]], dtype=np.float32),
            "priority": np.array([0.2, 0.1]),
        }
        with self.assertRaisesRegex(ValueError, "voxel"):
            viewer.select_points(arrays, 10, 0.03)

    def test_wrong_image_intrinsics_and_missing_rgb_do_not_silently_fallback(self):
        arrays, geometry, _, _, intrinsics = viewer.collect_geometry(
            self.cfg, self.files
        )
        wrong = self.k.copy()
        wrong[0, 0] *= 2
        np.savez(
            self.root / "rgb.npz",
            rgb=self.rgb,
            timestamps_camera=self.times,
            intrinsics=wrong,
        )
        with self.assertRaisesRegex(ValueError, "do not match"):
            viewer.colorize_original(self.cfg, self.files, arrays, geometry, intrinsics)
        del self.cfg["inputs"]["images"]
        with self.assertRaisesRegex(ValueError, "requires inputs.images"):
            viewer.colorize_original(self.cfg, self.files, arrays, geometry, intrinsics)

    def test_cache_rerender_writes_standalone_outputs_and_checks_geometry_config(self):
        config = self.root / "figure.yaml"
        config.write_text(yaml.safe_dump(self.cfg))
        args = SimpleNamespace(
            config=config,
            output_dir=self.root / "original",
            base_dir=self.root,
            cache=None,
        )
        first = viewer.run(args)
        cache = args.output_dir / "cloud.npz"
        with np.load(cache) as data:
            original_points = data["points"].copy()
        self.cfg["rendering"]["color_source"] = "time"
        config.write_text(yaml.safe_dump(self.cfg))
        args.output_dir, args.cache = self.root / "time", cache
        second = viewer.run(args)
        self.assertEqual(first["cache"]["sha256"], second["cache"]["sha256"])
        with np.load(cache) as data:
            np.testing.assert_array_equal(data["points"], original_points)
        self.assertEqual(len(list(args.output_dir.glob("*.png"))), 1)
        self.assertNotEqual(
            first["outputs"]["pointcloud.png"], second["outputs"]["pointcloud.png"]
        )
        args.output_dir, args.base_dir = (
            self.root / "different-base",
            self.root / "another-dataset",
        )
        with self.assertRaisesRegex(ValueError, "input paths"):
            viewer.run(args)
        args.base_dir = self.root
        self.cfg["sampling"]["seed"] = 99
        config.write_text(yaml.safe_dump(self.cfg))
        args.output_dir = self.root / "bad-cache"
        with self.assertRaisesRegex(ValueError, "geometry/input configuration differs"):
            viewer.run(args)

    def test_camera_timeline_is_independent_of_point_sampling_and_model_scale(self):
        arrays, geometry, _, _, _ = viewer.collect_geometry(self.cfg, self.files)
        sparse = copy.deepcopy(self.cfg)
        sparse["sampling"].update(frame_stride=3, max_points=2)
        other, _, _, _, _ = viewer.collect_geometry(sparse, self.files)
        for key in (
            "camera_poses",
            "camera_intrinsics",
            "camera_timestamps",
            "camera_prediction_indices",
        ):
            np.testing.assert_array_equal(arrays[key], other[key])
        settings = dict(self.cfg["rendering"], camera_style="axes", camera_size_m=0.5)
        overlay = viewer.make_camera_overlay(arrays, geometry, settings)
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(overlay["segments"], axis=1)[:, 0], axis=1), 0.5
        )
        np.testing.assert_array_equal(overlay["segments"][0, 0], self.poses[0, :3, 3])

    def test_default_rgb_frusta_export_and_new_cache_need_no_raw_files(self):
        config = self.root / "figure.yaml"
        config.write_text(yaml.safe_dump(self.cfg))
        args = SimpleNamespace(
            config=config,
            output_dir=self.root / "first",
            base_dir=self.root,
            cache=None,
        )
        first = viewer.run(args)
        self.assertEqual(first["rendering"]["color_source"], "camera")
        self.assertEqual(first["camera_frames"]["style"], "frustum")
        self.assertEqual(first["camera_frames"]["selected_poses"], 2)
        self.assertEqual(first["camera_frames"]["segments"], 20)
        exported = json.loads((args.output_dir / "pointcloud.cameras.json").read_text())
        self.assertEqual(exported["prediction_indices"], [0, 4])
        self.assertFalse(exported["cloud_scale_applied"])
        args.cache = args.output_dir / "cloud.npz"
        for name in ("run.h5", "poses.npz", "rgb.npz"):
            (self.root / name).unlink()
        self.cfg["rendering"]["camera_color_source"] = "time"
        config.write_text(yaml.safe_dump(self.cfg))
        args.output_dir = self.root / "cached"
        second = viewer.run(args)
        self.assertEqual(second["rendering"]["color_source"], "camera")
        self.assertEqual(second["camera_frames"]["color_source"], "time")
        self.assertAlmostEqual(
            second["camera_frames"]["time_color_origin_camera_s"], self.times[0]
        )
        self.assertAlmostEqual(
            second["camera_frames"]["time_color_duration_s"],
            self.times[-1] - self.times[0],
        )
        self.assertNotEqual(
            first["outputs"]["pointcloud.png"], second["outputs"]["pointcloud.png"]
        )
        self.assertEqual(first["cache"], second["cache"])
        self.assertEqual(second["camera_frames"]["source"], "cloud_cache")
        self.assertEqual(len(list(args.output_dir.glob("*.png"))), 1)

    def test_legacy_cache_adds_camera_frames_without_original_images(self):
        config = self.root / "figure.yaml"
        config.write_text(yaml.safe_dump(self.cfg))
        args = SimpleNamespace(
            config=config,
            output_dir=self.root / "first",
            base_dir=self.root,
            cache=None,
        )
        viewer.run(args)
        with np.load(args.output_dir / "cloud.npz") as cache:
            old = {
                key: cache[key] for key in cache.files if not key.startswith("camera_")
            }
        args.cache = self.root / "legacy-cloud.npz"
        np.savez_compressed(args.cache, **old)
        before = viewer.sha256_file(args.cache)
        (self.root / "rgb.npz").unlink()
        args.output_dir = self.root / "legacy-render"
        result = viewer.run(args)
        self.assertEqual(
            result["camera_frames"]["source"], "verified_pose_sidecar_and_run_metadata"
        )
        self.assertEqual(before, viewer.sha256_file(args.cache))
        with h5py.File(self.root / "run.h5", "a") as h5:
            h5["reconstruction/intrinsics"][0, 0, 0] *= 2
        args.output_dir = self.root / "wrong-run"
        with self.assertRaisesRegex(ValueError, "input hash differs"):
            viewer.run(args)

    def test_existing_outputs_are_preserved(self):
        config = self.root / "figure.yaml"
        config.write_text(yaml.safe_dump(self.cfg))
        destination = self.root / "existing"
        destination.mkdir()
        sentinel = destination / "pointcloud.png"
        sentinel.write_bytes(b"keep me")
        with self.assertRaisesRegex(ValueError, "already exist"):
            viewer.run(
                SimpleNamespace(
                    config=config,
                    output_dir=destination,
                    base_dir=self.root,
                    cache=None,
                )
            )
        self.assertEqual(sentinel.read_bytes(), b"keep me")


class ScaleConfigurationTests(unittest.TestCase):
    def test_runtime_is_the_only_source_and_window_keys_restate_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"

            def scale(**values):
                document = {"schema_version": 1, "inputs": {}}
                if values:
                    document["scale"] = values
                path.write_text(yaml.safe_dump(document))
                return viewer.configuration(path)["scale"]

            # A missing source reads the runtime scale, without pose-window defaults.
            self.assertEqual(scale(), {"source": "runtime", "timestamp_tolerance_s": 1e-5})
            self.assertEqual(
                scale(timestamp_tolerance_s=2e-5),
                {"source": "runtime", "timestamp_tolerance_s": 2e-5},
            )
            self.assertEqual(
                scale(window_intervals=10),
                {"source": "runtime", "window_intervals": 10, "timestamp_tolerance_s": 1e-5},
            )
            with self.assertRaisesRegex(ValueError, "scale.source must be runtime"):
                scale(source="poses")
            for window in (0, -3, 1.5):
                with self.subTest(window=window), self.assertRaisesRegex(
                    ValueError, "window_intervals"
                ):
                    scale(window_intervals=window)


if __name__ == "__main__":
    unittest.main()
