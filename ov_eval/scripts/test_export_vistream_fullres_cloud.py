#!/usr/bin/env python3
"""Check the full-resolution export: every eligible pixel at its frame's runtime scale."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

import cv2
import h5py
import numpy as np
import yaml

import export_vistream_fullres_cloud as exporter
from export_vistream_fullres_cloud import points_for_frame
from test_vistream_pose_scale import RUNTIME_SCHEMA, write_runtime_scale
import visualize_vistream_pointcloud as native
from vistream_pose_scale import MISSING_RUNTIME_SCALE


# Depth rows 0 and 3 have no runtime scale; row 3's stored value is never used.
RUNTIME_SCALES = [np.nan, 1.5, 2.5, -1.0, 1.8, 2.2]
RUNTIME_VALID = [0, 1, 1, 0, 1, 1]
SAMPLING = {
    "frame_stride": 1,
    "pixel_stride": 1,
    "confidence_min": 0.5,
    "depth_min_model": 1e-8,
    "depth_max_m": 60.0,
    "max_points": None,
    "voxel_size_m": 0.0,
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FullResolutionGeometryTests(unittest.TestCase):
    def frame(self, scale=2.0):
        pose = np.eye(4)
        pose[:3, 3] = [10.1, -20.2, 30.3]
        return {
            "frame_index": 0,
            "native_scale": scale,
            "T_G_C": pose.tolist(),
            "intrinsics": np.eye(3).tolist(),
        }

    def sampling(self):
        return {
            "pixel_stride": 1,
            "depth_min_model": 1e-8,
            "confidence_min": 0.5,
            "depth_max_m": 60.0,
        }

    def test_every_valid_pixel_is_retained_in_row_major_order(self):
        depth = np.arange(1, 13, dtype=np.float32).reshape(1, 3, 4)
        rec = {"depth_model": depth, "confidence": np.full_like(depth, 0.5)}
        points, rows, columns, confidence = points_for_frame(
            rec, self.frame(), self.sampling()
        )
        self.assertEqual(len(points), 12)
        np.testing.assert_array_equal(rows, np.repeat(np.arange(3), 4))
        np.testing.assert_array_equal(columns, np.tile(np.arange(4), 3))
        np.testing.assert_array_equal(confidence, np.full(12, 0.5, dtype=np.float32))

    def test_depth_and_confidence_gates_select_the_surviving_pixels(self):
        rec = {
            "depth_model": np.array([[[1.0, 29.0, 30.0, 40.0, 0.0, np.nan, 2.0, 3.0]]]),
            "confidence": np.array([[[0.5, 2.0, 2.0, 2.0, 2.0, 2.0, np.inf, 0.49]]]),
        }
        points, rows, columns, _ = points_for_frame(rec, self.frame(), self.sampling())
        self.assertEqual(len(points), 2)
        np.testing.assert_array_equal(rows, [0, 0])
        np.testing.assert_array_equal(columns, [0, 1])

    def test_per_frame_xyz_is_the_native_float32_materialization(self):
        rng = np.random.default_rng(11)
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        pose = np.eye(4)
        pose[:3, :3] = rotation * np.linalg.det(rotation)
        pose[:3, 3] = [10.1, -20.2, 30.3]
        k = np.array([[300.0, 0, 9.5], [0, 310.0, 7.25], [0, 0, 1]])
        frame = dict(
            self.frame(scale=1.23456789), T_G_C=pose.tolist(), intrinsics=k.tolist()
        )
        depth = rng.uniform(1.0, 60.0, (1, 15, 20)).astype(np.float32)
        confidence = rng.uniform(0.0, 1.0, depth.shape).astype(np.float32)
        rec = {"depth_model": depth, "confidence": confidence}
        points, rows, columns, kept = points_for_frame(rec, frame, self.sampling())
        expected, expected_rows, expected_columns = native.frame_points(
            depth[0], k, pose, 1.23456789, self.sampling(), confidence[0]
        )
        self.assertEqual(points.dtype, np.float32)
        np.testing.assert_array_equal(points, expected)
        np.testing.assert_array_equal(rows, expected_rows)
        np.testing.assert_array_equal(columns, expected_columns)
        np.testing.assert_array_equal(kept, confidence[0][rows, columns])

    def test_per_frame_depth_gate_uses_each_frame_scale(self):
        depth = np.array([[[1.0, 29.0, 29.5, 30.0, 40.0, 0.0, np.nan]]])
        rec = {"depth_model": depth, "confidence": np.full_like(depth, 2.0)}
        for scale, kept in ((2.0, [0, 1, 2]), (1.5, [0, 1, 2, 3]), (1.0, [0, 1, 2, 3, 4])):
            with self.subTest(scale=scale):
                points, _, columns, _ = points_for_frame(
                    rec, self.frame(scale), self.sampling()
                )
                np.testing.assert_array_equal(columns, kept)
                # Identity rotation and K: camera z is s_i * Depth, with no remap.
                np.testing.assert_allclose(
                    points[:, 2], 30.3 + scale * depth[0, 0, kept], rtol=0, atol=1e-5
                )


class DisplayScaleConfigurationTests(unittest.TestCase):
    def test_only_per_frame_display_scale_is_accepted(self):
        for display in ({}, {"scale_mode": "per_frame"}, {"scale_mode": "per_frame", "fixed_scale": None}):
            with self.subTest(display=display):
                exporter.check_display_scale({"display": display})
        for display, message in (
            ({"scale_mode": "fixed"}, "must be per_frame"),
            ({"scale_mode": "global"}, "must be per_frame"),
            ({"fixed_scale": 0.9}, "fixed_scale absent or null"),
            ({"scale_mode": "per_frame", "fixed_scale": 0.9}, "fixed_scale absent or null"),
        ):
            with self.subTest(display=display), self.assertRaisesRegex(ValueError, message):
                exporter.check_display_scale({"display": display})


class EligibleFrameTests(unittest.TestCase):
    """Frame eligibility for late, duplicate, and out-of-order Depth rows."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "run.h5"
        self.times = 100 + np.arange(5) * 0.2
        self.cameras = np.tile(np.eye(4), (5, 1, 1))
        self.cameras[:, 0, 3] = 10 + np.arange(5) * 0.1
        model = np.tile(np.eye(4), (5, 1, 1))
        model[:, 0, 3] = np.cumsum([0.0, 0.05, 0.04, 0.06, 0.05])
        self.poses = {
            "timestamps_camera": self.times,
            "model_indices": np.arange(5),
            "T_vio": self.cameras,
            "T_hs": model,
        }
        self.cfg = {
            "scale": {"source": "runtime", "timestamp_tolerance_s": 1e-5},
            "display": {"scale_mode": "per_frame"},
            "expected": {"depth_grid": [2, 3], "eligible_depth_frames": 4},
        }

    def runtime(self, eligible=4):
        return dict(
            self.cfg,
            scale=dict(self.cfg["scale"]),
            expected=dict(self.cfg["expected"], eligible_depth_frames=eligible),
        )

    def write(self, order=(0, 1, 2, 3, 4), extra_time=99.5, runtime=None):
        """Store Depth rows in this file order; index -1 is an extra row at extra_time."""
        times = np.append(self.times, extra_time)[list(order)]
        cameras = np.concatenate([self.cameras, np.eye(4)[None]])[list(order)]
        with h5py.File(self.path, "w") as h5:
            h5.attrs.update(schema_name="vistream.run", schema_version=1)
            rec, track = h5.create_group("reconstruction"), h5.create_group("tracking")
            rec["timestamp_camera"], rec["T_G_C"] = times, cameras
            rec["depth_model"] = np.ones((len(order), 2, 3), dtype=np.float32)
            rec["confidence"] = np.ones((len(order), 2, 3), dtype=np.float32)
            rec["intrinsics"] = np.tile(np.eye(3), (len(order), 1, 1))
            track["timestamp_camera"], track["T_G_C"] = self.times, self.cameras
            if runtime is None:
                # No scale for row 0 and for the extra row.
                scales = np.append([np.nan, 1.5, 2.5, 2.0, 1.8], np.nan)[list(order)]
                runtime = (scales, np.isfinite(scales).astype(np.uint8))
            write_runtime_scale(h5, *runtime)

    def frames(self, cfg=None):
        with h5py.File(self.path, "r") as h5:
            return exporter.eligible_frames(h5, self.poses, cfg or self.cfg)

    def test_hold_previous_makes_a_frame_without_a_runtime_scale_eligible(self):
        # Row 3 takes row 2's scale; row 0 precedes the first scale and stays out.
        self.write(runtime=([-1.0, 1.5, 2.5, -1.0, 1.8], [0, 1, 1, 0, 1]))
        plain = self.frames(self.runtime(eligible=3))[0]
        self.assertEqual([f["frame_index"] for f in plain], [1, 2, 4])
        self.assertFalse(any("scale_held" in f for f in plain))
        cfg = self.runtime()
        cfg["scale"]["hold_previous"] = True
        frames, _ = self.frames(cfg)
        self.assertEqual([f["frame_index"] for f in frames], [1, 2, 3, 4])
        self.assertEqual([f["native_scale"] for f in frames], [1.5, 2.5, 2.5, 1.8])
        self.assertEqual([f.get("scale_held", False) for f in frames], [False, False, True, False])

    def test_runtime_validity_decides_eligibility_and_scale(self):
        # Row 0 has a runtime scale here; row 3 has none.
        self.write(runtime=([1.25, 1.5, 2.5, -1.0, 1.8], [1, 1, 1, 0, 1]))
        frames, policy = self.frames(self.runtime())
        self.assertEqual([f["frame_index"] for f in frames], [0, 1, 2, 4])
        self.assertEqual([f["native_scale"] for f in frames], [1.25, 1.5, 2.5, 1.8])
        self.assertEqual(policy["schema"], RUNTIME_SCHEMA)
        self.assertEqual(
            (policy["window_intervals"], policy["minimum_vio_displacement_m"]), (10, 0.05)
        )
        with self.assertRaisesRegex(ValueError, "eligible frame count changed"):
            self.frames(self.runtime(eligible=3))

    def test_late_unmatched_row_selects_the_same_frames(self):
        cases = [
            (self.cfg, None, None),
            # The late row keeps even a valid runtime scale out: it has no pose.
            (
                self.runtime(),
                ([1.25, 1.5, 2.5, -1.0, 1.8], [1, 1, 1, 0, 1]),
                ([1.25, 1.5, 9.0, 2.5, -1.0, 1.8], [1, 1, 1, 1, 0, 1]),
            ),
        ]
        for cfg, runtime, late_runtime in cases:
            with self.subTest(late_valid=late_runtime is not None):
                self.write(runtime=runtime)
                before, _ = self.frames(cfg)
                # Like an initialization frame stored after later frames.
                self.write(order=(0, 1, -1, 2, 3, 4), runtime=late_runtime)
                after, _ = self.frames(cfg)
                for key in ("prediction_index", "timestamp_camera", "native_scale", "T_G_C"):
                    self.assertEqual([f[key] for f in after], [f[key] for f in before])
                self.assertEqual(
                    [f["frame_index"] for f in after],
                    [f["frame_index"] + (f["frame_index"] >= 2) for f in before],
                )

    def test_duplicate_or_nonfinite_depth_timestamps_are_rejected(self):
        for order, extra_time in (((0, 1, 1, 2, 3, 4), 99.5), ((0, 1, -1, 2, 3, 4), np.nan)):
            with self.subTest(order=order, extra_time=extra_time):
                self.write(order=order, extra_time=extra_time)
                with self.assertRaisesRegex(ValueError, "finite and distinct"):
                    self.frames()

    def test_out_of_order_eligible_rows_are_rejected(self):
        self.write(order=(0, 2, 1, 3, 4))
        with self.assertRaisesRegex(
            ValueError, "eligible Depth timestamps must be increasing"
        ):
            self.frames()

    def test_run_without_runtime_scale_or_with_another_source_is_rejected(self):
        self.write()
        self.assertEqual(len(self.frames()[0]), 4)
        with self.assertRaisesRegex(ValueError, "scale.source must be runtime"):
            self.frames(dict(self.cfg, scale={"source": "poses", "timestamp_tolerance_s": 1e-5}))
        with h5py.File(self.path, "a") as h5:
            del h5["reconstruction/pose_depth_scale"]
        with self.assertRaisesRegex(ValueError, MISSING_RUNTIME_SCALE):
            self.frames()


def write_run(root, k, grid):
    """Six Depth frames; runtime rows 0 and 3 lack a scale."""
    count = 6
    times = 100 + np.arange(count) * 0.2
    cameras = np.tile(np.eye(4), (count, 1, 1))
    for index, angle in enumerate(0.05 * np.arange(count)):
        cosine, sine = np.cos(angle), np.sin(angle)
        cameras[index, :2, :2] = [[cosine, -sine], [sine, cosine]]
    model = cameras.copy()
    cameras[:, :3, 3] = np.column_stack(
        (10 + 0.1 * np.arange(count), 0.02 * np.arange(count), np.ones(count))
    )
    model[:, 0, 3] = np.cumsum([0.0, 0.05, 0.04, 0.06, 0.05, 0.045])
    rng = np.random.default_rng(3)
    # Runtime scales of 1.5-2.2 put the 60 m gate inside this Depth range.
    depth = rng.uniform(2.0, 35.0, (count, *grid)).astype(np.float32)
    depth[:, 0, :3] = [np.nan, 0.0, -1.0]
    confidence = rng.uniform(0.0, 1.0, depth.shape).astype(np.float32)
    with h5py.File(root / "run.vistream.h5", "w") as h5:
        h5.attrs.update(schema_name="vistream.run", schema_version=1)
        rec, track = h5.create_group("reconstruction"), h5.create_group("tracking")
        for group in (rec, track):
            group["timestamp_camera"], group["T_G_C"] = times, cameras
        rec["depth_model"], rec["confidence"] = depth, confidence
        rec["intrinsics"] = np.tile(k, (count, 1, 1))
        track["evaluation_eligible"] = np.ones(count, dtype=np.uint8)
        write_runtime_scale(h5, RUNTIME_SCALES, RUNTIME_VALID)
    np.savez(
        root / "poses.npz",
        timestamps_camera=times,
        model_indices=np.arange(count),
        T_vio=cameras,
        T_hs=model,
    )
    (root / "provenance.json").write_text(
        json.dumps(
            {
                "output_sha256": sha256(root / "poses.npz"),
                "inputs": {"run.vistream.h5": sha256(root / "run.vistream.h5")},
            }
        )
    )
    rows, columns = np.mgrid[0:42, 0:56]
    with zipfile.ZipFile(root / "images.zip", "w") as archive:
        for index, stamp in enumerate(times):
            image = np.stack(
                (columns * 4 + index * 20, rows * 6, (rows + columns) * 3), axis=-1
            ).astype(np.uint8)
            okay, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            assert okay
            archive.writestr("cam0/{:.9f}.jpg".format(stamp), jpeg.tobytes())


class FullResolutionExportTests(unittest.TestCase):
    """Exports of a small Oxford-like run through the real image preprocessing."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = root = Path(cls.temp.name)
        (root / "kalibr_imucam_chain.yaml").write_text(
            yaml.safe_dump(
                {
                    "cam0": {
                        "intrinsics": [40.0, 42.0, 28.0, 21.0],
                        "distortion_coeffs": [0.0] * 4,
                        "resolution": [56, 42],
                        "distortion_model": "radtan",
                        "rostopic": "/cam0/image",
                    }
                }
            )
        )
        (root / "estimator_config.yaml").write_text(
            yaml.safe_dump(
                {
                    "ff3d_target_size": 28,
                    "init_ff3d_fisheye_fov_scale": 1.0,
                }
            )
        )
        cls.plan = native.preprocess.make_image_preprocess_plan(
            root / "kalibr_imucam_chain.yaml", root / "estimator_config.yaml"
        )
        cls.grid = [cls.plan.output_roi[3], cls.plan.output_roi[2]]
        fx, fy, cx, cy = cls.plan.output_intrinsics
        write_run(root, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), cls.grid)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def export_config(self, name, scale, display, eligible):
        cfg = {
            "schema_version": 1,
            "inputs": {
                "run": "run.vistream.h5",
                "poses": "poses.npz",
                "pose_provenance": "provenance.json",
                "images.calibration": "kalibr_imucam_chain.yaml",
                "images.estimator_config": "estimator_config.yaml",
                "images_zip": "images.zip",
            },
            "input_sha256": {"images_zip": sha256(self.root / "images.zip")},
            "scale": dict(scale, timestamp_tolerance_s=1e-5),
            "sampling": SAMPLING,
            "display": display,
            "expected": {"eligible_depth_frames": eligible, "depth_grid": self.grid},
            "output_dir": name,
        }
        path = self.root / (name + ".export.yaml")
        path.write_text(yaml.safe_dump(cfg))
        return path

    def export(self, config):
        with contextlib.redirect_stdout(io.StringIO()):
            return exporter.run(SimpleNamespace(config=config, base_dir=self.root))

    def outputs(self, name):
        output = self.root / name
        frames = json.loads((output / "frames.json").read_text())
        return frames, np.load(output / "xyz.npy"), np.load(output / "pixel_indices.npy")

    def test_per_frame_runtime_export_keeps_native_xyz_at_runtime_scales(self):
        explicit = self.assert_runtime_export("runtime-export", {"source": "runtime"})
        # A missing scale.source selects the runtime scale for per-frame exports.
        default = self.assert_runtime_export("default-export", {})
        arrays = ("xyz.npy", "rgb.npy", "confidence.npy", "pixel_indices.npy")
        for output in arrays + ("frames.json",):
            self.assertEqual(
                (self.root / "runtime-export" / output).read_bytes(),
                (self.root / "default-export" / output).read_bytes(),
                output,
            )
        for key in ("display_scale", "geometry", "points"):
            self.assertEqual(explicit[key], default[key], key)

    def assert_runtime_export(self, name, scale):
        config = self.export_config(name, scale, {"scale_mode": "per_frame"}, 4)
        manifest = self.export(config)
        frames, xyz, pixels = self.outputs(name)
        height, width = self.grid
        with h5py.File(self.root / "run.vistream.h5", "r") as h5:
            rec = h5["reconstruction"]
            stored = rec["pose_depth_scale"][:]
            self.assertEqual([f["frame_index"] for f in frames], [1, 2, 4, 5])
            self.assertEqual(
                [f["native_scale"] for f in frames], stored[[1, 2, 4, 5]].tolist()
            )
            gated = 0
            for frame in frames:
                fid = frame["frame_index"]
                depth, confidence = rec["depth_model"][fid], rec["confidence"][fid]
                # Each frame's XYZ is the renderer's native float32 XYZ at its runtime scale.
                expected, rows, columns = native.frame_points(
                    depth,
                    rec["intrinsics"][fid],
                    rec["T_G_C"][fid],
                    stored[fid],
                    SAMPLING,
                    confidence,
                )
                span = slice(frame["start"], frame["start"] + frame["count"])
                np.testing.assert_array_equal(xyz[span], expected)
                np.testing.assert_array_equal(pixels[span], rows * width + columns)
                candidates = np.isfinite(depth) & (depth > 1e-8) & (confidence >= 0.5)
                metric = stored[fid] * depth.astype(np.float64)
                self.assertEqual(frame["count"], np.sum(candidates & (metric < 60.0)))
                gated += np.sum(candidates & (metric >= 60.0))
        self.assertGreater(gated, 0)
        self.assertEqual(manifest["points"], len(xyz))
        self.assertIsNone(manifest["fixed_scale"])
        scales = stored[[1, 2, 4, 5]]
        self.assertEqual(
            manifest["display_scale"],
            {
                "mode": "per_frame",
                "source": "runtime",
                "policy": {
                    "schema": RUNTIME_SCHEMA,
                    "window_intervals": 10,
                    "minimum_vio_displacement_m": 0.05,
                    "definition": "Runtime causal path-length window (test fixture).",
                },
                "frame_field": "native_scale",
                "min": float(scales.min()),
                "median": float(np.median(scales)),
                "max": float(scales.max()),
            },
        )
        self.assertNotIn("validation", manifest)
        geometry = manifest["geometry"]
        self.assertEqual(geometry["selection_depth_scale"], exporter.PER_FRAME_SELECTION)
        self.assertEqual(geometry["xyz_formula"], exporter.PER_FRAME_XYZ)
        self.assertEqual(
            manifest["colors"]["preprocessed_intrinsics"], self.plan.output_intrinsics.tolist()
        )
        return manifest

    def test_rejected_configurations_write_nothing(self):
        for name, scale, display, message in (
            ("fixed-display", {}, {"fixed_scale": 0.9}, "fixed_scale absent or null"),
            ("pose-source", {"source": "poses"}, {"scale_mode": "per_frame"}, "scale.source must be runtime"),
            ("other-window", {"window_intervals": 5}, {"scale_mode": "per_frame"}, "runtime policy"),
        ):
            with self.subTest(name=name):
                config = self.export_config(name, scale, display, 4)
                with self.assertRaisesRegex(ValueError, message):
                    self.export(config)
                self.assertFalse((self.root / name).exists())


if __name__ == "__main__":
    unittest.main()
