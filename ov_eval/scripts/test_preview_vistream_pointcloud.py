import json
import contextlib
import io
import hashlib
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

import numpy as np

from preview_vistream_pointcloud import (
    _read_ply,
    camera_view,
    display_payload,
    line_colors,
    load_scene,
    reconstruct_cameras,
    saved_camera_view,
    sha256,
    share_in_background,
    verified_assets,
)
from vistream_camera_frames import camera_segments, validate_settings


class PreviewTests(unittest.TestCase):
    def test_saved_camera_view_preserves_pose_optical_axes_and_calibrated_fov(self):
        pose = np.eye(4)
        pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        pose[:3, 3] = [10, 20, 30]
        before = pose.copy()
        k = np.array([[300.0, 0, 319.5], [0, 400.0, 239.5], [0, 0, 1.0]])
        view = saved_camera_view(pose, k, [480, 640], aspect=2.0)
        np.testing.assert_equal(view["position"], [10, 20, 30])
        np.testing.assert_equal(view["look_at"], [15, 20, 30])
        np.testing.assert_equal(view["up_direction"], [0, -1, 0])
        self.assertAlmostEqual(view["fov"], 2 * np.arctan(480 / (2 * 400)))
        np.testing.assert_equal(pose, before)

    def test_saved_camera_view_covers_skewed_offcenter_sensor_in_narrow_browser(self):
        pose = np.eye(4)
        k = np.array([[300.0, 17.0, 201.0], [0, 400.0, 120.0], [0, 0, 1.0]])
        pixels = np.array(
            [
                [-0.5, -0.5, 1.0],
                [639.5, -0.5, 1.0],
                [639.5, 479.5, 1.0],
                [-0.5, 479.5, 1.0],
            ]
        )
        rays = pixels @ np.linalg.inv(k).T
        for aspect in (0.5, 1.5, 2.0):
            view = saved_camera_view(pose, k, [480, 640], aspect)
            vertical_tangent = np.tan(view["fov"] / 2)
            self.assertTrue(
                np.all(np.abs(rays[:, 1] / rays[:, 2]) <= vertical_tangent + 1e-12)
            )
            self.assertTrue(
                np.all(
                    np.abs(rays[:, 0] / rays[:, 2]) <= aspect * vertical_tangent + 1e-12
                )
            )

    def camera_record(self):
        poses = np.tile(np.eye(4), (4, 1, 1))
        poses[:, 0, 3] = [0, 1, 3, 8]
        k = np.array([[300.0, 0, 259.0], [0, 300.0, 196.0], [0, 0, 1.0]])
        times = [100.0, 101.0, 125.0, 200.0]
        settings = validate_settings(
            {"camera_color_source": "time", "camera_stride": 10}
        )
        return dict(
            units="m",
            cloud_scale_applied=False,
            convention="T_G_C; camera +X right, +Y down, +Z forward",
            T_G_C=poses.tolist(),
            intrinsics=np.tile(k, (4, 1, 1)).tolist(),
            timestamps_camera=times,
            selected_poses=4,
            segments=40,
            settings=settings,
            depth_grid=[392, 518],
            color_source="time",
            time_cmap="turbo",
            time_color_origin_camera_s=100.0,
            time_color_duration_s=100.0,
        )

    def test_exported_cameras_are_not_sampled_twice_and_keep_time_colors(self):
        record = self.camera_record()
        overlay, axes, settings = reconstruct_cameras(record)
        np.testing.assert_equal(overlay["pose_indices"], [0, 1, 2, 3])
        self.assertEqual(settings["camera_stride"], 1)
        self.assertEqual(axes["segments"].shape, (12, 2, 3))
        expected = camera_segments(
            record["T_G_C"],
            record["intrinsics"],
            record["depth_grid"],
            dict(record["settings"], camera_stride=1),
            record["timestamps_camera"],
        )
        np.testing.assert_equal(overlay["segments"], expected["segments"])
        np.testing.assert_equal(overlay["colors"], expected["colors"])
        self.assertEqual(line_colors(overlay["colors"]).shape, (40, 2, 3))
        bad = dict(record, time_color_duration_s=99.0)
        with self.assertRaisesRegex(ValueError, "time range"):
            reconstruct_cameras(bad)

    def test_ply_reader_keeps_finite_xyz_and_8bit_rgb(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"
            vertices = np.array(
                [(0.0, 1.0, 2.0, 10, 20, 30), (np.nan, 0.0, 0.0, 1, 2, 3), (3.0, 4.0, 5.0, 40, 50, 60)],
                dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
            )
            header = (
                "ply\nformat binary_little_endian 1.0\ncomment fixture\nelement vertex 3\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            )
            path.write_bytes(header.encode("ascii") + vertices.tobytes())
            cloud = _read_ply(path)
            np.testing.assert_array_equal(cloud.positions, [[0, 1, 2], [3, 4, 5]])
            self.assertEqual(cloud.positions.dtype, np.float32)
            np.testing.assert_array_equal(cloud.rgb, [[10, 20, 30], [40, 50, 60]])
            self.assertEqual(cloud.rgb.dtype, np.uint8)

    def test_ply_reader_scales_unit_float_rgb_and_rejects_bad_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"
            path.write_text(
                "ply\nformat ascii 1.0\nelement vertex 2\nproperty double x\nproperty double y\n"
                "property double z\nproperty float red\nproperty float green\nproperty float blue\n"
                "end_header\n1 2 3 0 0.5 1\n4 5 6 1 1 1\n"
            )
            cloud = _read_ply(path)
            np.testing.assert_array_equal(cloud.rgb, [[0, 128, 255], [255, 255, 255]])
            path.write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n1\n")
            with self.assertRaisesRegex(ValueError, "x, y, and z"):
                _read_ply(path)
            path.write_bytes(b"not a ply\n")
            with self.assertRaisesRegex(ValueError, "not a PLY"):
                _read_ply(path)

    def fixture(self, directory):
        root = Path(directory)
        ply = root / "cloud.ply"
        ply.write_bytes(b"test-data")
        cameras = root / "cloud.cameras.json"
        cameras.write_text(json.dumps(self.camera_record()))
        manifest = dict(
            schema_name="vistream.pointcloud-figure",
            schema_version=1,
            geometry={"coordinate_frame": "G", "units": "m", "points": 3},
            rendering={"color_source": "camera", "title": "Fixture"},
            camera_frames={"selected_poses": 4},
            outputs={ply.name: sha256(ply), cameras.name: sha256(cameras)},
        )
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest))
        return path, manifest

    def test_manifest_verifies_consumed_hashes_and_keeps_every_rgb_point(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _ = self.fixture(directory)
            points = np.array([[0, 0, 0], [1, 2, 3], [100, 30, 5]], dtype=np.float32)
            rgb = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.uint8)
            scene = load_scene(
                path, ply_reader=lambda _: SimpleNamespace(positions=points, rgb=rgb)
            )
            np.testing.assert_equal(scene["points"], points)
            np.testing.assert_equal(scene["rgb"], rgb)
            self.assertEqual(scene["points"].dtype, np.float32)
            self.assertEqual(len(scene["cameras"]["pose_indices"]), 4)
            (path.parent / "cloud.ply").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verified_assets(path)

    def test_manifest_rejects_non_sibling_output_and_missing_camera_asset(self):
        with tempfile.TemporaryDirectory() as directory:
            path, manifest = self.fixture(directory)
            manifest["outputs"]["../elsewhere.ply"] = "0" * 64
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "basenames"):
                verified_assets(path)
            del manifest["outputs"]["../elsewhere.ply"]
            del manifest["outputs"]["cloud.cameras.json"]
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "no cameras"):
                verified_assets(path)

    def fixed_scale_fixture(self, directory):
        path, manifest = self.fixture(directory)
        record = self.camera_record()
        poses = np.asarray(record["T_G_C"])
        poses[:, :3, 3] = [[10, 20, 30], [-5, 7, 9], [100, 200, 300], [8, 9, 10]]
        poses[1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        record["T_G_C"] = poses.tolist()
        camera_path = path.parent / "cloud.cameras.json"
        camera_path.write_text(json.dumps(record))
        manifest["outputs"][camera_path.name] = sha256(camera_path)
        manifest["geometry"]["depth_frames"] = 4
        arrays = dict(
            points=np.array(
                [[102, 204, 308], [-1, 11, 13], [96, 202, 306]], dtype=np.float32
            ),
            rgb=np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.uint8),
            scales=np.array([2.0, 4.0, 2.0]),
            timestamps_camera=np.array([125.0, 101.0, 125.0]),
            frame_indices=np.array([2, 1, 2], dtype=np.int32),
            camera_poses=poses,
            camera_timestamps=np.array(record["timestamps_camera"]),
        )
        self.save_cache(path, manifest, arrays)
        reader = lambda _: SimpleNamespace(
            positions=arrays["points"], rgb=arrays["rgb"]
        )
        return path, manifest, arrays, reader

    def save_cache(self, path, manifest, arrays):
        cache_path = path.parent / "cloud.npz"
        np.savez(cache_path, **arrays)
        manifest["cache"] = {"path": str(cache_path), "sha256": sha256(cache_path)}
        path.write_text(json.dumps(manifest))

    def test_fixed_scale_uses_each_camera_origin_and_preserves_support_rgb_poses(self):
        with tempfile.TemporaryDirectory() as directory:
            path, manifest, arrays, reader = self.fixed_scale_fixture(directory)
            original = load_scene(path, ply_reader=reader)
            scene = load_scene(path, ply_reader=reader, fixed_scale=1.0)
            np.testing.assert_equal(
                scene["points"], [[101, 202, 304], [-4, 8, 10], [98, 201, 303]]
            )
            self.assertEqual(scene["points"].dtype, np.float32)
            np.testing.assert_equal(scene["rgb"], original["rgb"])
            np.testing.assert_equal(
                scene["cameras"]["segments"], original["cameras"]["segments"]
            )
            np.testing.assert_equal(
                scene["cameras"]["colors"], original["cameras"]["colors"]
            )
            np.testing.assert_equal(scene["camera_record"], original["camera_record"])
            np.testing.assert_equal(scene["view_points"][:3], scene["points"])
            self.assertFalse(
                np.array_equal(scene["view_points"], original["view_points"])
            )
            self.assertFalse(np.array_equal(scene["center"], original["center"]))
            self.assertEqual(scene["scale_metadata"]["fixed_scale"], 1.0)
            self.assertEqual(
                scene["scale_metadata"]["cache_sha256"], manifest["cache"]["sha256"]
            )
            self.assertEqual(scene["scale_metadata"]["source_camera_poses"], 4)
            self.assertEqual(
                sha256(path.parent / "cloud.npz"), manifest["cache"]["sha256"]
            )
            np.testing.assert_equal(arrays["points"], original["points"])

    def test_fixed_scale_is_opt_in_and_rejects_unverified_or_external_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path, manifest, arrays, reader = self.fixed_scale_fixture(directory)
            for change, message in (
                ({"path": "cloud.npz", "sha256": "0" * 64}, "SHA-256 mismatch"),
                ({"path": "../cloud.npz", "sha256": "0" * 64}, "sibling"),
                ({"path": "cloud.npz", "sha256": "invalid"}, "SHA-256 is invalid"),
                ({}, "requires manifest.cache"),
            ):
                with self.subTest(cache=change):
                    manifest["cache"] = change
                    path.write_text(json.dumps(manifest))
                    scene = load_scene(path, ply_reader=reader)
                    np.testing.assert_equal(scene["points"], arrays["points"])
                    self.assertEqual(
                        scene["scale_metadata"]["mode"], "saved_pose_derived_per_frame"
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        load_scene(path, ply_reader=reader, fixed_scale=1.0)
            external = path.parent / "outside"
            external.mkdir()
            (external / "cache.npz").write_bytes(b"external")
            (path.parent / "link.npz").symlink_to(external / "cache.npz")
            manifest["cache"] = {
                "path": "link.npz",
                "sha256": sha256(external / "cache.npz"),
            }
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "sibling"):
                load_scene(path, ply_reader=reader, fixed_scale=1.0)

    def test_fixed_scale_rejects_invalid_scale_cache_values_and_pose_association(self):
        with tempfile.TemporaryDirectory() as directory:
            path, manifest, arrays, reader = self.fixed_scale_fixture(directory)
            for scale in (True, 0, -1, float("nan"), float("inf")):
                with self.subTest(scale=scale), self.assertRaisesRegex(
                    ValueError, "finite and positive"
                ):
                    load_scene(path, ply_reader=reader, fixed_scale=scale)
            corruptions = (
                ("points", arrays["points"] + 1, "XYZ/RGB"),
                ("rgb", arrays["rgb"] + 1, "XYZ/RGB"),
                ("points", arrays["points"][:2], "XYZ/RGB"),
                ("scales", np.array([0.0, 4.0, 2.0]), "point scales"),
                ("scales", np.array([np.nan, 4.0, 2.0]), "point scales"),
                ("scales", np.ones(2), "point scales"),
                (
                    "timestamps_camera",
                    np.array([125.0, 101.001, 125.0]),
                    "exactly match",
                ),
                ("timestamps_camera", np.array([125.0, 101.0, 201.0]), "exactly match"),
                (
                    "timestamps_camera",
                    np.array([101.0, 101.0, 125.0]),
                    "one Depth frame",
                ),
                ("scales", np.array([1.0, 4.0, 2.0]), "one Depth frame"),
                (
                    "camera_timestamps",
                    np.array([100.0, 101.0, 101.0, 200.0]),
                    "strictly increasing",
                ),
                ("frame_indices", np.array([2, 1, 4]), "frame indices"),
                ("frame_indices", np.array([2.0, 1.0, 2.0]), "frame indices"),
            )
            for key, value, message in corruptions:
                with self.subTest(field=key, message=message):
                    self.save_cache(path, manifest, dict(arrays, **{key: value}))
                    with self.assertRaisesRegex(ValueError, message):
                        load_scene(path, ply_reader=reader, fixed_scale=1.0)
            bad_poses = arrays["camera_poses"].copy()
            bad_poses[1, 0, 3] += 1
            self.save_cache(path, manifest, dict(arrays, camera_poses=bad_poses))
            with self.assertRaisesRegex(ValueError, "differ from exported"):
                load_scene(path, ply_reader=reader, fixed_scale=1.0)
            bad_poses[1, 0, 0] = 2
            self.save_cache(path, manifest, dict(arrays, camera_poses=bad_poses))
            with self.assertRaisesRegex(ValueError, "proper rigid"):
                load_scene(path, ply_reader=reader, fixed_scale=1.0)

    def rgb_override_fixture(self, manifest_path, points, rgb):
        directory = manifest_path.parent / "white-balanced"
        directory.mkdir()
        replacement = np.array(
            [[120, 100, 80], [90, 95, 101], [220, 221, 230]], dtype=np.uint8
        )
        npy_path = directory / "colors.npy"
        np.save(npy_path, replacement, allow_pickle=False)
        record = {
            "schema_name": "vistream.pointcloud-rgb-override",
            "schema_version": 1,
            "source_manifest_sha256": sha256(manifest_path),
            "source_xyz_sha256": hashlib.sha256(
                np.asarray(points, dtype="<f4").tobytes(order="C")
            ).hexdigest(),
            "source_rgb_sha256": hashlib.sha256(
                np.asarray(rgb, dtype="u1").tobytes(order="C")
            ).hexdigest(),
            "points": len(points),
            "rgb": {"path": npy_path.name, "sha256": sha256(npy_path)},
            "color_label": "Oxford official white-balanced RGB",
            "provenance": {"unrecognized_extra": "ignored by viewer"},
        }
        path = directory / "override.json"
        path.write_text(json.dumps(record))
        return path, record, replacement

    def test_rgb_override_preserves_native_geometry_and_fixed_scale_cache_validation(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            path, _, arrays, reader = self.fixed_scale_fixture(directory)
            override, record, replacement = self.rgb_override_fixture(
                path, arrays["points"], arrays["rgb"]
            )
            for scale in (None, 1.0):
                with self.subTest(fixed_scale=scale):
                    native = load_scene(path, ply_reader=reader, fixed_scale=scale)
                    scene = load_scene(
                        path,
                        ply_reader=reader,
                        fixed_scale=scale,
                        rgb_override=override,
                    )
                    np.testing.assert_equal(scene["rgb"], replacement)
                    np.testing.assert_equal(native["rgb"], arrays["rgb"])
                    for key in ("points", "view_points", "center", "radius"):
                        np.testing.assert_equal(scene[key], native[key])
                    np.testing.assert_equal(scene["cameras"], native["cameras"])
                    np.testing.assert_equal(scene["axes"], native["axes"])
                    np.testing.assert_equal(
                        scene["camera_record"], native["camera_record"]
                    )
                    self.assertEqual(scene["scale_metadata"], native["scale_metadata"])
                    self.assertEqual(
                        scene["color_metadata"]["color_label"], record["color_label"]
                    )
                    self.assertEqual(scene["color_metadata"]["mode"], "rgb_override")
                    self.assertEqual(
                        native["color_metadata"]["mode"], "original_camera_rgb"
                    )
                    self.assertEqual(
                        scene["color_metadata"]["source_xyz_sha256"],
                        record["source_xyz_sha256"],
                    )

    def test_rgb_override_is_bound_to_manifest_native_xyz_rgb_and_point_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, arrays, reader = self.fixed_scale_fixture(directory)
            override, record, _ = self.rgb_override_fixture(
                path, arrays["points"], arrays["rgb"]
            )
            for field in (
                "source_manifest_sha256",
                "source_xyz_sha256",
                "source_rgb_sha256",
            ):
                for value in ("0" * 64, "invalid"):
                    with self.subTest(field=field, value=value):
                        override.write_text(json.dumps(dict(record, **{field: value})))
                        with self.assertRaisesRegex(ValueError, field):
                            load_scene(path, ply_reader=reader, rgb_override=override)
            override.write_text(json.dumps(record))
            for field, expected in (
                ("points", "source_xyz_sha256"),
                ("rgb", "source_rgb_sha256"),
            ):
                reordered = dict(arrays, **{field: arrays[field][::-1]})
                with self.subTest(reordered=field), self.assertRaisesRegex(
                    ValueError, expected
                ):
                    load_scene(
                        path,
                        ply_reader=lambda _: SimpleNamespace(
                            positions=reordered["points"], rgb=reordered["rgb"]
                        ),
                        rgb_override=override,
                    )
            fixed = load_scene(path, ply_reader=reader, fixed_scale=1.0)
            record["source_xyz_sha256"] = hashlib.sha256(
                fixed["points"].astype("<f4").tobytes(order="C")
            ).hexdigest()
            override.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "source_xyz_sha256"):
                load_scene(
                    path, ply_reader=reader, fixed_scale=1.0, rgb_override=override
                )

    def test_rgb_override_rejects_wrong_schema_count_hash_dtype_shape_and_pickle(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, arrays, reader = self.fixed_scale_fixture(directory)
            override, record, replacement = self.rgb_override_fixture(
                path, arrays["points"], arrays["rgb"]
            )
            invalid_records = (
                (dict(record, schema_name="unknown"), "v1 JSON"),
                (dict(record, schema_version=True), "v1 JSON"),
                (dict(record, points=2), "point count"),
                (dict(record, points=3.0), "point count"),
                (dict(record, color_label=" "), "color_label"),
                (
                    dict(record, rgb={"path": "colors.npy", "sha256": "0" * 64}),
                    "SHA-256 mismatch",
                ),
            )
            for bad, message in invalid_records:
                with self.subTest(message=message):
                    override.write_text(json.dumps(bad))
                    with self.assertRaisesRegex(ValueError, message):
                        load_scene(path, ply_reader=reader, rgb_override=override)
            for replacement in (
                replacement.astype(np.float32),
                replacement[:2],
                replacement.reshape(-1),
                replacement.astype(object),
            ):
                with self.subTest(
                    dtype=str(replacement.dtype), shape=replacement.shape
                ):
                    npy_path = override.parent / "colors.npy"
                    np.save(npy_path, replacement)
                    record["rgb"]["sha256"] = sha256(npy_path)
                    override.write_text(json.dumps(record))
                    with self.assertRaises(ValueError):
                        load_scene(path, ply_reader=reader, rgb_override=override)

    def test_rgb_override_rejects_escape_symlinks_and_never_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, arrays, reader = self.fixed_scale_fixture(directory)
            override, record, replacement = self.rgb_override_fixture(
                path, arrays["points"], arrays["rgb"]
            )
            np.save(path.parent / "external.npy", replacement, allow_pickle=False)
            (override.parent / "link.npy").symlink_to(path.parent / "external.npy")
            for filename, message in (
                ("../external.npy", "sibling basename"),
                ("link.npy", "outside its directory"),
            ):
                with self.subTest(path=filename):
                    record["rgb"]["path"] = filename
                    override.write_text(json.dumps(record))
                    with self.assertRaisesRegex(ValueError, message):
                        load_scene(path, ply_reader=reader, rgb_override=override)
                    np.testing.assert_equal(
                        load_scene(path, ply_reader=reader)["rgb"], arrays["rgb"]
                    )
            with self.assertRaises(FileNotFoundError):
                load_scene(
                    path,
                    ply_reader=reader,
                    rgb_override=override.parent / "absent.json",
                )

    def display_mask_fixture(self, manifest_path, display_points):
        directory = manifest_path.parent / "noise-filter"
        directory.mkdir()
        mask = np.array([True, True, False])
        npy_path = directory / "keep.npy"
        np.save(npy_path, mask, allow_pickle=False)
        record = {
            "schema_name": "vistream.pointcloud-display-mask",
            "schema_version": 1,
            "source_manifest_sha256": sha256(manifest_path),
            "source_display_xyz_sha256": hashlib.sha256(
                np.asarray(display_points, dtype="<f4").tobytes(order="C")
            ).hexdigest(),
            "points": 3,
            "retained_points": 2,
            "source_depth_frames": 2,
            "retained_depth_frames": 2,
            "filter_label": "Confidence and isolated-point filter",
            "mask": {"path": npy_path.name, "sha256": sha256(npy_path)},
        }
        path = directory / "mask.json"
        path.write_text(json.dumps(record))
        return path, record, mask

    def test_display_mask_is_reversible_with_fixed_scale_and_official_rgb(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, arrays, reader = self.fixed_scale_fixture(directory)
            override, _, replacement = self.rgb_override_fixture(
                path, arrays["points"], arrays["rgb"]
            )
            native = load_scene(
                path, ply_reader=reader, fixed_scale=1.0, rgb_override=override
            )
            mask_path, _, mask = self.display_mask_fixture(path, native["points"])
            scene = load_scene(
                path,
                ply_reader=reader,
                fixed_scale=1.0,
                rgb_override=override,
                filter_mask=mask_path,
            )
            for key in (
                "points",
                "rgb",
                "view_points",
                "center",
                "radius",
                "cameras",
                "axes",
                "camera_record",
            ):
                np.testing.assert_equal(scene[key], native[key])
            for filtered in (True, False, True):
                with self.subTest(filtered=filtered):
                    payload = display_payload(scene, filtered)
                    expected_points = (
                        native["points"][mask] if filtered else native["points"]
                    )
                    expected_rgb = replacement[mask] if filtered else replacement
                    np.testing.assert_equal(payload["points"], expected_points)
                    np.testing.assert_equal(payload["rgb"], expected_rgb)
                    self.assertEqual(payload["displayed_points"], 2 if filtered else 3)
                    self.assertEqual(payload["displayed_depth_frames"], 2)
                    if not filtered:
                        self.assertIs(payload["points"], scene["points"])
                        self.assertIs(payload["rgb"], scene["rgb"])
            np.testing.assert_equal(scene["points"], native["points"])
            np.testing.assert_equal(scene["rgb"], replacement)
            without_mask = display_payload(native)
            self.assertIs(without_mask["points"], native["points"])
            self.assertIs(without_mask["rgb"], native["rgb"])
            self.assertIsNone(without_mask["displayed_depth_frames"])

    def test_display_mask_binds_to_post_fixed_xyz_manifest_and_point_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, arrays, reader = self.fixed_scale_fixture(directory)
            fixed = load_scene(path, ply_reader=reader, fixed_scale=1.0)
            mask_path, record, _ = self.display_mask_fixture(path, fixed["points"])
            with self.assertRaisesRegex(ValueError, "source_display_xyz_sha256"):
                load_scene(path, ply_reader=reader, filter_mask=mask_path)
            for key in ("source_manifest_sha256", "source_display_xyz_sha256"):
                for value in ("0" * 64, "invalid"):
                    with self.subTest(key=key, value=value):
                        mask_path.write_text(json.dumps(dict(record, **{key: value})))
                        with self.assertRaisesRegex(ValueError, key):
                            load_scene(
                                path,
                                ply_reader=reader,
                                fixed_scale=1.0,
                                filter_mask=mask_path,
                            )
            record["source_display_xyz_sha256"] = hashlib.sha256(
                arrays["points"].astype("<f4").tobytes(order="C")
            ).hexdigest()
            mask_path.write_text(json.dumps(record))
            reordered = lambda _: SimpleNamespace(
                positions=arrays["points"][::-1], rgb=arrays["rgb"][::-1]
            )
            with self.assertRaisesRegex(ValueError, "source_display_xyz_sha256"):
                load_scene(path, ply_reader=reordered, filter_mask=mask_path)

    def test_display_mask_rejects_bad_schema_counts_frame_stats_and_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, arrays, reader = self.fixed_scale_fixture(directory)
            mask_path, record, _ = self.display_mask_fixture(path, arrays["points"])
            for fields, message in (
                ({"schema_name": "unknown"}, "v1 JSON"),
                ({"schema_version": True}, "v1 JSON"),
                ({"points": 3.0}, "point count"),
                ({"points": 4}, "point count"),
                ({"retained_points": 0}, "positive"),
                ({"retained_points": 4}, "positive"),
                ({"retained_points": 3}, "true count"),
                ({"retained_points": True}, "positive"),
                ({"source_depth_frames": 0}, "frame counts"),
                ({"source_depth_frames": 4}, "frame counts"),
                ({"retained_depth_frames": 0}, "frame counts"),
                ({"retained_depth_frames": 3}, "frame counts"),
                ({"retained_depth_frames": True}, "frame counts"),
                ({"filter_label": " "}, "filter_label"),
            ):
                with self.subTest(fields=fields):
                    mask_path.write_text(json.dumps(dict(record, **fields)))
                    with self.assertRaisesRegex(ValueError, message):
                        load_scene(path, ply_reader=reader, filter_mask=mask_path)

    def test_display_mask_rejects_hash_dtype_shape_pickle_and_path_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, arrays, reader = self.fixed_scale_fixture(directory)
            mask_path, record, mask = self.display_mask_fixture(path, arrays["points"])
            npy_path = mask_path.parent / "keep.npy"
            record["mask"]["sha256"] = "0" * 64
            mask_path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_scene(path, ply_reader=reader, filter_mask=mask_path)
            for invalid in (
                mask.astype(np.uint8),
                mask[:2],
                mask.reshape(3, 1),
                mask.astype(object),
            ):
                with self.subTest(dtype=invalid.dtype, shape=invalid.shape):
                    np.save(npy_path, invalid)
                    record["mask"]["sha256"] = sha256(npy_path)
                    mask_path.write_text(json.dumps(record))
                    with self.assertRaises(ValueError):
                        load_scene(path, ply_reader=reader, filter_mask=mask_path)
            np.save(path.parent / "external.npy", mask, allow_pickle=False)
            (mask_path.parent / "link.npy").symlink_to(path.parent / "external.npy")
            for name, message in (
                ("../external.npy", "sibling basename"),
                ("link.npy", "outside its directory"),
            ):
                record["mask"] = {
                    "path": name,
                    "sha256": sha256(path.parent / "external.npy"),
                }
                mask_path.write_text(json.dumps(record))
                with self.subTest(path=name), self.assertRaisesRegex(
                    ValueError, message
                ):
                    load_scene(path, ply_reader=reader, filter_mask=mask_path)
            np.testing.assert_equal(
                load_scene(path, ply_reader=reader)["points"], arrays["points"]
            )

    def test_camera_fit_encloses_full_bounds_for_narrow_and_wide_viewports(self):
        for aspect in (0.4, 1.0, 2.0):
            for top in (False, True):
                view = camera_view(np.array([3.0, 4.0, 5.0]), 100.0, aspect, top)
                distance = np.linalg.norm(view["position"] - view["look_at"])
                horizontal_fov = 2 * np.arctan(np.tan(view["fov"] / 2) * aspect)
                self.assertGreater(
                    distance * np.sin(min(view["fov"], horizontal_fov) / 2), 100
                )
                self.assertLess(view["near"], distance - 100)
                self.assertGreater(view["far"], distance + 100)

    def test_tight_fit_uses_full_perspective_support_without_clipping(self):
        center = np.array([3.0, 4.0, 5.0])
        points = center + np.array(
            [
                [x, y, z]
                for x in (-100.0, 100.0)
                for y in (-5.0, 5.0)
                for z in (-2.0, 2.0)
            ]
        )
        radius = np.linalg.norm([100.0, 5.0, 2.0])
        for aspect in (0.4, 1.0, 2.0):
            for top in (False, True):
                view = camera_view(center, radius, aspect, top, points)
                direction = view["position"] - view["look_at"]
                distance = np.linalg.norm(direction)
                direction /= distance
                right = np.cross(view["up_direction"], direction)
                right /= np.linalg.norm(right)
                up = np.cross(direction, right)
                local = (points - center) @ np.column_stack((right, up, direction))
                depth = distance - local[:, 2]
                horizontal = np.abs(local[:, 0]) / (
                    depth * np.tan(view["fov"] / 2) * aspect
                )
                vertical = np.abs(local[:, 1]) / (depth * np.tan(view["fov"] / 2))
                self.assertTrue(np.all(depth > view["near"]))
                self.assertTrue(np.all(depth < view["far"]))
                extent = max(horizontal.max(), vertical.max())
                self.assertLess(extent, 1.0)
                self.assertGreater(extent, 0.90)

    def test_requested_share_runs_without_blocking_the_viewer(self):
        entered, release = threading.Event(), threading.Event()

        def request_share_url(verbose):
            self.assertFalse(verbose)
            entered.set()
            release.wait(2)
            return "https://preview.example.invalid"

        with contextlib.redirect_stdout(io.StringIO()) as output:
            thread = share_in_background(
                SimpleNamespace(request_share_url=request_share_url)
            )
            self.assertTrue(entered.wait(1))
            self.assertTrue(thread.is_alive())
            release.set()
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertIn(
            "VIStream public preview: https://preview.example.invalid",
            output.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
