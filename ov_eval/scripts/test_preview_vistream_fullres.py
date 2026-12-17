"""Numerical and HTTP checks for the full-resolution point-cloud preview."""

import asyncio
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image

from preview_vistream_fullres import (
    Scene, make_app, orbit_basis, projected_bounds, rasterize, validate_view,
)
from render_vistream_fullres import sha256, splat
from vistream_camera_frames import validate_settings


DEFAULT_VIEW = dict(
    mode="orbit", azimuth=-60, elevation=30, zoom=1, pan_x=0, pan_y=0,
    camera_index=0, show_cameras=True, point_size=1,
)
PER_FRAME_SCALE = dict(
    mode="per_frame", source="runtime", policy=dict(window_intervals=10, minimum_vio_displacement_m=.05),
    frame_field="native_scale", min=.5078, median=1.0644, max=1.7752,
)
PER_FRAME_DISPLAY = dict(scale_label="Per-frame runtime scale", subtitle="Original RGB · per-frame runtime scale · whole sequence")
FIXED_METADATA_KEYS = [
    "scene_id", "title", "selected_points", "source_points", "depth_frames", "fixed_scale",
    "filter_label", "camera_times", "default_view", "static_figures", "sampling", "rendering", "mask_sha256",
]


def canvas(width=160, height=120):
    return np.full((height, width, 3), 255, np.uint8), np.full((height, width), np.inf)


class FullresRasterTests(unittest.TestCase):
    def test_one_pixel_fused_projection_matches_existing_static_raster(self):
        rng = np.random.default_rng(20260916)
        xyz = rng.uniform(-4, 4, (10000, 3)).astype(np.float32)
        # Coincident points and opposite sides of the near plane are explicit.
        xyz = np.concatenate((xyz, [[0, 0, 2], [0, 0, 2], [0, 0, -1], [0, 0, .01]])).astype(np.float32)
        colors = rng.integers(0, 256, (len(xyz), 3), dtype=np.uint8)
        for azimuth, elevation, origin in ((-60, 30, [0, 0, 0]), (27, -15, [1.2, -2.1, .6])):
            basis = orbit_basis(azimuth, elevation)
            origin = np.asarray(origin, dtype=np.float64)
            projected = (xyz.astype(np.float64) - origin) @ basis
            for perspective, limits in ((False, [-5., 5., -4., 4.]), (True, [70., 65., 80., 60.])):
                with self.subTest(angles=(azimuth, elevation), perspective=perspective):
                    limits = np.asarray(limits)
                    actual, actual_depth = canvas()
                    expected, expected_depth = canvas()
                    counts = rasterize(xyz, colors, basis, origin, perspective, limits, .05, 1, actual, actual_depth)
                    expected_counts = splat(projected, colors, np.ones(len(xyz), bool), expected, expected_depth, perspective, limits, .05)
                    self.assertEqual(counts, expected_counts)
                    self.assertEqual(counts[0], len(xyz))
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_allclose(actual_depth, expected_depth, atol=1e-14, rtol=1e-14)

    def test_occlusion_near_clip_and_first_point_ties(self):
        xyz = np.array([[0, 0, 2], [0, 0, 1], [0, 0, 1], [0, 0, -.1], [0, 0, .05]], np.float32)
        colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 0, 0], [100, 100, 100]], np.uint8)
        # Exact near-plane value is represented in float64 for the boundary check.
        xyz = xyz.astype(np.float64)
        xyz[-1, 2] = .05
        image, depth = canvas(4, 4)
        counts = rasterize(xyz, colors, np.eye(3), np.zeros(3), True, np.array([1., 1., 2., 2.]), .05, 1, image, depth)
        self.assertEqual(counts, (5, 3))
        np.testing.assert_array_equal(image[2, 2], [0, 255, 0])
        self.assertEqual(depth[2, 2], 1)

    def test_screen_splats_change_coverage_without_skipping_points(self):
        xyz = np.array([[0., 0., 2.], [0., 0., 1.]], np.float32)
        colors = np.array([[255, 0, 0], [0, 255, 0]], np.uint8)
        for size in (1, 2, 3):
            with self.subTest(size=size):
                image, depth = canvas(7, 7)
                counts = rasterize(xyz, colors, np.eye(3), np.zeros(3), True, np.array([1., 1., 3., 3.]), .05, size, image, depth)
                self.assertEqual(counts, (2, 2))
                selected = np.isfinite(depth)
                self.assertEqual(int(selected.sum()), size * size)
                np.testing.assert_array_equal(image[selected], np.tile([0, 255, 0], (size * size, 1)))

    def test_bounds_and_basis_preserve_geometry(self):
        rng = np.random.default_rng(123)
        xyz = rng.normal(size=(1000, 3)).astype(np.float32)
        original = xyz.copy()
        for angles in ((-60, 30), (0, 89.9), (37, -89.9)):
            basis = orbit_basis(*angles)
            np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-15)
            self.assertAlmostEqual(np.linalg.det(basis), 1)
            lower, upper = projected_bounds(xyz, basis)
            reference = xyz.astype(np.float64) @ basis
            np.testing.assert_allclose(lower, reference.min(axis=0), atol=1e-14)
            np.testing.assert_allclose(upper, reference.max(axis=0), atol=1e-14)
        np.testing.assert_array_equal(xyz, original)


class ViewValidationTests(unittest.TestCase):
    def test_valid_frontend_payload_and_defaults(self):
        payload = dict(width=1600, height=1200, elevation=89.9, zoom=12, pan_x=-2, pan_y=2, point_size=3)
        view = validate_view(payload, DEFAULT_VIEW, 2)
        self.assertEqual(view["width"], 1600)
        self.assertEqual(view["mode"], "orbit")
        self.assertEqual(view["pan_y"], 2.)
        self.assertNotIn("width", DEFAULT_VIEW)

    def test_invalid_numeric_types_ranges_and_nonfinite_values(self):
        invalid = [
            {"azimuth": 10 ** 400}, {"azimuth": float("nan")},
            {"zoom": float("inf")}, {"zoom": True}, {"zoom": "1"},
            {"elevation": 90}, {"pan_y": 2.1}, {"zoom": .149},
            {"camera_index": -1}, {"camera_index": 2}, {"camera_index": True},
            {"point_size": 4}, {"point_size": 1.0}, {"width": 1601},
            {"height": 119}, {"width": True}, {"show_cameras": 1},
            {"mode": "perspective"}, {"extra": "ignored?"},
        ]
        for bad in invalid:
            with self.subTest(bad=str(bad)[:80]):
                with self.assertRaises(ValueError):
                    validate_view({"width": 640, "height": 480, **bad}, DEFAULT_VIEW, 2)
        for payload in (None, [], "orbit", 42):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                validate_view(payload, DEFAULT_VIEW, 2)


def write_manifest(root, config, manifest):
    (root / "manifest.json").write_text(json.dumps(manifest))
    config["manifest"]["sha256"] = sha256(root / "manifest.json")


def scene_identity(config):
    keys = (config[name]["sha256"] for name in ("manifest", "keep_mask", "camera_record"))
    return hashlib.sha256("".join(keys).encode()).hexdigest()[:16]


class SceneLoadTests(unittest.TestCase):
    @staticmethod
    def fixture(root, per_frame=False):
        xyz = np.array([[0, 0, 2], [100, 0, 0], [.3, .2, 3], [0, 0, 1], [0, 100, 0], [1, 0, 4]], np.float32)
        rgb = np.arange(18, dtype=np.uint8).reshape(6, 3)
        mask = np.array([True, False, True, True, False, True])
        for name, array in (("xyz", xyz), ("rgb", rgb), ("keep", mask)):
            np.save(root / (name + ".npy"), array)

        def item(name):
            return {"path": name, "sha256": sha256(root / name)}

        manifest = dict(schema_name="vistream.fullres-pointcloud", schema_version=1,
                        points=6, depth_frames=2, fixed_scale=.9457287243424076,
                        arrays={name: item(name + ".npy") for name in ("xyz", "rgb")})
        if per_frame:
            manifest.update(fixed_scale=None, display_scale=PER_FRAME_SCALE)
        (root / "manifest.json").write_text(json.dumps(manifest))
        poses = np.tile(np.eye(4), (2, 1, 1))
        poses[1, 0, 3] = 1
        intrinsics = np.tile([[80., 0, 79.5], [0, 80., 59.5], [0, 0, 1.]], (2, 1, 1))
        settings = validate_settings({"camera_color_source": "time", "camera_stride": 10})
        cameras = dict(units="m", cloud_scale_applied=False, convention="T_G_C; camera +X right, +Y down, +Z forward",
                       T_G_C=poses.tolist(), intrinsics=intrinsics.tolist(), timestamps_camera=[100., 110.],
                       selected_poses=2, segments=20, settings=settings, depth_grid=[120, 160],
                       color_source="time", time_cmap="turbo", time_color_origin_camera_s=100., time_color_duration_s=10.)
        (root / "cameras.json").write_text(json.dumps(cameras))
        Image.new("RGB", (4, 3), "white").save(root / "overview.png")
        config = dict(manifest=item("manifest.json"), keep_mask=item("keep.npy"), expected_selected_points=4,
                      camera_record=item("cameras.json"), default_view=dict(DEFAULT_VIEW),
                      static_figures={"overview": item("overview.png")}, title="Test", filter_label="10 px / 16%",
                      near_m=.05, cache_views=2, max_width=1600, max_height=1200)
        if per_frame:
            config.update(PER_FRAME_DISPLAY)
        return config, xyz, rgb, mask

    def test_compaction_keeps_exact_source_coordinates_colors_order_and_all_cameras(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, xyz, rgb, mask = self.fixture(root)
            scene = Scene(config, root, root)
            np.testing.assert_array_equal(scene.xyz, xyz[mask])
            np.testing.assert_array_equal(scene.rgb, rgb[mask])
            self.assertFalse(scene.xyz.flags.writeable)
            self.assertEqual(len(scene.segments), 20)
            self.assertEqual(scene.metadata["camera_times"], [0., 10.])
            self.assertEqual(scene.metadata["selected_points"], 4)
            self.assertEqual(scene.metadata["sampling"], "none")
            config["expected_selected_points"] = 5
            with self.assertRaisesRegex(ValueError, "point count mismatch"):
                Scene(config, root, root)
            config["expected_selected_points"] = 4
            (root / "rgb.npy").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                Scene(config, root, root)

    def test_scene_render_png_cache_and_camera_pan_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, _, _, _ = self.fixture(root)
            scene = Scene(config, root, root)
            view = validate_view(dict(width=160, height=120, mode="camera", show_cameras=False), DEFAULT_VIEW, 2)
            with redirect_stdout(io.StringIO()):
                png, stats = scene.render(view)
                repeated, cached = scene.render(view)
                shifted, shifted_stats = scene.render(dict(view, pan_x=.1, pan_y=.1))
            self.assertEqual(stats["visited_points"], 4)
            self.assertEqual(shifted_stats["visited_points"], 4)
            self.assertFalse(stats["cache_hit"])
            self.assertTrue(cached["cache_hit"])
            self.assertEqual(png, repeated)
            before = np.asarray(Image.open(io.BytesIO(png)))
            after = np.asarray(Image.open(io.BytesIO(shifted)))
            self.assertEqual(before.shape, (120, 160, 3))
            # A positive normalized pan moves each visible sample right and down.
            np.testing.assert_array_equal(before[:-12, :-16], after[12:, 16:])

    def test_fixed_scale_metadata_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, _, _, _ = self.fixture(root)
            scene = Scene(config, root, root)
            expected = dict(
                scene_id=scene_identity(config), title="Test", selected_points=4, source_points=6,
                depth_frames=2, fixed_scale=.9457287243424076, filter_label="10 px / 16%",
                camera_times=[0., 10.], default_view=DEFAULT_VIEW, static_figures={"overview": "/figures/overview.png"},
                sampling="none", rendering="server-side opaque z-buffer; every retained point visited",
                mask_sha256=config["keep_mask"]["sha256"],
            )
            # Key order is part of the served /api/scene bytes.
            self.assertEqual(list(scene.metadata), FIXED_METADATA_KEYS)
            self.assertEqual(json.dumps(scene.metadata), json.dumps(expected))

    def test_per_frame_manifest_adds_scale_range_label_and_subtitle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, xyz, rgb, mask = self.fixture(root, per_frame=True)
            scene = Scene(config, root, root)
            np.testing.assert_array_equal(scene.xyz, xyz[mask])
            np.testing.assert_array_equal(scene.rgb, rgb[mask])
            metadata = scene.metadata
            self.assertEqual(list(metadata), FIXED_METADATA_KEYS + ["display_scale", "scale_label", "subtitle"])
            self.assertIsNone(metadata["fixed_scale"])
            self.assertEqual(metadata["scene_id"], scene_identity(config))
            self.assertEqual(metadata["selected_points"], 4)
            self.assertEqual(metadata["display_scale"], dict(
                mode="per_frame", source="runtime", frame_field="native_scale", min=.5078, median=1.0644, max=1.7752))
            self.assertEqual(metadata["scale_label"], "Per-frame runtime scale")
            self.assertEqual(metadata["subtitle"], "Original RGB · per-frame runtime scale · whole sequence")
            # A null or absent fixed_scale reads as per-frame. scale_label stays optional (the
            # page falls back to 'Per-frame scale'), but the static one-scale subtitle must be replaced.
            base = json.loads((root / "manifest.json").read_text())
            del config["scale_label"]
            without_subtitle = {key: value for key, value in config.items() if key != "subtitle"}
            for manifest in (base, {key: value for key, value in base.items() if key != "fixed_scale"}):
                with self.subTest(fixed_scale_key="fixed_scale" in manifest):
                    write_manifest(root, config, manifest)
                    metadata = Scene(config, root, root).metadata
                    self.assertIsNone(metadata["fixed_scale"])
                    self.assertEqual(list(metadata), FIXED_METADATA_KEYS + ["display_scale", "subtitle"])
                    with self.assertRaisesRegex(ValueError, "per-frame scene requires a subtitle"):
                        Scene(without_subtitle, root, root)

    def test_scale_contract_rejects_invalid_or_ambiguous_manifests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, _, _, _ = self.fixture(root, per_frame=True)
            base = json.loads((root / "manifest.json").read_text())
            summary = base["display_scale"]
            cases = [
                ("requires a per_frame", dict(base, display_scale=None)),
                ("requires a per_frame", {key: value for key, value in base.items() if key != "display_scale"}),
                ("requires a per_frame", dict(base, display_scale=dict(summary, mode="fixed"))),
                ("requires a per_frame", dict(base, display_scale=dict(summary, source="gt"))),
                ("requires a per_frame", dict(base, display_scale=dict(summary, frame_field="scale"))),
                ("display_scale range", dict(base, display_scale=dict(summary, min=1.1))),
                ("display_scale range", dict(base, display_scale=dict(summary, max=float("nan")))),
                ("display_scale range", dict(base, display_scale=dict(summary, min=True))),
                ("display_scale range", dict(base, display_scale=dict(summary, min=0))),
                ("display_scale range", dict(base, display_scale={key: value for key, value in summary.items() if key != "median"})),
                ("must not declare display_scale", dict(base, fixed_scale=.9)),
            ]
            for bad in (0, -1., float("nan"), float("inf"), True, "0.9"):
                cases.append(("fixed_scale must be finite", dict(base, fixed_scale=bad, display_scale=None)))
            for message, manifest in cases:
                with self.subTest(manifest=json.dumps(manifest)[-140:]):
                    write_manifest(root, config, manifest)
                    with self.assertRaisesRegex(ValueError, message):
                        Scene(config, root, root)
            write_manifest(root, config, base)
            for key, bad in (("scale_label", ""), ("scale_label", "  "), ("subtitle", None), ("subtitle", 3)):
                with self.subTest(key=key, bad=bad), self.assertRaisesRegex(ValueError, key):
                    Scene(dict(config, **{key: bad}), root, root)
            self.assertIsNone(Scene(config, root, root).metadata["fixed_scale"])


class FakeScene:
    def __init__(self):
        self.defaults = dict(DEFAULT_VIEW)
        self.poses = np.tile(np.eye(4), (2, 1, 1))
        self.xyz = np.zeros((4, 3), dtype=np.float32)
        self.config = dict(max_width=1600, max_height=1200)
        self.metadata = dict(scene_id="test-scene", selected_points=4, default_view=self.defaults)
        self.figures = {}
        self.gate = None
        self.started = threading.Event()
        output = io.BytesIO()
        Image.new("RGB", (4, 3), "white").save(output, format="PNG")
        self.png = output.getvalue()

    def render(self, view):
        self.started.set()
        if self.gate is not None:
            if not self.gate.wait(5):
                raise RuntimeError("test gate timed out")
        return self.png, dict(visited_points=4, seconds=.01, cache_hit=False)


class PreviewApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.scene = FakeScene()
        self.client = TestClient(TestServer(make_app(self.scene)))
        await self.client.start_server()

    async def asyncTearDown(self):
        if self.scene.gate is not None:
            self.scene.gate.set()
        await self.client.close()

    async def test_metadata_index_health_and_render_headers(self):
        response = await self.client.get("/")
        self.assertEqual(response.status, 200)
        self.assertIn('id="viewport"', await response.text())
        response = await self.client.get("/api/scene")
        self.assertEqual((await response.json())["scene_id"], "test-scene")
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        response = await self.client.get("/health")
        self.assertTrue((await response.json())["ready"])
        response = await self.client.post("/api/render", json=dict(width=640, height=480))
        self.assertEqual(response.status, 200)
        self.assertEqual(response.headers["Content-Type"], "image/png")
        self.assertEqual(response.headers["X-Selected-Points"], "4")
        self.assertEqual(response.headers["X-Visited-Points"], "4")
        self.assertEqual(response.headers["X-Scene-Id"], "test-scene")
        self.assertEqual(await response.read(), self.scene.png)
        self.assertEqual((await self.client.get("/figures/unknown.png")).status, 404)

    async def test_index_keeps_fixed_scale_text_and_reads_optional_fields(self):
        page = await (await self.client.get("/")).text()
        # Fixed-scale scenes keep the static label, subtitle and six-decimal value.
        for text in ('<dt id="scale-label">Scale</dt>', ">Original RGB · one scale · whole sequence</p>",
                     "if (Number.isFinite(scene.fixed_scale)) {",
                     "$('fixed-scale').textContent = Number(scene.fixed_scale).toFixed(6);",
                     "if (scene.subtitle) $('scene-subtitle').textContent = scene.subtitle;",
                     "scene.scale_label || ", "scene.display_scale"):
            with self.subTest(text=text):
                self.assertIn(text, page)

    async def test_invalid_json_and_invalid_views_return_400(self):
        for payload in ([], None, {"width": 640, "height": 480, "azimuth": 10 ** 400},
                        {"width": 640, "height": 480, "show_cameras": 1},
                        {"width": 640, "height": 480, "camera_index": 2},
                        {"width": 100000, "height": 480}, {"width": 640}):
            with self.subTest(payload=str(payload)[:60]):
                response = await self.client.post("/api/render", data=json.dumps(payload), headers={"Content-Type": "application/json"})
                self.assertEqual(response.status, 400)
                self.assertIn("error", await response.json())
        response = await self.client.post("/api/render", data="{broken")
        self.assertEqual(response.status, 400)

    async def test_render_queue_is_bounded_and_metadata_stays_responsive(self):
        self.scene.gate = threading.Event()
        tasks = []
        try:
            tasks.append(asyncio.create_task(self.client.post("/api/render", json=dict(width=640, height=480))))
            for _ in range(100):
                if self.scene.started.is_set():
                    break
                await asyncio.sleep(.005)
            self.assertTrue(self.scene.started.is_set())
            tasks.append(asyncio.create_task(self.client.post("/api/render", json=dict(width=641, height=480))))
            await asyncio.sleep(.05)
            response = await self.client.post("/api/render", json=dict(width=642, height=480))
            self.assertEqual(response.status, 429)
            self.assertEqual(response.headers["Retry-After"], "2")
            response = await self.client.get("/health")
            self.assertEqual(response.status, 200)
        finally:
            self.scene.gate.set()
            if tasks:
                responses = await asyncio.gather(*tasks)
                for response in responses:
                    self.assertEqual(response.status, 200)
                    await response.read()


class PerFrameSceneApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.config, _, _, _ = SceneLoadTests.fixture(root, per_frame=True)
        # Load outside the event loop, as main() does before serving.
        self.scene = Scene(self.config, root, root)

    async def test_scene_endpoint_serializes_null_fixed_scale_and_renders(self):
        client = TestClient(TestServer(make_app(self.scene)))
        await client.start_server()
        try:
            data = await (await client.get("/api/scene")).json()
            self.assertIn("fixed_scale", data)
            self.assertIsNone(data["fixed_scale"])
            self.assertEqual(data["display_scale"]["median"], 1.0644)
            self.assertEqual((data["scale_label"], data["subtitle"]), tuple(PER_FRAME_DISPLAY.values()))
            with redirect_stdout(io.StringIO()):
                response = await client.post("/api/render", json=dict(width=160, height=120))
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers["X-Scene-Id"], scene_identity(self.config))
                self.assertEqual(response.headers["X-Visited-Points"], "4")
                await response.read()
        finally:
            await client.close()


if __name__ == "__main__":
    unittest.main()
