#!/usr/bin/env python3
"""Verify full-index global radius decisions against independent references."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from filter_vistream_radius import apply_radius, resolve_radius, run, sha256

FIXED_SCALE = 0.9457287243424076
PER_FRAME_DISPLAY = {"mode": "per_frame", "source": "runtime",
                     "policy": {"window_intervals": 10}, "frame_field": "native_scale",
                     "min": 0.5078013580013548, "median": 1.0644328918381096,
                     "max": 1.7751904752260097}


def brute_force(points, radius, minimum):
    if len(points) < minimum or radius <= 0 or minimum <= 1:
        return np.ones(len(points), bool)
    distances_squared = np.sum((points[:, None] - points[None, :]) ** 2, axis=2)
    return np.count_nonzero(distances_squared <= radius**2, axis=1) >= minimum


def write_cloud(base, xyz, input_keep, **source_fields):
    """Write a two-frame source and return its config without scale keys."""
    np.save(base / "xyz.npy", xyz)
    np.save(base / "input.npy", input_keep)
    half = len(xyz) // 2
    frames = [{"frame_index": 3, "start": 0, "count": half, "timestamp_camera": 10.0},
              {"frame_index": 5, "start": half, "count": len(xyz) - half,
               "timestamp_camera": 10.4}]
    (base / "frames.json").write_text(json.dumps(frames))

    def item(name):
        return {"path": name, "sha256": sha256(base / name)}
    source = dict({"schema_name": "vistream.fullres-pointcloud", "points": len(xyz),
                   "depth_frames": 2, "arrays": {"xyz": item("xyz.npy")},
                   "frames": item("frames.json")}, **source_fields)
    (base / "source.json").write_text(json.dumps(source))
    (base / "upstream.py").write_text("# upstream provenance fixture\n")
    return {"schema_version": 1, "manifest": item("source.json"),
            "input_keep_mask": item("input.npy"), "upstream_source": item("upstream.py"),
            "min_points": 16, "chunk_points": 7, "workers": 1, "output_dir": "out"}


class RadiusMaskTests(unittest.TestCase):
    def apply(self, xyz, mask=None, radius=0.1, minimum=16, chunk=17,
              algorithm="kth_exact_boundary", enabled=True):
        result = np.empty(len(xyz), bool)
        with tempfile.TemporaryDirectory() as temp:
            stats = apply_radius(xyz, mask, result, temp, radius, minimum,
                                 enabled, chunk, 2, algorithm)
            self.assertEqual(list(Path(temp).iterdir()), [])
        return result, stats

    def test_duplicates_self_and_inclusive_radius_boundary(self):
        points = np.vstack((np.zeros((15, 3)), [1, 0, 0], [4, 0, 0]))
        expected = np.array([True] * 16 + [False])
        np.testing.assert_array_equal(brute_force(points, 1, 16), expected)
        for algorithm in ("radius_count", "kth_exact_boundary"):
            actual, stats = self.apply(points, radius=1, algorithm=algorithm)
            np.testing.assert_array_equal(actual, expected)
            self.assertGreater(stats["query_ball_point_queries"], 0)

    def test_near_boundary_and_large_coordinate_translation(self):
        for origin in (0.0, 1e6):
            for boundary in (np.nextafter(1.0, 0), 1.0, np.nextafter(1.0, np.inf)):
                points = np.vstack((np.zeros((15, 3)), [boundary, 0, 0], [3, 0, 0]))
                points[:, 0] += origin
                expected = brute_force(points, 1, 16)
                for algorithm in ("radius_count", "kth_exact_boundary"):
                    actual, _ = self.apply(points, radius=1, algorithm=algorithm)
                    np.testing.assert_array_equal(actual, expected)

    def test_short_circuit_retains_input_without_resurrecting_excluded_points(self):
        points = np.arange(30, dtype=np.float32).reshape(10, 3)
        mask = np.arange(10) % 2 == 0
        for args in ({}, {"radius": 0}, {"radius": -0.1},
                     {"minimum": 1}, {"enabled": False}):
            actual, stats = self.apply(points, mask, **args)
            np.testing.assert_array_equal(actual, mask)
            self.assertTrue(stats["upstream_short_circuit"])
        actual, stats = self.apply(np.empty((0, 3)))
        self.assertEqual(actual.size, 0)
        self.assertTrue(stats["upstream_short_circuit"])

    def test_global_neighbors_cross_chunks_and_masked_index_mapping(self):
        rng = np.random.default_rng(318)
        points = rng.normal(size=(211, 3)).astype(np.float32)
        points[::3] *= 0.03
        mask = np.arange(len(points)) % 5 != 0
        expected = np.zeros(len(points), bool)
        expected[mask] = brute_force(points[mask].astype(np.float64), 0.1, 16)
        for chunk in (1, 13, 1000):
            for algorithm in ("radius_count", "kth_exact_boundary"):
                actual, stats = self.apply(points, mask, chunk=chunk, algorithm=algorithm)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(stats["input_points"], int(mask.sum()))
                self.assertEqual(stats["kept_points"], int(expected.sum()))

    def test_saved_output_is_bound_to_scale_source_and_full_index_space(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            xyz = np.vstack((np.zeros((16, 3)), [0.05, 0, 0], [2, 0, 0])).astype(np.float32)
            np.save(base / "xyz.npy", xyz)
            input_keep = np.ones(len(xyz), bool)
            input_keep[1] = False
            np.save(base / "input.npy", input_keep)
            frames = [{"frame_index": i, "start": i * 9, "count": 9,
                       "timestamp_camera": float(i)} for i in range(2)]
            (base / "frames.json").write_text(json.dumps(frames))
            def item(name):
                return {"path": name, "sha256": sha256(base / name)}
            source = {"schema_name": "vistream.fullres-pointcloud", "points": len(xyz),
                      "fixed_scale": 0.5, "depth_frames": 2,
                      "arrays": {"xyz": item("xyz.npy")}, "frames": item("frames.json")}
            (base / "source.json").write_text(json.dumps(source))
            (base / "upstream.py").write_text("# upstream provenance fixture\n")
            config = {"schema_version": 1, "manifest": item("source.json"),
                      "input_keep_mask": item("input.npy"),
                      "upstream_source": item("upstream.py"), "fixed_scale": 0.5,
                      "radius_model": 0.1, "min_points": 16, "chunk_points": 5,
                      "workers": 1, "output_dir": "out"}
            config_path = base / "config.yaml"
            config_path.write_text(yaml.safe_dump(dict(config, fixed_scale=1.0)))
            with self.assertRaisesRegex(ValueError, "fixed_scale"):
                run(config_path, base)
            config_path.write_text(yaml.safe_dump(config))
            with contextlib.redirect_stdout(io.StringIO()):
                manifest = run(config_path, base)
            expected = np.zeros(len(xyz), bool)
            expected[input_keep] = brute_force(xyz[input_keep].astype(np.float64), 0.05, 16)
            result = np.load(base / "out/keep.npy")
            np.testing.assert_array_equal(result, expected)
            self.assertEqual(manifest["parameters"]["radius_m"], 0.05)
            self.assertEqual(manifest["statistics"]["kept_points"], int(result.sum()))
            self.assertEqual(manifest["keep_mask"]["sha256"], sha256(base / "out/keep.npy"))
            self.assertEqual(manifest["sources"]["upstream_save_points"]["sha256"],
                             sha256(base / "upstream.py"))
            frame_counts = json.loads((base / "out/frame-statistics.json").read_text())
            self.assertEqual([f["kept_points"] for f in frame_counts],
                             [int(result[:9].sum()), int(result[9:].sum())])
            self.assertEqual(sorted(path.name for path in (base / "out").iterdir()),
                             ["frame-statistics.json", "keep.npy", "manifest.json"])
            with self.assertRaisesRegex(ValueError, "already exist"):
                run(config_path, base)
            # The upstream file only records provenance, so the rule runs without it.
            without = {key: value for key, value in config.items() if key != "upstream_source"}
            config_path.write_text(yaml.safe_dump(dict(without, output_dir="out_without_upstream")))
            with contextlib.redirect_stdout(io.StringIO()):
                manifest = run(config_path, base)
            self.assertIsNone(manifest["sources"]["upstream_save_points"])
            np.testing.assert_array_equal(np.load(base / "out_without_upstream/keep.npy"), expected)

    def test_per_frame_source_applies_the_configured_metric_radius(self):
        rng = np.random.default_rng(902)
        # About 16 neighbors fall within 5 cm, so any rescaled radius changes decisions.
        xyz = (rng.random((300, 3)) * 0.21).astype(np.float32)
        input_keep = rng.random(len(xyz)) > 0.1
        survivors = xyz[input_keep].astype(np.float64)
        expected = np.zeros(len(xyz), bool)
        expected[input_keep] = brute_force(survivors, 0.05, 16)
        for scale in (PER_FRAME_DISPLAY["min"], PER_FRAME_DISPLAY["median"]):
            self.assertFalse(np.array_equal(expected[input_keep],
                                            brute_force(survivors, 0.05 * scale, 16)))
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            basis = "5 cm metric display radius for the runtime per-frame scale view"
            config = dict(write_cloud(base, xyz, input_keep, fixed_scale=None,
                                      display_scale=PER_FRAME_DISPLAY),
                          radius_m=0.05, radius_basis=basis)
            config_path = base / "config.yaml"
            config_path.write_text(yaml.safe_dump(dict(config, radius_model=0.1)))
            with self.assertRaisesRegex(ValueError, "not fixed_scale or radius_model"):
                run(config_path, base)
            self.assertFalse((base / "out").exists())
            config_path.write_text(yaml.safe_dump(config))
            with contextlib.redirect_stdout(io.StringIO()):
                manifest = run(config_path, base)
            result = np.load(base / "out/keep.npy")
            np.testing.assert_array_equal(result, expected)
            self.assertTrue(0 < result.sum() < input_keep.sum())
            saved = json.loads((base / "out/manifest.json").read_text())
            for record in (manifest, saved):
                parameters = record["parameters"]
                self.assertEqual({key: parameters[key] for key in ("radius_m", "fixed_scale", "radius_basis")},
                                 {"radius_m": 0.05, "fixed_scale": None, "radius_basis": basis})
                self.assertNotIn("radius_model", parameters)
                self.assertEqual(record["statistics"]["radius_m"], 0.05)
                self.assertEqual(record["statistics"]["kept_points"], int(result.sum()))
                adaptation = record["semantics"]["scale_adaptation"]
                self.assertIn("used unchanged", adaptation)
                self.assertNotIn("radius_model *", adaptation)

    def test_scale_guards_reject_mixed_radius_conventions(self):
        per_frame = {"fixed_scale": None, "display_scale": PER_FRAME_DISPLAY}
        fixed = {"fixed_scale": FIXED_SCALE}
        fixed_cfg = {"fixed_scale": FIXED_SCALE, "radius_model": 0.1}
        good = {"radius_m": 0.05, "radius_basis": "metric display radius"}
        rejected = [
            (per_frame, dict(good, fixed_scale=1.0), "not fixed_scale or radius_model"),
            (per_frame, dict(good, radius_model=0.1), "not fixed_scale or radius_model"),
            (per_frame, {"radius_basis": "metric"}, "numeric radius_m"),
            (per_frame, dict(good, radius_m=None), "numeric radius_m"),
            (per_frame, dict(good, radius_m="wide"), "numeric radius_m"),
            # YAML 1.1 loads radius_m: yes as True; bools and numeric strings are not radii.
            (per_frame, dict(good, radius_m=True), "numeric radius_m"),
            (per_frame, dict(good, radius_m=False), "numeric radius_m"),
            (per_frame, dict(good, radius_m="0.05"), "numeric radius_m"),
            (per_frame, dict(good, radius_m=b"0.2"), "numeric radius_m"),
            (per_frame, dict(good, radius_m=0.0), "finite and positive"),
            (per_frame, dict(good, radius_m=-0.05), "finite and positive"),
            (per_frame, dict(good, radius_m=float("nan")), "finite and positive"),
            (per_frame, dict(good, radius_m=float("inf")), "finite and positive"),
            (per_frame, {"radius_m": 0.05}, "radius_basis"),
            (per_frame, dict(good, radius_basis=" "), "radius_basis"),
            (per_frame, dict(good, radius_basis=5), "radius_basis"),
            ({"fixed_scale": None}, good, "per-frame display scale"),
            ({"fixed_scale": None, "display_scale": dict(PER_FRAME_DISPLAY, mode="fixed")},
             good, "per-frame display scale"),
            (fixed, dict(fixed_cfg, radius_m=0.05), "not radius_m or radius_basis"),
            (fixed, dict(fixed_cfg, radius_basis="metric"), "not radius_m or radius_basis"),
            (dict(fixed, display_scale=PER_FRAME_DISPLAY), fixed_cfg, "cannot declare"),
            (fixed, dict(fixed_cfg, fixed_scale=1.0), "fixed_scale must equal"),
        ]
        for source, cfg, message in rejected:
            with self.subTest(source=source, cfg=cfg):
                with self.assertRaisesRegex(ValueError, message):
                    resolve_radius(cfg, source)
        # A YAML integer radius stays valid and is recorded as a float.
        radius, parameters, _ = resolve_radius(dict(good, radius_m=1), per_frame)
        self.assertEqual((type(radius), radius, parameters["radius_m"]), (float, 1.0, 1.0))
        # A fixed-scale configuration resolves its metric radius from the source scale.
        self.assertEqual(resolve_radius(fixed_cfg, fixed), (
            0.09457287243424077,
            {"radius_model": 0.1, "fixed_scale": FIXED_SCALE, "radius_m": 0.09457287243424077},
            "radius_m = radius_model * source fixed_scale"))


if __name__ == "__main__":
    unittest.main()
