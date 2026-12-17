#!/usr/bin/env python3
"""Regression tests for the standalone trajectory overlay contracts."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from visualize_vistream_trajectories import (
    Track,
    line_indices,
    load_track,
    prepare,
    render,
    resolve_input,
)


class TrajectoryVisualizationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.times = np.array([0.0, 1.0, 2.0, 3.0])
        self.points = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.2], [0.0, 1.0, 0.3]]
        )

    def tearDown(self):
        self.directory.cleanup()

    def write_tum(self, name, points=None, times=None, quaternions=None):
        points = self.points if points is None else np.asarray(points)
        times = self.times if times is None else np.asarray(times)
        if quaternions is None:
            quaternions = np.tile([0.0, 0.0, 0.0, 1.0], (len(points), 1))
        path = self.root / (name + ".tum")
        np.savetxt(path, np.column_stack([times, points, quaternions]))
        return path

    def spec(self, name, role="baseline", **changes):
        result = {
            "name": name,
            "path": name + ".tum",
            "format": "tum",
            "unit": "m",
            "frame": "camera",
            "clock": "imu",
            "timestamp_unit": "s",
            "role": role,
            "gap_s": 1.1,
            "alignment": {"mode": "none"},
        }
        result.update(changes)
        return result

    def config(self, specs, **changes):
        result = {
            "schema_version": 1,
            "reference": "VIStream",
            "time_axis": {"clock": "imu"},
            "trajectories": specs,
            "alignment": {"support_s": [0.0, 3.0], "association_tolerance_s": 0.02},
        }
        result.update(changes)
        return result

    def test_more_than_six_inputs_and_missing_baseline_are_retained_in_exports(self):
        self.write_tum("VIStream")
        specs = [self.spec("VIStream", role="ours")]
        for index in range(9):
            name = "method" + str(index)
            self.write_tum(name, self.points + np.array([0.0, index * 0.02, 0.0]))
            specs.append(self.spec(name))
        specs.append(self.spec("missing", optional=True))
        config = self.config(specs, rendering={"dpi": 40, "basename": "one-scene"})
        path = self.root / "figure.yaml"
        path.write_text(yaml.safe_dump(config))
        manifest = render(path, self.root / "export")
        self.assertEqual(manifest["layout"], "single_axes_overlay")
        self.assertEqual(len(manifest["trajectories"]), 10)
        self.assertEqual(manifest["unavailable"][0]["name"], "missing")
        for suffix in ("png", "pdf", "svg"):
            self.assertGreater(
                (self.root / "export" / ("one-scene." + suffix)).stat().st_size, 100
            )
        svg = (self.root / "export/one-scene.svg").read_text()
        self.assertIn("missing (unavailable)", svg)
        self.assertIn("VIStream (comparison reference)", svg)
        with (self.root / "export/one-scene-coordinates.csv").open() as stream:
            coordinates = list(csv.DictReader(stream))
        self.assertEqual(
            set(row["method"] for row in coordinates),
            {spec["name"] for spec in specs[:-1]},
        )
        self.assertEqual(len(coordinates), 40)
        with self.assertRaises(FileExistsError):
            render(path, self.root / "export")

    def test_gap_and_declared_shared_gauge_reset_are_separate_lines(self):
        track = Track(
            self.spec("x", gap_s=0.5),
            np.array([0.0, 0.1, 2.0, 2.1, 2.2]),
            np.zeros((5, 3)),
            np.array(["a", "a", "a", "b", "b"]),
            {},
        )
        self.assertEqual(
            [part.tolist() for part in line_indices(track)], [[0, 1], [2], [3, 4]]
        )

    def test_metric_se3_keeps_scale_and_rejects_sim3_or_scaled_fixed_transform(self):
        self.write_tum("VIStream")
        self.write_tum("metric", self.points * 2 + np.array([4, -1, 0.2]))
        specs = [
            self.spec("VIStream", role="ours"),
            self.spec("metric", alignment={"mode": "se3"}),
        ]
        tracks, _, _ = prepare(self.config(specs), self.root)
        self.assertEqual(tracks[1].provenance["alignment"]["scale"], 1.0)
        self.assertAlmostEqual(
            np.linalg.norm(tracks[1].points[1] - tracks[1].points[0]), 2.0
        )
        for declaration in (
            {"mode": "sim3"},
            {
                "mode": "fixed",
                "scale": 2.0,
                "rotation": np.eye(3).tolist(),
                "translation": [0, 0, 0],
            },
        ):
            specs[1]["alignment"] = declaration
            with self.assertRaisesRegex(ValueError, "metric"):
                prepare(self.config(specs), self.root)

    def test_model_sim3_and_all_fits_share_reference_indices(self):
        self.write_tum("VIStream")
        self.write_tum("model", self.points * 2 + 1)
        self.write_tum("other", self.points[:3] + 2, times=self.times[:3])
        specs = [
            self.spec("VIStream", role="ours"),
            self.spec("model", unit="model", alignment={"mode": "sim3"}),
            self.spec("other", alignment={"mode": "se3"}),
        ]
        tracks, _, alignment = prepare(self.config(specs), self.root)
        self.assertEqual(alignment["common_reference_indices"], [0, 1, 2])
        self.assertAlmostEqual(tracks[1].provenance["alignment"]["scale"], 0.5)
        np.testing.assert_allclose(tracks[1].points, self.points, atol=1e-12)
        self.assertEqual(
            tracks[1].provenance["alignment"]["common_reference_indices"],
            tracks[2].provenance["alignment"]["common_reference_indices"],
        )

    def test_native_model_se3_opt_in_keeps_scale_and_shares_sim3_fit_support(self):
        self.write_tum("VIStream")
        self.write_tum("raw", self.points * 2 + [3, -4, 1])
        self.write_tum("metric", self.points[:3], times=self.times[:3])
        specs = [
            self.spec("VIStream", role="ours"),
            self.spec(
                "HS Sim3", path="raw.tum", unit="model", alignment={"mode": "sim3"}
            ),
            self.spec(
                "HS SE3",
                path="raw.tum",
                unit="model",
                alignment={"mode": "se3", "native_model_scale": True},
            ),
            self.spec("metric", alignment={"mode": "se3"}),
        ]
        tracks, missing, aligned = prepare(self.config(specs), self.root)
        self.assertEqual(missing, [])
        self.assertEqual(aligned["common_reference_indices"], [0, 1, 2])
        sim3, se3 = tracks[1:3]
        self.assertEqual(len(sim3.points), 4)
        self.assertEqual(len(se3.points), 4)
        self.assertAlmostEqual(sim3.provenance["alignment"]["scale"], 0.5)
        self.assertEqual(se3.provenance["alignment"]["scale"], 1.0)
        self.assertEqual(sim3.provenance["sha256"], se3.provenance["sha256"])
        self.assertEqual(
            sim3.provenance["alignment"]["matched_input_indices"],
            se3.provenance["alignment"]["matched_input_indices"],
        )
        np.testing.assert_allclose(sim3.points, self.points, atol=1e-12)
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(se3.points, axis=0), axis=1),
            2 * np.linalg.norm(np.diff(self.points, axis=0), axis=1),
        )
        path = self.root / "native-scale.yaml"
        path.write_text(yaml.safe_dump(self.config(specs, rendering={"dpi": 40})))
        manifest = render(path, self.root / "native-export")
        self.assertEqual(manifest["units"], "reference meters")
        self.assertEqual(manifest["native_model_scale_trajectories"], ["HS SE3"])
        self.assertIn(
            "no metric scale calibration",
            manifest["trajectories"][2]["scale_interpretation"],
        )
        svg = (self.root / "native-export/trajectories.svg").read_text()
        self.assertIn("HS SE3 (native scale)", svg)
        self.assertIn("x (reference m)", svg)

    def test_native_scale_requires_explicit_model_se3_and_cannot_scale_lever_arm(self):
        self.write_tum("VIStream")
        self.write_tum("raw", self.points * 2)
        ours = self.spec("VIStream", role="ours")
        raw = self.spec("raw", unit="model", alignment={"mode": "se3"})
        with self.assertRaisesRegex(ValueError, "native_model_scale"):
            prepare(self.config([ours, raw]), self.root)
        for unit, mode, flag in [
            ("m", "se3", True),
            ("model", "sim3", True),
            ("model", "none", True),
            ("model", "se3", 1),
        ]:
            raw.update(unit=unit, alignment={"mode": mode, "native_model_scale": flag})
            with self.assertRaisesRegex(ValueError, "native_model_scale"):
                prepare(self.config([ours, raw]), self.root)
        raw.update(
            unit="model",
            frame="base",
            T_base_camera=np.eye(4).tolist(),
            alignment={"mode": "se3", "native_model_scale": True},
        )
        with self.assertRaisesRegex(ValueError, "metric positions"):
            prepare(self.config([ours, raw]), self.root)

    def test_degenerate_alignment_is_rejected(self):
        line = np.column_stack([np.arange(4), np.zeros((4, 2))])
        self.write_tum("VIStream", line)
        self.write_tum("other", line + 1)
        with self.assertRaisesRegex(ValueError, "collinear"):
            prepare(
                self.config(
                    [
                        self.spec("VIStream", role="ours"),
                        self.spec("other", alignment={"mode": "se3"}),
                    ]
                ),
                self.root,
            )

    def test_body_camera_lever_arm_rotates_with_body_and_is_not_scaled(self):
        quaternion = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
        self.write_tum("body", quaternions=np.tile(quaternion, (4, 1)))
        extrinsic = np.eye(4)
        extrinsic[0, 3] = 0.2
        track = load_track(
            self.spec("body", frame="body", T_body_camera=extrinsic.tolist()),
            self.root,
            "imu",
        )
        np.testing.assert_allclose(track.points, self.points + [0, 0.2, 0], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "second"):
            load_track(
                self.spec("body", T_body_camera=extrinsic.tolist()), self.root, "imu"
            )

    def test_mixed_clock_requires_offset_and_converts_units_once(self):
        self.write_tum("camera", times=self.times * 1e9)
        spec = self.spec("camera", timestamp_unit="ns", clock="camera")
        with self.assertRaisesRegex(ValueError, "mixed clocks"):
            load_track(spec, self.root, "imu")
        spec["time_offset_s"] = 0.012
        track = load_track(spec, self.root, "imu")
        np.testing.assert_allclose(track.times, self.times + 0.012)

    def test_missing_gt_uses_only_explicit_fallback(self):
        self.write_tum("VIStream")
        specs = [
            self.spec("VIStream", role="ours"),
            self.spec("GT", role="reference", optional=True),
        ]
        config = self.config(specs, reference="GT")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            prepare(config, self.root)
        config["reference_fallback"] = "VIStream"
        _, missing, alignment = prepare(config, self.root)
        self.assertEqual(alignment["reference"], "VIStream")
        self.assertEqual(alignment["unavailable_reference_replaced"], "GT")
        self.assertFalse(alignment["reference_is_ground_truth"])
        self.assertEqual(len(missing), 1)

    def test_csv_mapping_and_independent_reset_selection(self):
        path = self.root / "mapping.csv"
        path.write_text(
            "stamp,east,north,up,map\n0,0,0,0,first\n1,1,0,0,first\n2,0,0,0,reset\n3,0,1,0,reset\n"
        )
        spec = self.spec(
            "csv",
            path=path.name,
            format="csv",
            columns={
                "timestamp": "stamp",
                "position": ["east", "north", "up"],
                "segment": "map",
            },
        )
        with self.assertRaisesRegex(ValueError, "independent reset gauges"):
            load_track(spec, self.root, "imu")
        spec["segment_select"] = "reset"
        track = load_track(spec, self.root, "imu")
        np.testing.assert_equal(track.times, [2, 3])
        self.assertEqual(track.segments.tolist(), ["reset", "reset"])

    def test_hdf5_camera_pose_and_eligibility_contract(self):
        import h5py

        path = self.root / "run.h5"
        poses = np.tile(np.eye(4), (4, 1, 1))
        poses[:, :3, 3] = self.points
        with h5py.File(path, "w") as stream:
            group = stream.create_group("tracking")
            group["T_G_C"] = poses
            group["timestamp_imu"] = self.times
            group["timestamp_camera"] = self.times - 0.01
            group["evaluation_eligible"] = [0, 1, 1, 1]
        spec = self.spec("VIStream", role="ours", path=path.name, format="hdf5")
        track = load_track(spec, self.root, "imu")
        np.testing.assert_equal(track.points, self.points[1:])
        spec["clock"] = "camera"
        spec["timestamp_field"] = "timestamp_camera"
        spec["time_offset_s"] = 0.01
        camera = load_track(spec, self.root, "imu")
        np.testing.assert_allclose(camera.times, self.times[1:])
        spec["frame"] = "body"
        with self.assertRaisesRegex(ValueError, "already represents"):
            load_track(spec, self.root, "imu")

    def test_declared_base_frame_inputs_preserve_their_physical_origin(self):
        self.write_tum("VIStream")
        self.write_tum("GT")
        config = self.config(
            [
                self.spec("VIStream", role="ours", frame="base"),
                self.spec("GT", role="reference", frame="base"),
            ],
            reference="GT",
            point_frame="base",
        )
        tracks, _, _ = prepare(config, self.root)
        np.testing.assert_equal(tracks[0].points, self.points)
        self.assertEqual(tracks[0].provenance["output_point"], "physical base origin")

    def test_optional_unassociated_or_degenerate_baseline_is_labeled_unavailable(self):
        self.write_tum("VIStream")
        self.write_tum("late", times=self.times + 100)
        self.write_tum("line", np.column_stack([np.arange(4), np.zeros((4, 2))]))
        specs = [
            self.spec("VIStream", role="ours"),
            self.spec("late", optional=True, alignment={"mode": "se3"}),
            self.spec("line", optional=True, alignment={"mode": "se3"}),
        ]
        tracks, unavailable, _ = prepare(self.config(specs), self.root)
        self.assertEqual([track.spec["name"] for track in tracks], ["VIStream"])
        self.assertEqual({item["name"] for item in unavailable}, {"late", "line"})
        self.assertTrue(
            all("alignment unsupported" in item["reason"] for item in unavailable)
        )

    def test_home_expansion_precedes_explicit_base_directory(self):
        expected = Path("~/trajectory.tum").expanduser().resolve()
        self.assertEqual(
            resolve_input(self.root / "different", "~/trajectory.tum"), expected
        )

    def test_headerless_csv_uses_explicit_zero_based_column_indices(self):
        path = self.root / "positions.csv"
        path.write_text("0,3,2,1\n1,6,5,4\n")
        track = load_track(
            self.spec(
                "csv",
                format="csv",
                path=path.name,
                header=False,
                columns={"timestamp": 0, "position": [3, 2, 1]},
            ),
            self.root,
            "imu",
        )
        np.testing.assert_equal(track.points, [[1, 2, 3], [4, 5, 6]])

    def test_optional_collinear_subset_cannot_break_valid_required_alignment(self):
        points = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]]
        )
        self.write_tum("GT", points)
        self.write_tum("VIStream", points + 3)
        self.write_tum("sparse", points[:3] + 5, times=self.times[:3])
        ours = self.spec("VIStream", role="ours", alignment={"mode": "se3"})
        sparse = self.spec("sparse", optional=True, alignment={"mode": "se3"})
        reference = self.spec("GT", role="reference")
        for order in ([ours, sparse, reference], [sparse, reference, ours]):
            tracks, unavailable, alignment = prepare(
                self.config(order, reference="GT"), self.root
            )
            plotted = next(
                track for track in tracks if track.spec["name"] == "VIStream"
            )
            np.testing.assert_allclose(plotted.points, points, atol=1e-12)
            self.assertEqual(plotted.provenance["alignment"]["scale"], 1.0)
            self.assertEqual(alignment["common_reference_indices"], [0, 1, 2, 3])
            self.assertEqual(
                alignment["optional_support_fallback"][
                    "rejected_common_reference_indices"
                ],
                [0, 1, 2],
            )
            self.assertEqual([item["name"] for item in unavailable], ["sparse"])

    def test_lower_rate_optional_retains_one_shared_nondegenerate_fit_population(self):
        self.write_tum("GT")
        self.write_tum("VIStream", self.points + 3)
        selected = np.array([0, 1, 3])
        self.write_tum("sparse", self.points[selected] + 5, times=self.times[selected])
        specs = [
            self.spec("VIStream", role="ours", alignment={"mode": "se3"}),
            self.spec("sparse", optional=True, alignment={"mode": "se3"}),
            self.spec("GT", role="reference"),
        ]
        tracks, unavailable, alignment = prepare(
            self.config(specs, reference="GT"), self.root
        )
        self.assertEqual(unavailable, [])
        self.assertEqual(alignment["common_reference_indices"], selected.tolist())
        self.assertNotIn("optional_support_fallback", alignment)
        for track in tracks[:2]:
            self.assertEqual(
                track.provenance["alignment"]["common_reference_indices"],
                selected.tolist(),
            )
            self.assertEqual(track.provenance["alignment"]["scale"], 1.0)


if __name__ == "__main__":
    unittest.main()
