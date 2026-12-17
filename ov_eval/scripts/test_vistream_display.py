#!/usr/bin/env python3
"""Tests of the display flow's planning, view parsing, render configs, cropping and page data (no stage is run)."""

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

import vistream_display as display

# The settings blocks the view page printed on 2026-10-24 and 2026-10-25.
PAGE_BLOCK = """scene: keble04 merged (parts 0, 1), cluster filter, submap scale correction on
azimuth_deg: 61.4
elevation_deg: 30.9
limits: [-19.251, 81.871, -8.126, 67.715]   # projected metres: xmin, xmax, ymin, ymax
raster_px: [4800, 3600]
metres_per_raster_px: 0.0211
show_cameras: true
scale_bar: true
background: white
"""


def view_of(seq, export: str, keep: str, cameras: str):
    """Point a sequence's page and renders at prepared files instead of its chain outputs."""
    seq.view = lambda: (seq.root / export, seq.root / keep, seq.root / cameras)
    return seq


def write_sequence(root: Path, assets=None, chain=None) -> Path:
    config = {
        "name": "seq", "title": "Seq", "work_dir": "out",
        "inputs": {key: "in/" + key for key in ("run", "poses", "pose_provenance", "calibration", "estimator_config", "images_zip")},
        "assets": assets or {}, "chain": chain or {},
    }
    path = root / "sequence.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


class PlanningTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()

    def tearDown(self):
        self._tmp.cleanup()

    def states(self, **kwargs):
        seq = display.Sequence(write_sequence(self.root, **kwargs))
        return seq, display.stage_states(seq, display.build_stages(seq))

    def test_paths_resolve_against_the_sequence_file(self):
        seq = display.Sequence(write_sequence(self.root))
        self.assertEqual(seq.input("run"), self.root / "in/run")
        self.assertEqual(seq.work, self.root / "out")
        self.assertEqual(seq.rel(self.root / "out/fullres"), "out/fullres")

    def test_directory_names_follow_the_parameters(self):
        seq = display.Sequence(write_sequence(self.root))
        self.assertEqual(seq.confidence_dir.name, "confidence10")
        self.assertEqual(seq.range_dir.name, "conf10-cap30")
        self.assertEqual(seq.guard_dir.name, "sky-guard-dark40")
        self.assertEqual(seq.radius_dir.relative_to(seq.work).as_posix(), "fullres-corrected/hs-radius/conf10-cap30-r0.1-p8")
        self.assertEqual(seq.export_dir.name, "fullres-corrected")
        hs = display.Sequence(write_sequence(self.root, chain={"radius": {"min_points": 16}}))
        self.assertEqual(hs.radius_dir.name, "conf10-cap30")              # HorizonStream's rule keeps the old names
        changed = display.Sequence(write_sequence(self.root, chain={"confidence": {"percentile": 20}, "submap_scale": False}))
        self.assertEqual(changed.confidence_dir.name, "confidence20")
        self.assertEqual(changed.export_dir.name, "fullres")

    def test_without_assets_the_horizonstream_stages_are_skipped(self):
        seq, state = self.states()
        for name in ("rgb-grid", "sky", "dark-guard", "sky-guarded"):
            self.assertTrue(state[name].startswith("skipped"), name)
        for name in ("sample", "confidence", "range", "submap-scale", "rescale", "radius"):
            self.assertEqual(state[name], "pending", name)
        self.assertEqual(seq.chain_label(), "runtime scale, submap scale correction, no sky mask")
        self.assertTrue(state["state-scale"].startswith("skipped: runtime scale"))

    def test_the_label_follows_the_outputs_that_exist(self):
        seq = display.Sequence(write_sequence(self.root))
        self.assertEqual(seq.chain_label(), "runtime scale, submap scale correction, no sky mask")
        path = seq.full / "sky-mask/keep.npy"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x")
        self.assertEqual(seq.chain_label(), "runtime scale, submap scale correction")

    def test_with_every_asset_only_the_anchor_is_skipped(self):
        assets = {key: "assets/" + key for key in display.ASSET_KEYS}
        seq, state = self.states(assets=assets)
        self.assertTrue(state.pop("state-scale").startswith("skipped"))     # no capture bag, so no Depth scale records
        self.assertTrue(state.pop("offline").startswith("skipped: disabled"))   # the offline refinement is opt-in
        self.assertTrue(all(value == "pending" for value in state.values()), state)

    def test_the_offline_refinement_gets_its_own_export_and_the_later_filters_follow_it(self):
        plain = display.Sequence(write_sequence(self.root))
        self.assertEqual(plain.offline_tag, "")
        self.assertFalse(plain.fusion)
        self.assertEqual(plain.export_dir, plain.scaled_dir)
        self.assertEqual(plain.cameras, plain.runtime_cameras)
        seq, state = self.states(chain={"offline": {"enabled": True}})      # loop closure, per-frame scale and fusion
        self.assertEqual(state["offline"], "pending")
        self.assertEqual(state["rgb-grid"], "pending")     # the image grid no longer waits for the sky assets
        self.assertTrue(state["sky"].startswith("skipped"))
        self.assertEqual(seq.scaled_dir.name, "fullres-corrected")
        self.assertEqual(seq.export_dir.name, "fullres-corrected-offline")
        self.assertEqual(seq.cameras, seq.export_dir / "offline" / "cameras.json")
        self.assertEqual(seq.offline_keep, seq.export_dir / "offline" / "keep.npy")
        self.assertEqual(seq.radius_dir.parent.parent, seq.export_dir)
        self.assertEqual(seq.view(), (seq.export_dir, seq.final_keep(), seq.cameras))
        self.assertIn("offline refinement (loop closure, per-frame scale, fusion)", seq.chain_label())
        stages = {s.name: s for s in display.build_stages(seq)}
        self.assertEqual(stages["rescale"].outputs, [seq.scaled_dir / "manifest.json"])
        self.assertEqual(stages["offline"].outputs, [seq.export_dir / "manifest.json", seq.cameras, seq.offline_keep])
        argv = stages["offline"].argv({})
        self.assertEqual(argv[:2], ["vistream_offline.py", "run"])
        self.assertEqual(argv[argv.index("--export") + 1], str(seq.scaled_dir))
        self.assertEqual(argv[argv.index("--keep") + 1], str(seq.range_dir / "keep.npy"))
        self.assertEqual(argv[argv.index("--cameras") + 1], str(seq.runtime_cameras))
        self.assertEqual(argv[argv.index("--output-dir") + 1], str(seq.export_dir))
        self.assertEqual([argv[i + 1] for i, a in enumerate(argv) if a == "--set"], ["fusion=true", "scale=true"])
        modules = display.required_modules(seq)[sys.executable]
        self.assertEqual(modules["torch"], ["offline"])
        self.assertEqual(modules["gtsam"], ["offline"])

    def test_the_steps_of_the_offline_refinement_switch_off_one_by_one(self):
        loops, state = self.states(chain={"offline": {"enabled": True, "scale": False, "fusion": False}})
        self.assertEqual(loops.export_dir.name, "fullres-corrected-offline-noscale-nofusion")
        self.assertIn("offline refinement (loop closure)", loops.chain_label())
        stage = {s.name: s for s in display.build_stages(loops)}["offline"]
        self.assertEqual(stage.outputs, [loops.export_dir / "manifest.json", loops.cameras])     # no mask without fusion
        argv = stage.argv({})
        self.assertEqual([argv[i + 1] for i, a in enumerate(argv) if a == "--set"], ["fusion=false", "scale=false"])
        self.assertNotIn("torch", display.required_modules(loops)[sys.executable])
        scaled = display.Sequence(write_sequence(self.root, chain={"offline": {"enabled": True, "fusion": False}}))
        self.assertEqual(scaled.export_dir.name, "fullres-corrected-offline-nofusion")
        self.assertIn("offline refinement (loop closure, per-frame scale)", scaled.chain_label())
        self.assertFalse(scaled.fusion)
        off = display.Sequence(write_sequence(self.root, chain={"offline": {"fusion": True}}))    # the module is off
        self.assertFalse(off.fusion)
        self.assertEqual(off.export_dir, off.scaled_dir)

    def test_the_fusion_mask_feeds_the_radius_filter_and_the_view(self):
        seq = display.Sequence(write_sequence(self.root, chain={"offline": {"enabled": True}}))
        self.assertEqual(seq.final_keep(), seq.radius_dir / "keep.npy")
        for mask in (seq.range_dir / "keep.npy", seq.offline_keep):
            mask.parent.mkdir(parents=True)
            mask.write_bytes(b"x")
        self.assertEqual(seq.final_keep(), seq.offline_keep)                  # not the range mask, which fusion narrowed
        (seq.export_dir / "manifest.json").write_text("{}")
        seq.full.mkdir(parents=True, exist_ok=True)
        (seq.full / "frames.json").write_text(json.dumps([dict(native_scale=2.0)]))
        {s.name: s for s in display.build_stages(seq)}["radius"].prepare()
        config = yaml.safe_load((seq.work / "config" / "radius.yaml").read_text())
        self.assertEqual(config["input_keep_mask"]["path"], seq.rel(seq.offline_keep))
        self.assertEqual(config["manifest"]["path"], seq.rel(seq.export_dir / "manifest.json"))
        loops = display.Sequence(write_sequence(self.root, chain={"offline": {"enabled": True, "fusion": False}}))
        self.assertEqual(loops.final_keep(), loops.range_dir / "keep.npy")    # without fusion the range mask stands

    def test_the_offline_settings_name_the_export(self):
        tuned = display.Sequence(write_sequence(self.root, chain={
            "scale": "runtime", "submap_scale": False,
            "offline": {"enabled": True, "parameters": {"min_inliers": 60, "fusion_passes": 3}}}))
        self.assertRegex(tuned.export_dir.name, r"^fullres-offline-[0-9a-f]{8}$")
        self.assertEqual(tuned.radius_dir.parent.parent, tuned.export_dir)
        other = display.Sequence(write_sequence(self.root, chain={
            "scale": "runtime", "submap_scale": False,
            "offline": {"enabled": True, "parameters": {"min_inliers": 60, "fusion_passes": 2}}}))
        self.assertNotEqual(other.export_dir, tuned.export_dir)
        argv = {s.name: s for s in display.build_stages(tuned)}["offline"].argv({})
        self.assertEqual(argv[argv.index("--export") + 1], str(tuned.full))
        self.assertIn("min_inliers=60", argv)
        self.assertIn("fusion_passes=3", argv)
        self.assertIn("gtsam", display.STAGE_MODULES["offline"])
        with self.assertRaisesRegex(ValueError, "must be a mapping"):
            display.Sequence(write_sequence(self.root, chain={"offline": {"enabled": True, "parameters": [1]}}))

    def test_other_confidence_and_range_rules_give_the_offline_refinement_another_export(self):
        plain = display.Sequence(write_sequence(self.root, chain={"offline": {"enabled": True}}))
        self.assertEqual(plain.filter_tag, display.DEFAULT_FILTER_TAG)
        indoor = display.Sequence(write_sequence(self.root, chain={
            "offline": {"enabled": True}, "range": {"minimum_spacing_m": 0.2, "spacing_multiplier": 20}}))
        self.assertEqual(indoor.export_dir.name, "fullres-corrected-offline-conf10-cap4")
        argv = {s.name: s for s in display.build_stages(indoor)}["offline"].argv({})
        self.assertEqual(argv[argv.index("--keep") + 1], str(indoor.range_dir / "keep.npy"))
        self.assertEqual(indoor.range_dir.name, "conf10-cap4")
        capped = display.Sequence(write_sequence(self.root, chain={
            "offline": {"enabled": True},
            "range": {"minimum_spacing_m": 0.2, "spacing_multiplier": 20, "maximum_distance_m": 3}}))
        self.assertEqual(capped.range_dir.name, "conf10-cap4-max3")
        self.assertEqual(capped.export_dir.name, "fullres-corrected-offline-conf10-cap4-max3")
        argv = {s.name: s for s in display.build_stages(capped)}["range"].argv({})
        self.assertEqual(argv[argv.index("--maximum-distance-m") + 1], "3")

    def test_place_recognition_needs_its_assets_and_names_the_export(self):
        chain = {"offline": {"enabled": True, "appearance": True}}
        with self.assertRaisesRegex(ValueError, "assets.salad_backbone, assets.salad_weights"):
            display.Sequence(write_sequence(self.root, chain=chain))
        with self.assertRaisesRegex(ValueError, "assets.salad_weights"):
            display.Sequence(write_sequence(self.root, assets={"salad_backbone": "a/salad_backbone"}, chain=chain))
        display.Sequence(write_sequence(self.root, chain={"offline": {"appearance": True}}))     # the module is off
        seq = display.Sequence(write_sequence(self.root, assets={key: "a/" + key for key in display.SALAD_ASSETS}, chain=chain))
        self.assertEqual(seq.export_dir.name, "fullres-corrected-offline-appearance")
        self.assertIn("offline refinement (loop closure with place recognition, per-frame scale, fusion)", seq.chain_label())
        stage = {s.name: s for s in display.build_stages(seq)}["offline"]
        argv = stage.argv({})
        for key in display.SALAD_ASSETS:
            self.assertEqual(argv[argv.index("--" + key.replace("_", "-")) + 1], str(self.root / "a" / key))
        self.assertEqual(stage.env, {})                     # execution.gpu is not set in this sequence

    def test_the_guard_uses_the_sky_mask_alone(self):
        seq, state = self.states(assets={key: "a/" + key for key in display.ASSET_KEYS})
        self.assertEqual(state["dark-guard"], "pending")
        stages = {s.name: s for s in display.build_stages(seq)}
        self.assertEqual(stages["dark-guard"].argv(state), [
            "guard_vistream_dark_frame_sky.py", "--fullres", str(seq.full), "--output-dir", str(seq.guard_dir),
            "--dark-mean", "40.0"])
        self.assertNotIn("--input-keep", stages["range"].argv(state))

    def test_the_sky_assets_alone_give_the_sky_mask_and_its_guard(self):
        _, state = self.states(assets={"sky_model": "m", "sky_helper": "h"})
        self.assertEqual(state["sky"], "pending")
        self.assertEqual(state["dark-guard"], "pending")

    def test_the_stages_follow_the_stage_order(self):
        seq = display.Sequence(write_sequence(self.root))
        self.assertEqual([s.name for s in display.build_stages(seq)], list(display.STAGE_ORDER))

    def test_a_run_with_a_capture_bag_gets_the_state_scale(self):
        capture = self.root / "in" / "capture.bag"
        capture.parent.mkdir(parents=True)
        capture.write_bytes(b"")
        seq, state = self.states()
        # Default: the estimator's Depth scale alone; the submap correction runs only with the runtime scale.
        self.assertEqual((seq.scale, seq.submap, seq.correction), ("state", False, "state"))
        self.assertEqual(state["state-scale"], "pending")
        self.assertTrue(state["submap-scale"].startswith("skipped"))
        capture.unlink()
        seq, state = self.states()
        self.assertEqual((seq.scale, seq.submap), ("runtime", True))
        self.assertTrue(state["state-scale"].startswith("skipped: runtime scale (chain.scale auto, no capture bag"))

    def test_a_run_recorded_before_the_rename_finds_its_capture_bag(self):
        legacy = self.root / "in" / "model_cloud.bag"
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes(b"")
        seq, state = self.states()
        self.assertEqual(seq.capture, legacy)
        self.assertEqual(state["state-scale"], "pending")

    def test_scale_settings_are_checked(self):
        self.assertEqual(display.Sequence(write_sequence(self.root, chain={"scale": "runtime"})).export_dir.name,
                         "fullres-corrected")
        with self.assertRaises(ValueError):
            display.Sequence(write_sequence(self.root, chain={"scale": "feature"}))
        with self.assertRaises(ValueError):
            display.Sequence(write_sequence(self.root, chain={"scale": "anchored"}))
        with self.assertRaises(ValueError):
            display.Sequence(write_sequence(self.root, chain={"submap_scale": "sometimes"}))

    def test_the_state_scale_is_an_anchored_correction_from_the_capture_bag(self):
        seq, state = self.states(chain={"scale": "state"})
        self.assertEqual((seq.scale, seq.submap, seq.correction), ("state", False, "state"))
        self.assertEqual(seq.export_dir.name, "fullres-state")
        self.assertEqual(state["state-scale"], "pending")
        self.assertTrue(state["submap-scale"].startswith("skipped"))
        stages = {s.name: s for s in display.build_stages(seq)}
        argv = stages["state-scale"].argv(state)
        self.assertEqual(argv[argv.index("--bag") + 1], str(self.root / "in/capture.bag"))
        argv = stages["rescale"].argv(state)
        self.assertEqual(argv[argv.index("--correction") + 1], str(seq.work / "state-scale/sigma.npz"))
        self.assertTrue(seq.chain_label().startswith("estimator Depth scale, no submap scale correction"))
        both = display.Sequence(write_sequence(self.root, chain={"scale": "state", "submap_scale": True}))
        self.assertEqual((both.correction, both.submap_dir.name), ("state-submap", "correction-state"))
        argv = {s.name: s for s in display.build_stages(both)}["submap-scale"].argv({})
        self.assertEqual(argv[argv.index("--base-sigma") + 1], str(both.work / "state-scale/sigma.npz"))

    def test_frames_without_a_runtime_scale_hold_the_previous_one_by_default(self):
        seq = display.Sequence(write_sequence(self.root, chain={"scale": "runtime", "submap_scale": True}))
        self.assertTrue(seq.hold_scale)
        stages = {s.name: s for s in display.build_stages(seq)}
        stages["sample"].prepare()
        config = yaml.safe_load((seq.work / "config/sampled.yaml").read_text())
        self.assertEqual(config["scale"], {"source": "runtime", "timestamp_tolerance_s": 1e-05, "hold_previous": True})
        for name in ("state-scale", "submap-scale"):
            self.assertEqual(stages[name].argv({})[-1], "--hold-previous")
        off = display.Sequence(write_sequence(self.root, chain={"scale": "runtime", "submap_scale": True,
                                                                "hold_scale": False}))
        stages = {s.name: s for s in display.build_stages(off)}
        stages["sample"].prepare()
        config = yaml.safe_load((off.work / "config/sampled.yaml").read_text())
        self.assertEqual(config["scale"], {"source": "runtime", "timestamp_tolerance_s": 1e-05})
        for name in ("state-scale", "submap-scale"):
            self.assertNotIn("--hold-previous", stages[name].argv({}))
        with self.assertRaisesRegex(ValueError, "chain.hold_scale must be true or false"):
            display.Sequence(write_sequence(self.root, chain={"hold_scale": "auto"}))

    def test_an_existing_tree_keeps_the_scale_rule_it_was_built_with(self):
        seq = display.Sequence(write_sequence(self.root))
        sampled = seq.work / "runtime" / (seq.base + ".json")
        sampled.parent.mkdir(parents=True)
        sampled.write_text(json.dumps({"geometry": {"points": 3}}))          # sampled before the hold
        self.assertFalse(seq.hold_scale)
        argv = {s.name: s for s in display.build_stages(seq)}["submap-scale"].argv({})
        self.assertNotIn("--hold-previous", argv)
        sampled.write_text(json.dumps({"geometry": {"points": 3, "scale_held_depth_frames": 0}}))
        self.assertTrue(seq.hold_scale)
        # The full-resolution export decides once it exists, also against the sequence file.
        seq.full.mkdir(parents=True)
        (seq.full / "manifest.json").write_text(json.dumps({"display_scale": {"source": "runtime"}}))
        self.assertFalse(seq.hold_scale)
        off = display.Sequence(write_sequence(self.root, chain={"hold_scale": False}))
        (seq.full / "manifest.json").write_text(json.dumps({"display_scale": {"hold_previous": True}}))
        self.assertTrue(off.hold_scale)

    def test_correction_off_skips_its_stages(self):
        _, state = self.states(chain={"submap_scale": False})
        self.assertTrue(state["submap-scale"].startswith("skipped") and state["rescale"].startswith("skipped"))

    def test_a_disabled_stage_is_skipped_even_with_old_outputs(self):
        seq = display.Sequence(write_sequence(self.root, chain={"submap_scale": False}))
        sigma = seq.work / "correction/sigma.npz"
        sigma.parent.mkdir(parents=True)
        sigma.write_bytes(b"x")
        state = display.stage_states(seq, display.build_stages(seq))
        self.assertTrue(state["submap-scale"].startswith("skipped"))

    def test_existing_output_marks_a_stage_done(self):
        seq = display.Sequence(write_sequence(self.root))
        (seq.range_dir).mkdir(parents=True)
        (seq.range_dir / "keep.npy").write_bytes(b"x")
        state = display.stage_states(seq, display.build_stages(seq))
        self.assertEqual(state["range"], "done")

    def test_filter_inputs_follow_the_stages_that_ran(self):
        seq = display.Sequence(write_sequence(self.root, assets={key: "a/" + key for key in display.ASSET_KEYS}))
        stages = {s.name: s for s in display.build_stages(seq)}
        full = {"sky-guarded": "done", "sky": "done", "radius": "done"}
        bare = {"sky": "skipped", "radius": "skipped"}
        self.assertIn(str(seq.work / "filters/sky-guarded.npy"), stages["confidence"].argv(full))
        self.assertNotIn("--pool-keep", stages["confidence"].argv(bare))
        sky_only = stages["confidence"].argv({"sky": "done"})
        self.assertIn(str(seq.full / "sky-mask/keep.npy"), sky_only)
        for state in (full, bare):
            self.assertNotIn("--input-keep", stages["range"].argv(state))

    def test_the_agreed_defaults_reach_the_commands(self):
        seq = display.Sequence(write_sequence(self.root))
        stages = {s.name: s for s in display.build_stages(seq)}
        argv = stages["confidence"].argv({})
        self.assertEqual(argv[argv.index("--percentile") + 1], "10.0")
        argv = stages["range"].argv({})
        self.assertEqual(argv[argv.index("--minimum-spacing-m") + 1], "1.5")
        self.assertEqual(argv[argv.index("--maximum-distance-m") + 1], "50.0")
        self.assertEqual((seq.chain["radius"]["enabled"], seq.chain["radius"]["min_points"]), (True, 8))

    def test_check_asks_only_for_the_modules_of_pending_stages(self):
        seq = display.Sequence(write_sequence(self.root))
        modules = display.required_modules(seq)[display.python_for(seq, "default")]
        self.assertIn("cv2", modules)  # the export stages are pending
        self.assertNotIn("onnxruntime", modules)  # the sky stage is skipped without its assets
        done = {s.name: s for s in display.build_stages(seq)}
        for name in ("sample", "recolor", "export"):
            for path in done[name].outputs:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
        modules = display.required_modules(seq)[display.python_for(seq, "default")]
        self.assertNotIn("cv2", modules)  # nothing left that reads images
        self.assertIn("numba", modules)  # the renders always need it

    def test_a_venv_interpreter_is_not_resolved_to_its_base(self):
        base = self.root / "base-python"
        base.write_text("")
        venv = self.root / "venv" / "bin" / "python"
        venv.parent.mkdir(parents=True)
        venv.symlink_to(base)
        path = write_sequence(self.root)
        raw = yaml.safe_load(path.read_text())
        raw["execution"] = {"python": "venv/bin/python", "python_overrides": {"render": str(venv)}}
        path.write_text(yaml.safe_dump(raw))
        seq = display.Sequence(path)
        self.assertEqual(display.python_for(seq, "sky"), str(venv))
        self.assertEqual(display.python_for(seq, "render"), str(venv))

    def test_an_unknown_asset_is_an_error(self):
        with self.assertRaises(ValueError):
            display.Sequence(write_sequence(self.root, assets={"typo": "x"}))

    def test_final_keep_prefers_the_last_filter_that_exists(self):
        seq = display.Sequence(write_sequence(self.root))
        self.assertEqual(seq.final_keep(), seq.radius_dir / "keep.npy")
        seq.range_dir.mkdir(parents=True)
        (seq.range_dir / "keep.npy").write_bytes(b"x")
        self.assertEqual(seq.final_keep(), seq.range_dir / "keep.npy")
        seq.radius_dir.mkdir(parents=True)
        (seq.radius_dir / "keep.npy").write_bytes(b"x")
        self.assertEqual(seq.final_keep(), seq.radius_dir / "keep.npy")

    def test_final_keep_ignores_the_masks_of_filters_that_are_off(self):
        seq = display.Sequence(write_sequence(self.root))   # default: radius on (8 points)
        self.assertEqual(seq.final_keep(), seq.radius_dir / "keep.npy")
        old = display.Sequence(write_sequence(self.root, chain={"radius": {"min_points": 16}}))
        for directory in (seq.range_dir, old.radius_dir):   # a tree made with the earlier defaults
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "keep.npy").write_bytes(b"x")
        self.assertEqual(seq.final_keep(), seq.range_dir / "keep.npy")
        seq.radius_dir.mkdir(parents=True)
        (seq.radius_dir / "keep.npy").write_bytes(b"x")
        self.assertEqual(seq.final_keep(), seq.radius_dir / "keep.npy")


class ViewTest(unittest.TestCase):
    def test_the_page_block_parses(self):
        view = display.parse_view(PAGE_BLOCK)
        self.assertEqual(view["azimuth_deg"], 61.4)
        self.assertEqual(view["limits"], [-19.251, 81.871, -8.126, 67.715])
        self.assertEqual(view["raster_px"], [4800, 3600])
        self.assertFalse(view["transparent"])

    def test_the_transparent_page_background_selects_a_transparent_render(self):
        self.assertTrue(display.parse_view(PAGE_BLOCK.replace("background: white", "background: check"))["transparent"])

    def test_bad_settings_are_rejected(self):
        for text in ("azimuth_deg: 1\n", PAGE_BLOCK.replace("[-19.251, 81.871,", "[81.871, -19.251,"), "just words"):
            with self.assertRaises(ValueError):
                display.parse_view(text)


class RenderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name).resolve()
        self.root = root
        export = root / "exp"
        export.mkdir()
        (export / "manifest.json").write_text("{}")
        (root / "keep.npy").write_bytes(b"keep")
        (root / "cams.json").write_text("{}")
        self.seq = view_of(display.Sequence(write_sequence(root)), "exp", "keep.npy", "cams.json")

    def tearDown(self):
        self._tmp.cleanup()

    def args(self, **kwargs):
        defaults = dict(name=None, point_size=2, transparent=False, colorbar=False, no_cameras=False, title=None,
                        cut=None, cut_label="section cut applied")
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def test_the_page_settings_become_the_render_settings(self):
        config, name = display.render_config(self.seq, display.parse_view(PAGE_BLOCK), self.args())
        r = config["rendering"]
        self.assertEqual((r["azimuth_deg"], r["elevation_deg"], r["width"], r["height"]), (61.4, 30.9, 4800, 3600))
        self.assertEqual(r["limits"], [-19.251, 81.871, -8.126, 67.715])
        self.assertEqual((r["point_size_px"], r["show_cameras"], r["show_colorbar"]), (2, True, False))
        self.assertNotIn("transparent_background", r)
        self.assertNotIn("clip_halfspace", r)
        self.assertEqual(name, "seq-view-az61p4-el30p9")
        self.assertEqual(config["keep_mask"]["path"], "keep.npy")
        self.assertEqual(len(config["keep_mask"]["sha256"]), 64)
        self.assertIn("azimuth 61.4, elevation 30.9, 2-pixel points", r["title"])
        self.assertIn("no sky mask", r["title"])

    def test_options_reach_the_renderer_settings(self):
        config, name = display.render_config(
            self.seq, display.parse_view(PAGE_BLOCK),
            self.args(name="cut", transparent=True, colorbar=True, cut=[-0.326, 0.946, 0.0, 21.5], point_size=3,
                      cut_label="north wall removed"))
        r = config["rendering"]
        self.assertTrue(r["transparent_background"] and r["show_colorbar"])
        self.assertEqual(r["clip_halfspace"], {"normal": [-0.326, 0.946, 0.0], "max": 21.5})
        self.assertEqual((name, r["point_size_px"]), ("seq-view-az61p4-el30p9-cut", 3))
        self.assertTrue(r["title"].endswith("3-pixel points, north wall removed"))

    def test_a_missing_input_is_reported(self):
        (self.root / "keep.npy").unlink()
        with self.assertRaises(FileNotFoundError):
            display.render_config(self.seq, display.parse_view(PAGE_BLOCK), self.args())

    def test_crop_returns_exactly_the_raster(self):
        from PIL import Image

        width, height = 40, 30
        canvas = np.zeros((height + 132 // 4, width + 64, 4), np.uint8)
        ch = canvas.shape[0]
        canvas[ch - 32 - height:ch - 32, 32:32 + width] = (10, 20, 30, 255)
        png, record = self.root / "r.png", self.root / "r.json"
        Image.fromarray(canvas, "RGBA").save(png)
        record.write_text(json.dumps({"raster_size_px": [width, height]}))
        out = display.crop_to_raster(png, record, self.root / "c.png")
        cropped = np.asarray(Image.open(out))
        self.assertEqual(cropped.shape, (height, width, 4))
        self.assertTrue((cropped == (10, 20, 30, 255)).all())


class PageTest(unittest.TestCase):
    def test_quantisation_is_within_one_step_of_the_bounds(self):
        low, high = np.array([-10.0, 0.0, 2.0]), np.array([30.0, 50.0, 12.0])
        rng = np.random.default_rng(0)
        points = low + rng.random((1000, 3)) * (high - low)
        q = display.quantise(points, low, high)
        back = low + q.astype(np.float64) / 65535 * (high - low)
        self.assertLess(np.abs(back - points).max(), (high - low).max() / 65535)
        self.assertEqual(q.dtype, np.dtype("<u2"))

    def test_page_data_follow_the_final_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            export = root / "exp"
            export.mkdir()
            rng = np.random.default_rng(1)
            xyz = (rng.random((5000, 3)) * 10).astype(np.float32)
            rgb = rng.integers(0, 255, (5000, 3), dtype=np.uint8)
            keep = rng.random(5000) < 0.4
            np.save(export / "xyz.npy", xyz)
            np.save(export / "rgb.npy", rgb)
            np.save(root / "keep.npy", keep)
            (export / "manifest.json").write_text(json.dumps({
                "arrays": {"xyz": {"path": "xyz.npy"}, "rgb": {"path": "rgb.npy"}},
                "bounds_xyz": [xyz.min(0).tolist(), xyz.max(0).tolist()]}))
            record = {
                "time_cmap": "turbo", "timestamps_camera": [0.0, 1.0], "time_color_origin_camera_s": 0.0,
                "time_color_duration_s": 1.0}
            (root / "cams.json").write_text(json.dumps(record))
            seq = view_of(display.Sequence(write_sequence(root)), "exp", "keep.npy", "cams.json")
            import preview_vistream_pointcloud as preview

            original = preview.reconstruct_cameras
            preview.reconstruct_cameras = lambda rec: (
                {"segments": np.zeros((4, 2, 3)), "colors": np.zeros((4, 3)), "camera_time_range": (0.0, 5.0)}, None, None)
            try:
                page = display.build_page(seq, samples=800)
            finally:
                preview.reconstruct_cameras = original
            meta = json.loads((page / "data/meta.json").read_text())
            self.assertEqual(meta["kept_points"], int(keep.sum()))
            self.assertAlmostEqual(meta["sample_points"], 800, delta=120)
            self.assertEqual(sum(c["points"] for c in meta["chunks"]), meta["sample_points"])
            self.assertTrue((page / "index.html").exists())
            self.assertNotIn("pick", meta)
            self.assertEqual(meta["scene_line"], "Seq, runtime scale, submap scale correction, no sky mask")
            first = (page / "data/cloud-0.txt").read_bytes()
            self.assertEqual(len(first) % 4, 0)


if __name__ == "__main__":
    unittest.main()
