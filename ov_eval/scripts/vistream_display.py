#!/usr/bin/env python3
"""One entry point for the VIStream display flow of a finished run.

Stage 1 builds the display cloud from a run file: sampled cache, official RGB, full-resolution export, optional sky
mask with its dark-frame guard, confidence and range rules, the estimator's per-frame Depth scale and the submap
scale correction as per-frame corrections, and the radius filter. Stage 2 builds a browser page for choosing
views and renders the chosen view. Everything one sequence needs is in one YAML file (see
display_assets/sequence.example.yaml); relative paths in it resolve against its directory, so the file moves between
machines with only its paths edited.

  vistream_display.py check   SEQUENCE.yaml          inputs, optional assets and Python modules
  vistream_display.py status  SEQUENCE.yaml          which cloud stages are done, pending or skipped
  vistream_display.py cloud   SEQUENCE.yaml          stage 1; resumes, stages with an existing output are skipped
  vistream_display.py page    SEQUENCE.yaml          browser data for the view page
  vistream_display.py serve   SEQUENCE.yaml          serve the page on localhost
  vistream_display.py render  SEQUENCE.yaml --view SETTINGS.txt   render the settings the page prints
  vistream_display.py all     SEQUENCE.yaml          cloud, then page

Stages that need an asset the sequence does not name (the HorizonStream sky model) are skipped and the skip is recorded in display-run.json and named in render titles.

Depth scale: chain.scale auto takes the estimator's own per-frame Depth scale from the run's capture bag when the
bag exists, and keeps the runtime scale otherwise; the submap scale correction runs only with the runtime scale
(chain.submap_scale auto).
The radius filter keeps a point with at least 8 points within its radius (HorizonStream: 16).
A Depth frame that the estimator left without a scale joins the cloud with the runtime scale of the newest earlier
frame that has one (chain.hold_scale, vistream_pose_scale.hold_previous_scale). A tree whose sampled cache or
full-resolution export exists keeps the rule it was built with; delete the tree's runtime and fullres directories to
rebuild it with another setting.
chain.offline (off by default) is the offline refinement of the run's map, after the scale corrections
(vistream_offline.py). It starts from what the run estimated and has three steps: loop closure on the Depth frames'
poses, one scale correction per Depth frame from the agreement of overlapping frames (chain.offline.scale), and
multi-view fusion of every pixel's depth (chain.offline.fusion). The later filters, the page and the renders then use
the refined export. chain.offline.appearance also looks for revisits by place recognition (SALAD descriptors,
assets.salad_*), which finds them where the odometry has drifted out of the pose gate, as on long driving sequences.
"""

from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import http.server
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence as Seq, Tuple

import numpy as np
import yaml

from vistream_names import CAPTURE_BAG, run_file

SCRIPT_DIR = Path(__file__).resolve().parent
ASSETS = SCRIPT_DIR / "display_assets"

SCALES = ("auto", "runtime", "state")
SCALE_LABELS = {"state": "estimator Depth scale", "runtime": "runtime scale"}
DEFAULT_CHAIN = {
    "scale": "auto",
    "submap_scale": "auto",
    # A Depth frame without a runtime scale holds the newest earlier frame's instead of being left out.
    "hold_scale": True,
    "sky": {"threshold": 0.99, "boundary_buffer": 2, "workers": 4},
    "dark_guard": {"dark_mean": 40.0},
    "confidence": {"percentile": 10.0},
    "range": {"minimum_spacing_m": 1.5, "spacing_multiplier": 20.0, "maximum_distance_m": 50.0},
    "radius": {"enabled": True, "radius_model": 0.1, "min_points": 8, "workers": 6},
    # Offline refinement of the run's map (vistream_offline.py): loop closure, then scale, one correction per Depth
    # frame from the agreement of overlapping frames, then fusion of every pixel's depth over the frames that see it.
    # appearance adds loop candidates from place recognition (assets.salad_*); parameters overrides the tool's
    # defaults by name.
    "offline": {"enabled": False, "appearance": False, "scale": True, "fusion": True, "parameters": {}},
}
DEFAULT_FILTER_TAG = "conf10-cap30"    # filter_tag of the default confidence and range rules
MODEL_RADIUS = (0.1, 16)   # HorizonStream's radius rule; other values are named in the radius directory
DEFAULT_EXECUTION = {"python": None, "python_overrides": {}, "gpu": None, "nice": 15, "min_available_gib": 8.0}
DEFAULT_PAGE = {"sample_points": 3_000_000, "points_per_file": 400_000, "seed": 20261024, "pick": None, "walls": None}
ASSET_KEYS = ("sky_model", "sky_helper", "radius_source", "salad_backbone", "salad_weights")
SALAD_ASSETS = ("salad_backbone", "salad_weights")   # place recognition of chain.offline.appearance
STAGE_ORDER = (
    "sample", "recolor", "export", "rgb-grid", "sky", "dark-guard", "sky-guarded",
    "confidence", "range", "state-scale", "submap-scale", "rescale", "offline", "radius",
)
STAGE_MODULES = {  # Python modules each stage imports, for the check command
    "sample": ("numpy", "yaml", "h5py", "matplotlib"),
    "recolor": ("numpy", "cv2"),
    "export": ("numpy", "yaml", "h5py", "cv2"),
    "rgb-grid": ("numpy", "cv2"),
    "sky": ("numpy", "scipy", "onnxruntime"),
    "dark-guard": ("numpy",),
    "sky-guarded": ("numpy",),
    "confidence": ("numpy",),
    "range": ("numpy",),
    "state-scale": ("numpy", "h5py", "rosbag"),
    "submap-scale": ("numpy", "h5py"),
    "rescale": ("numpy",),
    "offline": ("numpy", "scipy", "cv2", "gtsam"),    # and torch for its scale, fusion and place recognition
    "radius": ("numpy", "scipy", "yaml"),
    "page": ("numpy", "yaml", "matplotlib"),
    "render": ("numpy", "yaml", "numba", "matplotlib", "PIL"),
}


def range_cap(r: dict) -> float:
    """Distance cap of the range rule in metres for a batch whose spacing is at most minimum_spacing_m."""
    return min(r["spacing_multiplier"] * r["minimum_spacing_m"], r["maximum_distance_m"])


def range_tag(r: dict) -> str:
    """cap30 for the default rule; cap4-max3 when maximum_distance_m binds, so that rules with the same cap but
    another spacing rule never share a directory."""
    spacing_cap = r["spacing_multiplier"] * r["minimum_spacing_m"]
    tag = "cap" + number(spacing_cap)
    return tag + "-max" + number(r["maximum_distance_m"]) if r["maximum_distance_m"] < spacing_cap else tag


def merged(defaults: dict, overrides: Optional[dict]) -> dict:
    result = {key: (dict(value) if isinstance(value, dict) else value) for key, value in defaults.items()}
    for key, value in (overrides or {}).items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = merged(result[key], value)
        else:
            result[key] = value
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def number(value: float) -> str:
    return "{:g}".format(value)


class Sequence:
    """One sequence's configuration: inputs, optional assets, chain parameters and every output path."""

    def __init__(self, path: Path):
        self.path = Path(path).expanduser().resolve()
        self.root = self.path.parent
        raw = yaml.safe_load(self.path.read_text())
        if not isinstance(raw, dict) or "name" not in raw or "inputs" not in raw:
            raise ValueError("sequence YAML needs at least name and inputs")
        self.name = str(raw["name"])
        self.title = str(raw.get("title", self.name))
        self.base = str(raw.get("runtime_basename", self.name))
        self.work = self.resolve(raw.get("work_dir", "display"))
        self.inputs = raw["inputs"]
        for key in ("run", "poses", "pose_provenance", "calibration", "estimator_config", "images_zip"):
            if not self.inputs.get(key):
                raise ValueError("inputs.{} is required".format(key))
        self.assets = {key: (raw.get("assets") or {}).get(key) for key in ASSET_KEYS}
        unknown = set(raw.get("assets") or {}) - set(ASSET_KEYS)
        if unknown:
            raise ValueError("unknown assets: " + ", ".join(sorted(unknown)))
        self.chain = merged(DEFAULT_CHAIN, raw.get("chain"))
        if self.chain["scale"] not in SCALES:
            raise ValueError("chain.scale must be one of: " + ", ".join(SCALES))
        if self.chain["submap_scale"] not in (True, False, "auto"):
            raise ValueError("chain.submap_scale must be true, false or auto")
        if not isinstance(self.chain["hold_scale"], bool):
            raise ValueError("chain.hold_scale must be true or false")
        offline = self.chain["offline"]
        if not isinstance(offline["parameters"], dict):
            raise ValueError("chain.offline.parameters must be a mapping")
        if offline["enabled"] and offline["appearance"]:
            missing = [key for key in SALAD_ASSETS if not self.assets[key]]
            if missing:
                raise ValueError("chain.offline.appearance needs assets." + ", assets.".join(missing))
        self.execution = merged(DEFAULT_EXECUTION, raw.get("execution"))
        self.page = merged(DEFAULT_PAGE, raw.get("page"))

    # ---- paths -------------------------------------------------------------------------------------------------
    def resolve(self, value) -> Path:
        path = Path(str(value)).expanduser()
        return (path if path.is_absolute() else self.root / path).resolve()

    def rel(self, path: Path) -> str:
        """Path as written into generated configs: relative to the sequence file's directory."""
        return os.path.relpath(str(path), str(self.root))

    def input(self, key: str) -> Path:
        return self.resolve(self.inputs[key])

    def asset(self, key: str) -> Optional[Path]:
        value = self.assets.get(key)
        return self.resolve(value) if value else None

    @property
    def full(self) -> Path:
        return self.work / "fullres"

    @property
    def capture(self) -> Path:
        """Capture bag of the run: it holds the estimator's Depth scale records, which packaging does not copy into the
        run file."""
        return self.input("capture_bag") if self.inputs.get("capture_bag") else run_file(self.input("run").parent, CAPTURE_BAG)

    @property
    def hold_scale(self) -> bool:
        """Whether a Depth frame without a runtime scale holds the newest earlier frame's. A tree that already has
        its full-resolution export or its sampled cache keeps the rule recorded there; otherwise chain.hold_scale."""
        for path, recorded in (
                (self.full / "manifest.json", lambda m: bool(m["display_scale"].get("hold_previous", False))),
                (self.work / "runtime" / (self.base + ".json"), lambda m: "scale_held_depth_frames" in m["geometry"])):
            try:
                return recorded(json.loads(path.read_text()))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return self.chain["hold_scale"]

    @functools.cached_property
    def scale(self) -> str:
        """Depth scale of the cloud: state (the estimator's own per-frame Depth scale) or runtime. auto selects state
        when the run has a capture bag."""
        if self.chain["scale"] != "auto":
            return self.chain["scale"]
        return "state" if self.capture.is_file() else "runtime"

    @property
    def submap(self) -> bool:
        """Whether the submap scale correction runs; auto: only with the runtime scale, since stacking it on a
        per-frame Depth scale can make walls worse."""
        value = self.chain["submap_scale"]
        return self.scale == "runtime" if value == "auto" else bool(value)

    @property
    def anchored(self) -> bool:
        """Whether the cloud's scale is a per-frame correction of the runtime scale (the estimator's Depth scale)."""
        return self.scale == "state"

    @property
    def correction(self) -> str:
        """Per-frame corrections applied after the range rule: '', 'submap', '<scale>' or '<scale>-submap'."""
        return "-".join(([self.scale] if self.anchored else []) + (["submap"] if self.submap else []))

    @property
    def scaled_dir(self) -> Path:
        """Export with the per-frame scale corrections: the corrected one when a correction is on."""
        if not self.correction:
            return self.full
        return self.work / ("fullres-corrected" if self.correction == "submap" else "fullres-" + self.correction)

    @functools.cached_property
    def offline_tag(self) -> str:
        """'' without the offline refinement, else -offline, then -appearance, -noscale and -nofusion as set, the
        confidence and range rules when they are not the defaults (the refinement works on the points they keep,
        and its mask starts from theirs), and a digest of chain.offline.parameters when they are set, so that an
        export of other settings is never reused."""
        o = self.chain["offline"]
        if not o["enabled"]:
            return ""
        tag = ("-offline" + ("-appearance" if o["appearance"] else "") + ("" if o["scale"] else "-noscale")
               + ("" if o["fusion"] else "-nofusion"))
        if self.filter_tag != DEFAULT_FILTER_TAG:
            tag += "-" + self.filter_tag
        if o["parameters"]:
            tag += "-" + hashlib.sha256(json.dumps(o["parameters"], sort_keys=True).encode()).hexdigest()[:8]
        return tag

    @property
    def fusion(self) -> bool:
        """Whether the offline refinement fuses the frames, which drops pixels."""
        return bool(self.chain["offline"]["enabled"] and self.chain["offline"]["fusion"])

    @property
    def export_dir(self) -> Path:
        """Export the later filters and the renders read: the refined one when the offline refinement is on, else
        the scaled one."""
        return self.work / (self.scaled_dir.name + self.offline_tag) if self.offline_tag else self.scaled_dir

    @property
    def offline_keep(self) -> Path:
        """Mask of the offline refinement: the range mask without the pixels fusion drops."""
        return self.export_dir / "offline" / "keep.npy"

    @property
    def submap_dir(self) -> Path:
        return self.work / ("correction-" + self.scale if self.anchored else "correction")

    @property
    def runtime_cameras(self) -> Path:
        return self.work / "runtime" / (self.base + ".cameras.json")

    @property
    def cameras(self) -> Path:
        """Camera record of the page and the renders: moved with the cloud when the offline refinement is on."""
        return self.export_dir / "offline" / "cameras.json" if self.offline_tag else self.runtime_cameras

    @property
    def guard_dir(self) -> Path:
        return self.full / "sky-guard-dark{}".format(number(self.chain["dark_guard"]["dark_mean"]))

    @property
    def filter_tag(self) -> str:
        r, c = self.chain["range"], self.chain["confidence"]
        return "conf{}-{}".format(number(c["percentile"]), range_tag(r))

    @property
    def confidence_dir(self) -> Path:
        return self.work / "filters" / "confidence{}".format(number(self.chain["confidence"]["percentile"]))

    @property
    def range_dir(self) -> Path:
        return self.work / "filters" / self.filter_tag

    @property
    def radius_tag(self) -> str:
        """'' for HorizonStream's radius rule, else its radius and point count (a mask of another rule is never
        reused)."""
        r = self.chain["radius"]
        if (float(r["radius_model"]), int(r["min_points"])) == MODEL_RADIUS:
            return ""
        return "-r{}-p{}".format(number(r["radius_model"]), r["min_points"])

    @property
    def radius_dir(self) -> Path:
        return self.export_dir / "hs-radius" / (self.filter_tag + self.radius_tag)

    def final_keep(self) -> Path:
        """The last display mask that exists among the enabled filters: radius, else the offline refinement's
        (with fusion), else the range rule (a mask left by a filter that is now off is not used)."""
        filters = [(self.chain["radius"]["enabled"], self.radius_dir / "keep.npy"), (self.fusion, self.offline_keep),
                   (True, self.range_dir / "keep.npy")]
        for _, mask in [f for f in filters if f[0]]:
            if mask.exists():
                return mask
        return next(mask for enabled, mask in filters if enabled)

    def view(self) -> Tuple[Path, Path, Path]:
        """Export directory, keep mask and camera record that the page and the renders read."""
        return self.export_dir, self.final_keep(), self.cameras

    # ---- labels ------------------------------------------------------------------------------------------------
    def chain_label(self) -> str:
        """What the cloud was filtered with, from the outputs that exist."""
        parts = [SCALE_LABELS[self.scale],
                 "submap scale correction" if self.submap else "no submap scale correction"]
        if self.offline_tag:
            o = self.chain["offline"]
            parts.append("offline refinement (loop closure{}{}{})".format(
                " with place recognition" if o["appearance"] else "", ", per-frame scale" if o["scale"] else "",
                ", fusion" if o["fusion"] else ""))
        if not (self.full / "sky-mask" / "keep.npy").exists():
            parts.append("no sky mask")
        return ", ".join(parts)


# ---- stages ----------------------------------------------------------------------------------------------------
@dataclass
class Stage:
    name: str
    description: str
    outputs: List[Path]
    argv: Optional[Callable[[Dict[str, str]], List[str]]] = None
    prepare: Optional[Callable[[], None]] = None
    inprocess: Optional[Callable[[], None]] = None
    requires_assets: Tuple[str, ...] = ()
    requires_stages: Tuple[str, ...] = ()
    enabled: bool = True
    disabled_reason: str = "disabled in the sequence file"
    python_key: str = ""  # key into execution.python_overrides; empty = the stage name
    env: Dict[str, str] = field(default_factory=dict)


def runtime_eligible_frames(poses_path: Path, run_path: Path, tolerance: float,
                            hold_previous: bool = False) -> Tuple[int, List[int]]:
    """Depth frames the full-resolution export will place, and the depth grid, as the exporter checks them."""
    import h5py

    sys.path.insert(0, str(SCRIPT_DIR))
    import visualize_vistream_pointcloud as native
    from vistream_pose_scale import runtime_frame_scales

    poses = np.load(poses_path)
    with h5py.File(run_path, "r") as h5:
        rec = h5["reconstruction"]
        times = rec["timestamp_camera"][:]
        scales, _ = runtime_frame_scales(h5, hold_previous)
        accepted = rec["accepted"][:].astype(bool) if "accepted" in rec else np.ones(len(times), bool)
        _, matched = native.nearest_indices(poses["timestamps_camera"], times, tolerance)
        grid = list(rec["depth_model"].shape[1:])
        return int(np.count_nonzero(matched & accepted & np.isfinite(scales))), grid



def write_config(seq: Sequence, name: str, config: dict, header: str) -> Path:
    path = seq.work / "config" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# {}\n".format(header) + yaml.safe_dump(config, sort_keys=False, width=1000))
    return path


def build_stages(seq: Sequence) -> List[Stage]:
    W, F, E, C = seq.work, seq.full, seq.export_dir, seq.scaled_dir
    run, poses, prov = seq.input("run"), seq.input("poses"), seq.input("pose_provenance")
    calib, estimator, zip_path = seq.input("calibration"), seq.input("estimator_config"), seq.input("images_zip")
    chain = seq.chain
    manifest_json = W / "runtime" / (seq.base + ".json")
    override = W / "runtime-official-rgb" / "rgb-override.json"
    sky_dir = F / "sky-mask"
    sky_keep = sky_dir / "keep.npy"
    guard_keep = seq.guard_dir / "keep-with-guarded-sky.npy"
    guarded = W / "filters" / "sky-guarded.npy"
    confidence_keep = seq.confidence_dir / "keep.npy"
    range_keep = seq.range_dir / "keep.npy"
    state_sigma = W / "state-scale" / "sigma.npz"
    capture = seq.capture
    sigma = seq.submap_dir / "sigma.npz"
    correction_sigma = sigma if seq.submap else state_sigma
    hold = seq.hold_scale
    runtime_scale = {"source": "runtime", "timestamp_tolerance_s": 1.0e-05, **({"hold_previous": True} if hold else {})}
    hold_argv = ["--hold-previous"] if hold else []

    def sample_config() -> None:
        config = {
            "schema_version": 1,
            "inputs": {"run": seq.rel(run), "poses": seq.rel(poses), "pose_provenance": seq.rel(prov)},
            "scale": dict(runtime_scale),
            "sampling": {"frame_stride": 1, "pixel_stride": 4, "confidence_min": 0.5, "depth_min_model": 1.0e-08,
                         "depth_max_m": 60.0, "max_points": 5000000, "voxel_size_m": 0.03, "seed": 0},
            "rendering": {
                "camera_style": "frustum", "camera_stride": 10, "camera_size_m": 2.0, "camera_color": "#d62728",
                "camera_color_source": "time", "camera_time_cmap": "turbo", "camera_linewidth": 0.65,
                "camera_alpha": 0.95, "color_source": "time", "time_cmap": "turbo", "figsize_inches": [8, 6],
                "dpi": 200, "font_family": "DejaVu Sans", "point_size": 0.3, "elevation_deg": 30,
                "azimuth_deg": -60, "show_axes": False, "show_trajectory": False,
                "title": "{}: runtime scale".format(seq.title), "basename": seq.base,
            },
        }
        write_config(seq, "sampled.yaml", config, "Time-coloured sampled source cache of {}.".format(seq.title))

    def export_config() -> None:
        frames, grid = runtime_eligible_frames(poses, run, 1.0e-05, hold)
        sha = {}
        if seq.inputs.get("images_zip_sha256"):
            sha["images_zip"] = str(seq.inputs["images_zip_sha256"])
        config = {
            "schema_version": 1,
            "inputs": {
                "run": seq.rel(run), "poses": seq.rel(poses),
                "pose_provenance": seq.rel(prov), "images.calibration": seq.rel(calib),
                "images.estimator_config": seq.rel(estimator), "images_zip": seq.rel(zip_path),
            },
            "input_sha256": sha,
            "scale": dict(runtime_scale),
            "sampling": {"frame_stride": 1, "pixel_stride": 1, "confidence_min": 0.5, "depth_min_model": 1.0e-08,
                         "depth_max_m": 60.0, "max_points": None, "voxel_size_m": 0.0},
            "display": {"scale_mode": "per_frame", "color_source": "official_oxford_white_balanced_rgb",
                        "confidence_percentile_filter": None, "radius_filter": False},
            "expected": {"eligible_depth_frames": frames, "depth_grid": grid},
            "output_dir": seq.rel(F),
        }
        write_config(seq, "fullres-pointcloud.yaml", config,
                     "All eligible pixels and Depth frames of {}, per-frame runtime scale, official RGB.".format(seq.title))

    def radius_config() -> None:
        r = chain["radius"]
        frames = json.loads((F / "frames.json").read_text())
        median = float(np.median([f["native_scale"] for f in frames]))
        manifest = E / "manifest.json"
        keep_in = seq.offline_keep if seq.fusion else range_keep
        config = {
            "schema_version": 1,
            "manifest": {"path": seq.rel(manifest), "sha256": sha256_file(manifest)},
            "input_keep_mask": {"path": seq.rel(keep_in), "sha256": sha256_file(keep_in)},
            "output_dir": seq.rel(seq.radius_dir),
            "radius_m": r["radius_model"] * median,
            "radius_basis": "HorizonStream radius {} model units times the median runtime display scale {} of the "
                            "{} exported frames; confidence {} %, range cap {} m, {}".format(
                                number(r["radius_model"]), median, len(frames), number(chain["confidence"]["percentile"]),
                                number(range_cap(chain["range"])),
                                seq.chain_label()),
            "min_points": r["min_points"], "enabled": True, "chunk_points": 250000, "workers": r["workers"],
            "algorithm": "kth_exact_boundary",
        }
        source = seq.asset("radius_source")
        if source is not None:
            config["upstream_source"] = {"path": seq.rel(source), "sha256": sha256_file(source)}
        write_config(seq, "radius.yaml", config, "Global radius rule after the earlier display masks.")

    def sky_guarded_mask() -> None:
        sky = np.array(np.load(sky_keep, mmap_mode="r"))
        guard = {f["frame_index"]: f["sky_exempt"] for f in json.loads((seq.guard_dir / "frames.json").read_text())}
        for frame in json.loads((F / "frames.json").read_text()):
            if guard[frame["frame_index"]]:
                sky[frame["start"]:frame["start"] + frame["count"]] = True
        stored = np.load(guard_keep, mmap_mode="r")
        assert np.array_equal(sky, stored), "guarded sky does not reproduce the guard stage"
        guarded.parent.mkdir(parents=True, exist_ok=True)
        np.save(guarded, sky)

    def pool(state: Dict[str, str]) -> List[str]:
        if state.get("sky-guarded") in ("done", "planned"):
            return ["--pool-keep", str(guarded)]
        if state.get("sky") in ("done", "planned"):
            return ["--pool-keep", str(sky_keep)]
        return []

    def confidence_argv(state: Dict[str, str]) -> List[str]:
        return ["filter_vistream_confidence.py", "--export", str(F), "--output-dir", str(seq.confidence_dir)] + pool(
            state) + ["--percentile", str(chain["confidence"]["percentile"])]

    def range_argv(state: Dict[str, str]) -> List[str]:
        r = chain["range"]
        return ["filter_vistream_range.py", "--export", str(F), "--output-dir", str(seq.range_dir),
                "--pool-keep", str(confidence_keep), "--minimum-spacing-m", str(r["minimum_spacing_m"]),
                "--spacing-multiplier", str(r["spacing_multiplier"]), "--maximum-distance-m", str(r["maximum_distance_m"])]

    c_sky, c_offline = chain["sky"], chain["offline"]

    def offline_argv(state: Dict[str, str]) -> List[str]:
        argv = ["vistream_offline.py", "run", "--export", str(C), "--rgb-grid", str(sky_dir / "rgb-grid.npy"),
                "--keep", str(range_keep), "--cameras", str(seq.runtime_cameras), "--output-dir", str(E)]
        if c_offline["appearance"]:
            for key in SALAD_ASSETS:
                argv += ["--" + key.replace("_", "-"), str(seq.asset(key))]
        settings = dict(c_offline["parameters"], scale=bool(c_offline["scale"]), fusion=bool(c_offline["fusion"]))
        for key in sorted(settings):
            argv += ["--set", "{}={}".format(key, json.dumps(settings[key]))]
        return argv

    gpu_env = {"CUDA_VISIBLE_DEVICES": str(seq.execution["gpu"])} if seq.execution["gpu"] is not None else {}
    sky_assets = ("sky_model", "sky_helper")
    return [
        Stage("sample", "time-coloured sampled cache and camera record", [manifest_json, seq.runtime_cameras],
              lambda s: ["visualize_vistream_pointcloud.py", "--config", str(seq.work / "config" / "sampled.yaml"),
                         "--output-dir", str(W / "runtime"), "--base-dir", str(seq.root)], prepare=sample_config),
        Stage("recolor", "official RGB bound to the cache", [override],
              lambda s: ["recolor_vistream_pointcloud.py", "--manifest", str(manifest_json), "--images-zip", str(zip_path),
                         "--output-dir", str(W / "runtime-official-rgb"), "--calibration", str(calib),
                         "--estimator-config", str(estimator)]),
        Stage("export", "full-resolution cloud, every pixel of every frame", [F / "manifest.json"],
              lambda s: ["export_vistream_fullres_cloud.py", "--config", str(seq.work / "config" / "fullres-pointcloud.yaml"),
                         "--base-dir", str(seq.root)], prepare=export_config),
        Stage("rgb-grid", "image grid the sky model reads", [sky_dir / "rgb-grid.npy"],
              lambda s: ["prepare_vistream_fullres_rgb_grid.py", "--manifest", str(F / "manifest.json"),
                         "--output-dir", str(sky_dir)], requires_assets=() if c_offline["enabled"] else sky_assets),
        Stage("sky", "conservative sky mask (HorizonStream sky model)", [sky_keep],
              lambda s: ["mask_vistream_fullres_sky.py", "--manifest", str(F / "manifest.json"),
                         "--rgb-grid", str(sky_dir / "rgb-grid.npy"), "--preprocessing", str(sky_dir / "preprocessing.json"),
                         "--model", str(seq.asset("sky_model")), "--sky-helper", str(seq.asset("sky_helper")),
                         "--output-dir", str(sky_dir), "--threshold", str(c_sky["threshold"]),
                         "--boundary-buffer", str(c_sky["boundary_buffer"]), "--workers", str(c_sky["workers"])],
              requires_assets=sky_assets, env=gpu_env),
        Stage("dark-guard", "keep the sky mask out of dark frames", [guard_keep],
              lambda s: ["guard_vistream_dark_frame_sky.py", "--fullres", str(F), "--output-dir", str(seq.guard_dir),
                         "--dark-mean", str(chain["dark_guard"]["dark_mean"])],
              requires_stages=("sky",)),
        Stage("sky-guarded", "guarded sky mask alone", [guarded], inprocess=sky_guarded_mask, requires_stages=("dark-guard",)),
        Stage("confidence", "ScaRF confidence percentile", [confidence_keep], confidence_argv),
        Stage("range", "ScaRF range rule", [range_keep], range_argv),
        Stage("state-scale", "the estimator's own per-frame Depth scale", [state_sigma],
              lambda s: ["vistream_depth_scale.py", "--run", str(run), "--bag", str(capture),
                         "--output-dir", str(state_sigma.parent)] + hold_argv,
              enabled=seq.scale == "state",
              disabled_reason="{} (chain.scale {}{})".format(
                  SCALE_LABELS[seq.scale], chain["scale"],
                  ", no capture bag" if chain["scale"] == "auto" else "")),
        Stage("submap-scale", "submap scale optimisation", [sigma],
              lambda s: ["vistream_submap_scale.py", "--run", str(run), "--output-dir", str(seq.submap_dir)]
              + (["--base-sigma", str(state_sigma)] if seq.anchored else []) + hold_argv,
              enabled=seq.submap, disabled_reason="estimator Depth scale (chain.submap_scale auto)"
              if chain["submap_scale"] == "auto" else "disabled in the sequence file"),
        Stage("rescale", "export with the per-frame scale corrections applied", [C / "manifest.json"],
              lambda s: ["rescale_vistream_fullres.py", "--export", str(F), "--correction", str(correction_sigma),
                         "--output-dir", str(C)], enabled=bool(seq.correction), disabled_reason="no per-frame correction"),
        Stage("offline", "offline refinement: loops, scale, fusion",
              [E / "manifest.json", seq.cameras] + ([seq.offline_keep] if seq.fusion else []), offline_argv,
              requires_stages=("rgb-grid",), enabled=bool(c_offline["enabled"]),
              disabled_reason="disabled in the sequence file (chain.offline.enabled)", env=gpu_env),
        Stage("radius", "HorizonStream global radius rule", [seq.radius_dir / "keep.npy"],
              lambda s: ["filter_vistream_radius.py", "--config", str(seq.work / "config" / "radius.yaml"),
                         "--base-dir", str(seq.root)], prepare=radius_config, enabled=bool(chain["radius"]["enabled"])),
    ]


def skip_reason(seq: Sequence, stage: Stage, state: Dict[str, str]) -> Optional[str]:
    if not stage.enabled:
        return stage.disabled_reason
    for key in stage.requires_assets:
        if seq.asset(key) is None:
            return "assets.{} is not set".format(key)
    for name in stage.requires_stages:
        if state.get(name) not in ("done", "planned", "pending"):  # pending: it will run before this one
            return "needs the {} stage".format(name)
    return None


def stage_states(seq: Sequence, stages: List[Stage]) -> Dict[str, str]:
    """done / pending / skipped for every stage, from the outputs that exist."""
    state: Dict[str, str] = {}
    for stage in stages:
        if stage.enabled and all(path.exists() for path in stage.outputs):
            state[stage.name] = "done"
            continue
        reason = skip_reason(seq, stage, state)
        state[stage.name] = "skipped: " + reason if reason else "pending"
    return state


# ---- execution -------------------------------------------------------------------------------------------------
def mem_available_gib() -> Optional[float]:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return None


def python_for(seq: Sequence, key: str) -> str:
    overrides = seq.execution["python_overrides"] or {}
    value = overrides.get(key) or seq.execution["python"] or sys.executable
    if os.sep not in str(value):
        return str(value)
    path = Path(str(value)).expanduser()   # not resolved: a venv's python is a symlink to its base interpreter
    return str(path if path.is_absolute() else seq.root / path)


def describe_python(python: str) -> Dict[str, str]:
    """Version of an interpreter and of the numerical packages the stages use, for display-run.json."""
    code = ("import sys\nout = {'python': sys.version.split()[0]}\n"
            "for name in ('numpy', 'scipy', 'h5py', 'cv2', 'numba', 'yaml'):\n"
            "    try:\n        out[name] = __import__(name).__version__\n    except Exception:\n        pass\n"
            "import json; print(json.dumps(out))")
    try:
        done = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=120)
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return {"python": "unavailable"}


def run_logged(argv: List[str], env: Dict[str, str], log: Path, nice: int, min_available_gib: float) -> int:
    """Run a command with output in a log, stopping it when available memory falls below the floor."""
    log.parent.mkdir(parents=True, exist_ok=True)
    command = (["nice", "-n", str(nice)] if nice else []) + argv
    with open(log, "w") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=str(SCRIPT_DIR), env=env,
                                   start_new_session=True)
        while True:
            try:
                return process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                available = mem_available_gib()
                if min_available_gib and available is not None and available < min_available_gib:
                    print("memory watchdog: {:.1f} GiB available, stopping".format(available), flush=True)
                    os.killpg(process.pid, signal.SIGTERM)
                    time.sleep(5)
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                    return 99


def run_cloud(seq: Sequence, only: Seq[str], until: Optional[str], print_only: bool) -> int:
    stages = build_stages(seq)
    names = [s.name for s in stages]
    for name in list(only) + ([until] if until else []):
        if name not in names:
            raise ValueError("unknown stage {!r}; stages: {}".format(name, ", ".join(names)))
    state: Dict[str, str] = {}
    record = {"sequence": str(seq.path), "sequence_sha256": sha256_file(seq.path), "chain_label": seq.chain_label(),
              "tool_sha256": sha256_file(Path(__file__)), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "environments": {}, "stages": {}}
    for stage in stages:
        entry: Dict[str, object] = {}
        record["stages"][stage.name] = entry
        selected = (not only or stage.name in only) and not (until and names.index(stage.name) > names.index(until))
        if stage.enabled and all(path.exists() for path in stage.outputs):
            state[stage.name] = "done"
            entry["status"] = "existing"
            continue
        reason = skip_reason(seq, stage, state)
        if reason:
            state[stage.name] = "skipped: " + reason
            entry.update(status="skipped", reason=reason)
            print("[skip] {:<12} {}".format(stage.name, reason), flush=True)
            continue
        if not selected:
            state[stage.name] = "not selected"
            entry["status"] = "not selected"
            continue
        argv = None if stage.argv is None else stage.argv(state)
        python = python_for(seq, stage.python_key or stage.name)
        if python not in record["environments"]:
            record["environments"][python] = describe_python(python)
        if print_only:
            state[stage.name] = "planned"
            shown = "(in process)" if argv is None else " ".join([python] + argv)
            print("[plan] {:<12} {}".format(stage.name, shown), flush=True)
            continue
        print("[{}] START {}  {}".format(time.strftime("%H:%M:%S"), stage.name, stage.description), flush=True)
        started = time.monotonic()
        if stage.prepare is not None:
            stage.prepare()
        if argv is None:
            stage.inprocess()
            code = 0
        else:
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", **stage.env)
            log = seq.work / "logs" / (stage.name + ".log")
            code = run_logged([python] + argv, env, log, int(seq.execution["nice"]), float(seq.execution["min_available_gib"]))
        entry.update(status="done" if code == 0 else "failed", seconds=round(time.monotonic() - started, 1),
                     command=None if argv is None else [python] + argv)
        if code != 0:
            _write_record(seq, record)
            tail = ""
            log = seq.work / "logs" / (stage.name + ".log")
            if log.exists():
                tail = "\n" + "".join(log.read_text().splitlines(True)[-15:])
            raise RuntimeError("stage {} failed (exit {}); log {}{}".format(stage.name, code, log, tail))
        if not all(path.exists() for path in stage.outputs):
            raise RuntimeError("stage {} finished without writing {}".format(stage.name, stage.outputs))
        state[stage.name] = "done"
        print("[{}] DONE  {}  {:.0f} s".format(time.strftime("%H:%M:%S"), stage.name, entry["seconds"]), flush=True)
    if not print_only:
        _write_record(seq, record)
    return 0


def _write_record(seq: Sequence, record: dict) -> None:
    seq.work.mkdir(parents=True, exist_ok=True)
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (seq.work / "display-run.json").write_text(json.dumps(record, indent=2) + "\n")


def command_status(seq: Sequence) -> int:
    stages = build_stages(seq)
    state = stage_states(seq, stages)
    print("{}  ({})".format(seq.title, seq.chain_label()))
    for stage in stages:
        print("  {:<12} {:<44} {}".format(stage.name, stage.description, state[stage.name]))
    export, keep, cameras = seq.view()
    print("view source: export {}, keep {}, cameras {}".format(
        "ok" if (export / "manifest.json").exists() else "missing", "ok" if keep.exists() else "missing",
        "ok" if cameras.exists() else "missing"))
    return 0


def required_modules(seq: Sequence) -> Dict[str, Dict[str, List[str]]]:
    """Modules to import per interpreter: for the stages still to run, and always for the page and the renders."""
    state = stage_states(seq, build_stages(seq))
    needed: Dict[str, Dict[str, List[str]]] = {}
    users = [(name, python_for(seq, name)) for name, value in state.items() if value == "pending"]
    users += [("page", python_for(seq, "page")), ("render", python_for(seq, "render"))]
    for name, python in users:
        modules = STAGE_MODULES[name]
        offline = seq.chain["offline"]
        if name == "offline" and (offline["scale"] or offline["fusion"] or offline["appearance"]):
            modules += ("torch",)
        for module in modules:
            needed.setdefault(python, {}).setdefault(module, []).append(name)
    return needed


def command_check(seq: Sequence) -> int:
    problems = 0
    for key in ("run", "poses", "pose_provenance", "calibration", "estimator_config", "images_zip"):
        path = seq.input(key)
        ok = path.exists()
        problems += not ok
        print("  input  {:<18} {} {}".format(key, "ok     " if ok else "MISSING", path))
    for key in ASSET_KEYS:
        path = seq.asset(key)
        if path is None:
            print("  asset  {:<18} not set (the stages that need it are skipped)".format(key))
        else:
            ok = path.exists()
            problems += not ok
            print("  asset  {:<18} {} {}".format(key, "ok     " if ok else "MISSING", path))
    for python, modules in required_modules(seq).items():
        for module, users in modules.items():
            done = subprocess.run([python, "-c", "import " + module], capture_output=True)
            problems += done.returncode != 0
            print("  python {:<18} {} {}  for {}".format(
                module, "ok     " if done.returncode == 0 else "MISSING", python, ", ".join(users)))
    free = shutil.disk_usage(str(seq.work if seq.work.exists() else seq.root)).free / 2 ** 30
    print("  disk   free {:.0f} GiB at the work directory (a full export needs about 10 GiB per 100 M points)".format(free))
    print("{} problem(s)".format(problems))
    return 1 if problems else 0


# ---- page ------------------------------------------------------------------------------------------------------
def quantise(points: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return np.rint((points.astype(np.float64) - low) / (high - low) * 65535).clip(0, 65535).astype("<u2")


def build_page(seq: Sequence, samples: Optional[int] = None) -> Path:
    """Browser data: a seeded uniform sample of the final cloud, 16-bit positions over the cloud bounds, camera segments."""
    export, keep_path, cameras_path = seq.view()
    for path in (export / "manifest.json", keep_path, cameras_path):
        if not path.exists():
            raise FileNotFoundError("{} is missing; run the cloud stage first".format(path))
    sys.path.insert(0, str(SCRIPT_DIR))
    from preview_vistream_pointcloud import reconstruct_cameras

    manifest = json.loads((export / "manifest.json").read_text())
    xyz = np.load(export / manifest["arrays"]["xyz"]["path"], mmap_mode="r")
    rgb = np.load(export / manifest["arrays"]["rgb"]["path"], mmap_mode="r")
    keep = np.load(keep_path, mmap_mode="r")
    if not (len(xyz) == len(rgb) == len(keep)):
        raise ValueError("export and keep mask differ in length")
    kept = int(np.count_nonzero(keep))
    target = min(int(samples or seq.page["sample_points"]), kept)
    rng = np.random.default_rng(int(seq.page["seed"]))
    probability = target / kept
    points, colours = [], []
    step = 2_000_000
    for start in range(0, len(xyz), step):
        end = min(start + step, len(xyz))
        picked = np.flatnonzero(keep[start:end] & (rng.random(end - start) < probability))
        points.append(np.asarray(xyz[start:end][picked], dtype=np.float32))
        colours.append(np.asarray(rgb[start:end][picked]))
    points, colours = np.concatenate(points), np.concatenate(colours)
    order = rng.permutation(len(points))
    points, colours = points[order], colours[order]
    low = np.asarray(manifest["bounds_xyz"][0], dtype=np.float64)
    high = np.asarray(manifest["bounds_xyz"][1], dtype=np.float64)
    q = quantise(points, low, high)
    out = seq.work / "page"
    data = out / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)
    per_file = int(seq.page["points_per_file"])
    chunks = []
    for index, start in enumerate(range(0, len(points), per_file)):
        part = slice(start, min(start + per_file, len(points)))
        (data / "cloud-{}.txt".format(index)).write_bytes(base64.b64encode(q[part].tobytes() + colours[part].tobytes()))
        chunks.append({"file": "data/cloud-{}.txt".format(index), "points": int(part.stop - part.start)})
    record = json.loads(cameras_path.read_text())
    cams, _, _ = reconstruct_cameras(record)
    segments = np.asarray(cams["segments"], dtype=np.float32)
    colour = (np.asarray(cams["colors"]) * 255).round().astype(int)
    first, last = cams["camera_time_range"]
    meta = {
        "title": seq.title, "scene": seq.title, "scene_line": "{}, {}".format(seq.title, seq.chain_label()),
        "subtitle": "{}.".format(seq.chain_label().capitalize()),
        "bounds": [low.tolist(), high.tolist()], "sample_points": int(len(points)), "kept_points": kept,
        "total_points": int(len(xyz)), "chunks": chunks,
        "camera_segments": np.round(segments.reshape(-1), 3).tolist(), "camera_colors": colour.reshape(-1).tolist(),
        "camera_duration_s": last - first, "time_cmap": record["time_cmap"],
    }
    for key in ("pick", "walls"):
        if seq.page.get(key):
            meta[key] = seq.page[key]
    (data / "meta.json").write_text(json.dumps(meta))
    shutil.copyfile(ASSETS / "view_lab.html", out / "index.html")
    print("page: {} points of {:,} kept, {} files, {} camera segments -> {}".format(
        len(points), kept, len(chunks), len(segments), out))
    return out


def serve_page(seq: Sequence, port: int) -> int:
    page = seq.work / "page"
    if not (page / "index.html").exists():
        raise FileNotFoundError("no page yet; run the page command first")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(page), **kwargs)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("View Lab at http://127.0.0.1:{}/  (Ctrl-C stops; for a remote machine use ssh -L {}:127.0.0.1:{})".format(port, port, port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


# ---- render ----------------------------------------------------------------------------------------------------
def parse_view(text: str) -> dict:
    """The settings block the page prints (YAML with trailing comments) as a validated view."""
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError("view settings must be 'key: value' lines")
    for key in ("azimuth_deg", "elevation_deg", "limits", "raster_px"):
        if key not in raw:
            raise ValueError("view settings lack " + key)
    limits = [float(v) for v in raw["limits"]]
    raster = [int(v) for v in raw["raster_px"]]
    if len(limits) != 4 or len(raster) != 2 or limits[1] <= limits[0] or limits[3] <= limits[2] or min(raster) < 1:
        raise ValueError("limits must be [xmin, xmax, ymin, ymax] and raster_px [width, height]")
    background = str(raw.get("background", "white")).lower()
    return {"azimuth_deg": float(raw["azimuth_deg"]), "elevation_deg": float(raw["elevation_deg"]), "limits": limits,
            "raster_px": raster, "show_cameras": bool(raw.get("show_cameras", True)),
            "transparent": background in ("check", "transparent"), "background": background}


def render_config(seq: Sequence, view: dict, args: argparse.Namespace) -> Tuple[dict, str]:
    export, keep, cameras = seq.view()
    for path in (export / "manifest.json", keep, cameras):
        if not path.exists():
            raise FileNotFoundError("{} is missing; run the cloud stage first".format(path))
    az, el = view["azimuth_deg"], view["elevation_deg"]
    basename = "{}-view-az{}-el{}".format(seq.name, number(az), number(el)).replace(".", "p")
    if args.name:
        basename += "-" + args.name
    title = args.title
    if title is None:
        title = "{}: {}, azimuth {}, elevation {}, {}-pixel points".format(
            seq.title, seq.chain_label(), number(az), number(el), args.point_size)
        if args.cut:
            title += ", " + args.cut_label
    rendering = {
        "projection": "orthographic", "azimuth_deg": az, "elevation_deg": el, "width": view["raster_px"][0],
        "height": view["raster_px"][1], "limits": view["limits"], "point_size_px": args.point_size,
        "show_cameras": view["show_cameras"] and not args.no_cameras, "show_colorbar": bool(args.colorbar),
        "title": title, "basename": basename, "dpi": 240,
    }
    if view["transparent"] or args.transparent:
        rendering["transparent_background"] = True
    config = {
        "schema_version": 1, "manifest": seq.rel(export / "manifest.json"), "camera_record": seq.rel(cameras),
        "chunk_points": 1000000, "confidence_min": None, "rendering": rendering,
        "keep_mask": {"path": seq.rel(keep), "sha256": sha256_file(keep)},
    }
    if args.cut:
        config["rendering"]["clip_halfspace"] = {"normal": [float(v) for v in args.cut[:3]], "max": float(args.cut[3])}
    return config, basename


def crop_to_raster(png: Path, record: Path, out: Path) -> Path:
    """The raster alone: the canvas puts it 32 px from the left and bottom edges."""
    from PIL import Image

    width, height = json.loads(record.read_text())["raster_size_px"]
    image = Image.open(png)
    image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    cw, ch = image.size
    image.crop((32, ch - 32 - height, 32 + width, ch - 32)).save(out, optimize=True)
    return out


def command_render(seq: Sequence, args: argparse.Namespace) -> int:
    text = sys.stdin.read() if args.view == "-" else Path(args.view).read_text()
    view = parse_view(text)
    if view["background"] == "dark":
        print("note: the page's dark background is a preview only; the render is white or transparent")
    config, basename = render_config(seq, view, args)
    figures = seq.work / "figures"
    if (figures / (basename + ".png")).exists():
        raise FileExistsError("{}.png exists; choose another --name".format(basename))
    path = write_config(seq, "render-{}.yaml".format(basename), config, "Render of the view chosen on the page.")
    print("render config", path)
    if args.print_only:
        return 0
    figures.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    argv = [python_for(seq, "render"), "render_vistream_fullres.py", "--config", str(path), "--base-dir", str(seq.root),
            "--output-dir", str(figures)]
    code = subprocess.run(argv, cwd=str(SCRIPT_DIR), env=env, stdout=subprocess.DEVNULL).returncode
    if code != 0:
        raise RuntimeError("renderer failed (exit {})".format(code))
    png = figures / (basename + ".png")
    print("wrote", png)
    if args.crop:
        print("wrote", crop_to_raster(png, figures / (basename + ".json"), figures / (basename + "-raster.png")))
    return 0


# ---- command line ----------------------------------------------------------------------------------------------
def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, text in (("check", "inputs, assets and Python modules"), ("status", "state of every cloud stage"),
                       ("cloud", "stage 1: the display cloud"), ("page", "browser data for the view page"),
                       ("serve", "serve the page on localhost"), ("render", "render one view"),
                       ("all", "cloud, then page")):
        p = sub.add_parser(name, help=text)
        p.add_argument("sequence", type=Path, help="sequence YAML")
        if name in ("cloud", "all"):
            p.add_argument("--only", nargs="+", default=[], metavar="STAGE", help="run only these stages")
            p.add_argument("--until", metavar="STAGE", help="stop after this stage")
            p.add_argument("--print-only", action="store_true", help="print the stage commands without running them")
        if name in ("page", "all"):
            p.add_argument("--samples", type=int, help="points in the page sample (default 3 000 000)")
        if name == "serve":
            p.add_argument("--port", type=int, default=8765)
        if name == "render":
            p.add_argument("--view", required=True, help="file with the settings the page prints, or - for stdin")
            p.add_argument("--name", help="suffix of the output name, for example cut or transparent")
            p.add_argument("--point-size", type=int, default=2, help="point diameter in raster pixels")
            p.add_argument("--transparent", action="store_true", help="transparent where no point reached")
            p.add_argument("--crop", action="store_true", help="also write the raster alone, without title and margin")
            p.add_argument("--colorbar", action="store_true", help="draw the camera-time colour bar")
            p.add_argument("--no-cameras", action="store_true", help="omit the camera frames")
            p.add_argument("--title", help="replace the generated title")
            p.add_argument("--cut", nargs=4, type=float, metavar=("NX", "NY", "NZ", "MAX"),
                           help="drop points with n . p > MAX (a section cut)")
            p.add_argument("--cut-label", default="section cut applied", help="title text for the cut")
            p.add_argument("--print-only", action="store_true", help="write the config without rendering")
    return parser


def main(argv: Optional[Seq[str]] = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        seq = Sequence(args.sequence)
        if args.action == "check":
            return command_check(seq)
        if args.action == "status":
            return command_status(seq)
        if args.action in ("cloud", "all"):
            run_cloud(seq, args.only, args.until, args.print_only)
            if args.action == "all" and not args.print_only:
                build_page(seq, args.samples)
            return 0
        if args.action == "page":
            build_page(seq, args.samples)
            return 0
        if args.action == "serve":
            return serve_page(seq, args.port)
        return command_render(seq, args)
    except (OSError, ValueError, RuntimeError) as error:
        print("error: {}".format(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
