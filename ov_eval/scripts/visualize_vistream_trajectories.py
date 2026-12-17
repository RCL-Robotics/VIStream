#!/usr/bin/env python3
"""Render one scene as a single, metric trajectory overlay from a YAML input list.

The config declares clocks, pose frames, units, and each fixed alignment. No
trajectory or scale metric is computed. Paths resolve relative to the config,
unless --base-dir is supplied. See make_parser() and the adjacent tests for
small complete configurations.
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

import evaluate_uma_vi
from evaluate_uma_vi import Similarity, associate, fit_umeyama


TIME_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
AXES = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}


@dataclass
class Track:
    spec: Dict[str, Any]
    times: np.ndarray
    points: np.ndarray
    segments: np.ndarray
    provenance: Dict[str, Any]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def positive_number(value: Any, label: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(label + " must be finite and positive")
    return value


def resolve_input(base_dir: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base_dir / path).resolve()


def rigid_matrix(value: Any, label: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(label + " must be a finite 4x4 matrix")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)
    ):
        raise ValueError(label + " must be a proper rigid transform")
    return matrix


def quaternion_rotations(values: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 4 or not np.isfinite(values).all():
        raise ValueError("quaternion_xyzw must contain four finite columns")
    norms = np.linalg.norm(values, axis=1)
    if np.any(np.abs(norms - 1) > 1e-3):
        raise ValueError(
            "pose quaternions must be unit xyzw camera/body-to-world rotations"
        )
    return Rotation.from_quat(values / norms[:, None]).as_matrix()


def read_csv(
    path: Path, spec: dict
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    columns = spec.get("columns", {})
    if "timestamp" not in columns or len(columns.get("position", [])) != 3:
        raise ValueError(
            "CSV requires columns.timestamp and three columns.position mappings"
        )
    with path.open(newline="") as stream:
        if spec.get("header", True):
            rows = list(csv.DictReader(stream, delimiter=spec.get("delimiter", ",")))
        else:
            rows = list(csv.reader(stream, delimiter=spec.get("delimiter", ",")))
    if not rows:
        raise ValueError("CSV contains no data: " + str(path))
    try:
        times = np.array([float(row[columns["timestamp"]]) for row in rows])
        points = np.array(
            [[float(row[key]) for key in columns["position"]] for row in rows]
        )
        rotations = None
        if "quaternion_xyzw" in columns:
            rotations = quaternion_rotations(
                np.array(
                    [
                        [float(row[key]) for key in columns["quaternion_xyzw"]]
                        for row in rows
                    ]
                )
            )
        segments = (
            np.array([str(row[columns["segment"]]) for row in rows])
            if "segment" in columns
            else np.full(len(rows), "0")
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("CSV column mapping does not match " + str(path)) from exc
    return times, points, rotations, segments


def read_hdf5(
    path: Path, spec: dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import h5py

    if spec["frame"] != "camera":
        raise ValueError(
            "HDF5 T_G_C already represents the camera, including its extrinsic"
        )
    if spec["unit"] != "m" or spec["timestamp_unit"] != "s":
        raise ValueError("canonical HDF5 T_G_C is in meters and timestamps are seconds")
    timestamp_field = spec.get("timestamp_field", "timestamp_imu")
    if timestamp_field not in ("timestamp_imu", "timestamp_camera"):
        raise ValueError(
            "HDF5 timestamp_field must be timestamp_imu or timestamp_camera"
        )
    if spec["clock"] != timestamp_field[len("timestamp_") :]:
        raise ValueError("HDF5 clock must match the selected timestamp_field")
    with h5py.File(path, "r") as stream:
        group = stream["tracking"]
        poses = np.asarray(group["T_G_C"], dtype=float)
        times = np.asarray(group[timestamp_field], dtype=float)
        if poses.shape != (len(times), 4, 4):
            raise ValueError("tracking/T_G_C shape does not match tracking timestamps")
        # Canonical evaluation population, unless inclusion is explicitly requested.
        eligible = (
            np.asarray(group["evaluation_eligible"], dtype=bool)
            if spec.get("evaluation_eligible_only", True)
            else np.ones(len(times), dtype=bool)
        )
        segments = (
            np.asarray(group[spec["segment_field"]]).astype(str)
            if "segment_field" in spec
            else np.full(len(times), "0")
        )
    if eligible.shape != times.shape or segments.shape != times.shape:
        raise ValueError("HDF5 eligibility/segment arrays must match timestamps")
    poses = poses[eligible]
    for pose in poses:
        rigid_matrix(pose, "tracking/T_G_C")
    return times[eligible], poses[:, :3, 3], poses[:, :3, :3], segments[eligible]


def load_track(
    spec: dict, base_dir: Path, clock: str, point_frame: str = "camera"
) -> Optional[Track]:
    for field in ("name", "path", "format", "unit", "frame", "clock", "timestamp_unit"):
        if field not in spec:
            raise ValueError("trajectory requires explicit " + field)
    if spec.get("role", "baseline") not in ("ours", "reference", "baseline"):
        raise ValueError("role must be ours, reference, or baseline")
    if spec["frame"] not in ("camera", "body", "base") or spec["unit"] not in (
        "m",
        "model",
    ):
        raise ValueError("frame must be camera/body/base; unit must be m/model")
    if spec["timestamp_unit"] not in TIME_UNITS:
        raise ValueError("timestamp_unit must be s, ms, us, or ns")
    if spec["clock"] != clock and "time_offset_s" not in spec:
        raise ValueError(
            spec["name"] + ": mixed clocks require an explicit time_offset_s"
        )
    offset = float(spec.get("time_offset_s", 0))
    if not math.isfinite(offset):
        raise ValueError("time_offset_s must be finite")
    if spec.get("role") == "ours" and spec["unit"] != "m":
        raise ValueError("VIStream trajectory must retain its native metric unit")
    path = resolve_input(base_dir, spec["path"])
    if not path.is_file():
        if spec.get("optional", False):
            return None
        raise FileNotFoundError(path)
    if spec["format"] == "csv":
        times, points, rotations, segments = read_csv(path, spec)
    elif spec["format"] == "hdf5":
        times, points, rotations, segments = read_hdf5(path, spec)
    elif spec["format"] == "tum":
        values = np.atleast_2d(np.loadtxt(path, comments="#"))
        if values.shape[1] != 8:
            raise ValueError("TUM requires timestamp x y z qx qy qz qw")
        times, points = values[:, 0], values[:, 1:4]
        rotations = quaternion_rotations(values[:, 4:8])
        segments = np.full(len(times), "0")
    else:
        raise ValueError("format must be tum, csv, or hdf5")
    if "segment_select" in spec:
        keep = segments == str(spec["segment_select"])
        times, points, segments = times[keep], points[keep], segments[keep]
        if rotations is not None:
            rotations = rotations[keep]
    if (
        len(times) == 0
        or points.shape != (len(times), 3)
        or not np.isfinite(points).all()
        or not np.isfinite(times).all()
    ):
        raise ValueError(
            spec["name"] + ": need nonempty finite timestamp/position rows"
        )
    if len(set(segments)) > 1 and not spec.get("segments_share_frame", False):
        raise ValueError(
            spec["name"]
            + ": independent reset gauges require separate inputs with segment_select and their own alignment; set segments_share_frame only for a known common gauge"
        )
    times = times * TIME_UNITS[spec["timestamp_unit"]] + offset
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(
            spec["name"] + ": converted timestamps must be strictly increasing"
        )
    point_transform = None
    transform_key = "T_" + spec["frame"] + "_" + point_frame
    if spec["frame"] != point_frame:
        if spec["unit"] != "m" or rotations is None or transform_key not in spec:
            raise ValueError(
                "point-frame conversion needs metric positions, orientations, and "
                + transform_key
            )
        point_transform = rigid_matrix(spec[transform_key], transform_key)
        points = points + np.einsum("nij,j->ni", rotations, point_transform[:3, 3])
    elif any(key.startswith("T_") for key in spec):
        raise ValueError(
            "poses already use the target point frame; do not apply a second point-frame transform"
        )
    positive_number(spec.get("gap_s", 0.5), "gap_s")
    return Track(
        spec,
        times,
        points,
        segments,
        {
            "path": str(path),
            "sha256": sha256(path),
            "input_rows_selected": len(times),
            "input_frame": spec["frame"],
            "output_point": "physical " + point_frame + " origin",
            "input_unit": spec["unit"],
            "input_clock": spec["clock"],
            "output_clock": clock,
            "timestamp_unit": spec["timestamp_unit"],
            "time_offset_s": offset,
            "point_frame_transform": (
                None
                if point_transform is None
                else {"name": transform_key, "matrix": point_transform.tolist()}
            ),
        },
    )


def fixed_alignment(spec: dict) -> Similarity:
    declaration = spec.get("alignment", {"mode": "none"})
    mode = declaration.get("mode", "none")
    if mode not in ("none", "fixed", "se3", "sim3"):
        raise ValueError("alignment.mode must be none, fixed, se3, or sim3")
    native_scale = declaration.get("native_model_scale", False)
    if type(native_scale) is not bool or (
        native_scale and (spec["unit"] != "model" or mode != "se3")
    ):
        raise ValueError(
            "native_model_scale must be boolean and is only valid for model-unit SE3"
        )
    if spec["unit"] == "m" and mode == "sim3":
        raise ValueError("metric trajectories cannot be rescaled by Sim3; use SE3")
    if mode in ("se3", "sim3"):
        if spec["unit"] == "model" and mode != "sim3" and not native_scale:
            raise ValueError(
                "model-unit SE3 requires explicit native_model_scale: true; otherwise use a fixed metric scale or Sim3"
            )
        return Similarity(1.0, np.eye(3), np.zeros(3))
    if mode == "none":
        if spec["unit"] != "m":
            raise ValueError("unscaled model-unit positions cannot be labeled meters")
        return Similarity(1.0, np.eye(3), np.zeros(3))
    if (
        "rotation" not in declaration
        or "translation" not in declaration
        or "scale" not in declaration
    ):
        raise ValueError("fixed alignment requires rotation, translation, and scale")
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(declaration["rotation"], dtype=float)
    matrix[:3, 3] = np.asarray(declaration["translation"], dtype=float)
    rigid_matrix(matrix, "fixed alignment")
    scale = positive_number(declaration["scale"], "alignment scale")
    if spec["unit"] == "m" and scale != 1.0:
        raise ValueError("metric trajectories must retain scale 1 in a fixed alignment")
    return Similarity(scale, matrix[:3, :3], matrix[:3, 3])


def describe_alignment(transform: Similarity, mode: str) -> dict:
    return {
        "mode": mode,
        "scale": float(transform.scale),
        "rotation": transform.rotation.tolist(),
        "translation": transform.translation.tolist(),
    }


def align_tracks(
    tracks: List[Track],
    reference_name: str,
    config: dict,
    unavailable: Optional[List[dict]] = None,
) -> dict:
    by_name = {item.spec["name"]: item for item in tracks}
    if reference_name not in by_name:
        raise ValueError("reference trajectory unavailable: " + reference_name)
    reference = by_name[reference_name]
    unavailable = [] if unavailable is None else unavailable

    def unsupported(track: Track, reason: str) -> None:
        if not track.spec.get("optional", False) or track.spec.get("role") in (
            "ours",
            "reference",
        ):
            raise ValueError(track.spec["name"] + ": " + reason)
        tracks.remove(track)
        unavailable.append(
            {
                "name": track.spec["name"],
                "status": "unavailable",
                "reason": "alignment unsupported: " + reason,
                "path": track.provenance["path"],
                "sha256": track.provenance["sha256"],
            }
        )

    fits = []
    for track in tracks:
        transform = fixed_alignment(track.spec)
        mode = track.spec.get("alignment", {}).get("mode", "none")
        if mode in ("se3", "sim3"):
            if track is reference:
                raise ValueError("reference must use none or a fixed transform")
            fits.append(track)
        else:
            track.points = transform.apply(track.points)
            track.provenance["alignment"] = describe_alignment(transform, mode)
    info = {
        "reference": reference_name,
        "common_reference_indices": [],
        "shared_support_s": None,
    }
    if not fits:
        return info
    alignment = config.get("alignment", {})
    support = np.asarray(alignment.get("support_s", []), dtype=float)
    if (
        support.shape != (2,)
        or not np.isfinite(support).all()
        or support[0] >= support[1]
    ):
        raise ValueError(
            "automatic alignment requires explicit alignment.support_s [start, end] in output-clock seconds"
        )
    tolerance = positive_number(
        alignment.get("association_tolerance_s", 0.02), "association tolerance"
    )
    reference_indices = np.flatnonzero(
        (reference.times >= support[0]) & (reference.times <= support[1])
    )
    maps = []
    supported = []
    for track in fits:
        ri, ti = associate(reference.times[reference_indices], track.times, tolerance)
        if len(ri) < 3:
            unsupported(
                track,
                "fewer than three reference positions in the declared alignment support",
            )
            continue
        supported.append(track)
        maps.append(dict(zip(reference_indices[ri].tolist(), ti.tolist())))
    fits = supported
    if not fits:
        return info
    minimum_extent = positive_number(
        alignment.get("minimum_second_singular_value", 1e-6),
        "minimum second singular value",
    )

    def is_optional(track: Track) -> bool:
        return (
            bool(track.spec.get("optional", False))
            and track.spec.get("role", "baseline") == "baseline"
        )

    def nondegenerate(track: Track, mapping: dict, indices: List[int]) -> bool:
        if len(indices) < 3:
            return False
        source = track.points[[mapping[index] for index in indices]]
        target = reference.points[indices]
        source_singular = np.linalg.svd(source - source.mean(axis=0), compute_uv=False)
        target_singular = np.linalg.svd(target - target.mean(axis=0), compute_uv=False)
        return (
            source_singular[1] > minimum_extent and target_singular[1] > minimum_extent
        )

    # Establish a usable required cohort before any optional input can narrow
    # its fit support. Every retained fitted trajectory will still use exactly
    # one shared set of reference indices, including lower-rate optionals.
    required_pairs = [
        (track, mapping) for track, mapping in zip(fits, maps) if not is_optional(track)
    ]
    required_common = (
        sorted(set.intersection(*(set(mapping) for _, mapping in required_pairs)))
        if required_pairs
        else []
    )
    for track, mapping in required_pairs:
        if not nondegenerate(track, mapping, required_common):
            raise ValueError(
                track.spec["name"]
                + ": required alignment support has fewer than three positions, is stationary, or effectively collinear"
            )
    common = sorted(set.intersection(*(set(mapping) for mapping in maps)))
    required_support_invalid = any(
        not nondegenerate(track, mapping, common) for track, mapping in required_pairs
    )
    if (len(common) < 3 or required_support_invalid) and any(
        is_optional(track) for track in fits
    ):
        # A sparse optional may retain three positions but remove the turn
        # needed to constrain rotation. Fall back as a cohort before applying
        # any fit; never choose a favorable optional by input-list order.
        required, required_maps = [], []
        for track, mapping in zip(fits, maps):
            if is_optional(track):
                unsupported(
                    track,
                    "optional cohort would leave insufficient or degenerate shared alignment support for required inputs",
                )
            else:
                required.append(track)
                required_maps.append(mapping)
        info["optional_support_fallback"] = {
            "rejected_common_reference_indices": common,
            "reason": "optional intersection has fewer than three positions or makes a required fit degenerate",
            "selection": "exclude all optional fitted inputs; retain required cohort",
        }
        fits, maps = required, required_maps
        if not fits:
            return info
        common = required_common
    if len(common) < 3:
        raise ValueError(
            "fewer than three shared reference positions for all automatic fits"
        )
    target = reference.points[common]
    for track, mapping in zip(fits, maps):
        source_indices = [mapping[index] for index in common]
        source = track.points[source_indices]
        source_singular = np.linalg.svd(source - source.mean(axis=0), compute_uv=False)
        target_singular = np.linalg.svd(target - target.mean(axis=0), compute_uv=False)
        if source_singular[1] <= minimum_extent or target_singular[1] <= minimum_extent:
            unsupported(
                track, "alignment support is stationary or effectively collinear"
            )
            continue
        mode = track.spec["alignment"]["mode"]
        transform = fit_umeyama(source, target, mode == "sim3")
        track.points = transform.apply(track.points)
        track.provenance["alignment"] = dict(
            describe_alignment(transform, mode),
            common_reference_indices=common,
            matched_input_indices=source_indices,
            source_position_singular_values=source_singular.tolist(),
        )
    info.update(
        common_reference_indices=common,
        shared_support_s=support.tolist(),
        association_tolerance_s=tolerance,
    )
    info["support_policy"] = (
        "one shared fit population; optional intersections cannot invalidate required fit support"
    )
    return info


def line_indices(track: Track) -> List[np.ndarray]:
    gap = float(track.spec.get("gap_s", 0.5))
    breaks = (
        np.flatnonzero(
            (np.diff(track.times) > gap) | (track.segments[1:] != track.segments[:-1])
        )
        + 1
    )
    return list(np.split(np.arange(len(track.times)), breaks))


def track_style(index: int, spec: dict) -> dict:
    # A generated palette and repeating dash patterns have no method-count limit.
    color = colorsys.hsv_to_rgb((index * 0.61803398875 + 0.58) % 1, 0.74, 0.70)
    role = spec.get("role", "baseline")
    style = {
        "color": color,
        "linestyle": ["-", "--", "-.", ":"][index % 4],
        "linewidth": 1.6,
    }
    if role == "ours":
        style.update(color="#c62728", linestyle="-", linewidth=2.2)
    elif role == "reference":
        style.update(color="#202020", linestyle="--", linewidth=1.8)
    custom = spec.get("style", {})
    if set(custom) - {"color", "linestyle", "linewidth", "alpha"}:
        raise ValueError("style supports color, linestyle, linewidth, and alpha only")
    style.update(custom)
    return style


def prepare(config: dict, base_dir: Path) -> Tuple[List[Track], List[dict], dict]:
    if config.get("schema_version") != 1:
        raise ValueError("config requires schema_version: 1")
    specs = config.get("trajectories", [])
    if not specs or not isinstance(specs, list):
        raise ValueError("trajectories must be a nonempty list")
    names = [spec.get("name") for spec in specs]
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(
        set(names)
    ) != len(names):
        raise ValueError("trajectory names must be nonempty and unique")
    if sum(spec.get("role") == "ours" for spec in specs) != 1:
        raise ValueError("declare exactly one VIStream input with role: ours")
    clock = config.get("time_axis", {}).get("clock")
    if not isinstance(clock, str) or not clock:
        raise ValueError("time_axis.clock must declare the common output clock")
    point_frame = config.get("point_frame", "camera")
    if point_frame not in ("camera", "body", "base"):
        raise ValueError("point_frame must be camera, body, or base")
    tracks, missing = [], []
    for index, spec in enumerate(specs):
        track_style(index, spec)
        track = load_track(spec, base_dir, clock, point_frame)
        if track is None:
            missing.append(
                {
                    "name": spec["name"],
                    "status": "unavailable",
                    "reason": "optional input file missing",
                    "path": str(resolve_input(base_dir, spec["path"])),
                }
            )
        else:
            tracks.append(track)
    if not any(track.spec.get("role") == "ours" for track in tracks):
        raise ValueError("VIStream input must be available")
    reference_name = config.get("reference")
    available_names = {track.spec["name"] for track in tracks}
    fallback = None
    if (
        reference_name not in available_names
        and config.get("reference_fallback") in available_names
    ):
        fallback = reference_name
        reference_name = config["reference_fallback"]
    if not isinstance(reference_name, str):
        raise ValueError(
            "reference must explicitly name GT or the comparison trajectory"
        )
    alignment = align_tracks(tracks, reference_name, config, missing)
    alignment["unavailable_reference_replaced"] = fallback
    alignment["reference_is_ground_truth"] = (
        next(
            track for track in tracks if track.spec["name"] == reference_name
        ).spec.get("role")
        == "reference"
    )
    return tracks, missing, alignment


def render(
    config_path: Path, output_dir: Path, base_dir: Optional[Path] = None
) -> dict:
    config_path = config_path.expanduser().resolve()
    config = yaml.safe_load(config_path.read_text())
    base_dir = (base_dir or config_path.parent).expanduser().resolve()
    tracks, missing, alignment = prepare(config, base_dir)
    native_scale_tracks = [
        track.spec["name"]
        for track in tracks
        if track.spec.get("alignment", {}).get("native_model_scale", False)
    ]
    for track in tracks:
        if track.spec["name"] in native_scale_tracks:
            track.provenance["scale_interpretation"] = (
                "native model scale retained; one model unit equals one plotted reference meter; no metric scale calibration"
            )
    settings = config.get("rendering", {})
    projection = settings.get("projection", "xy")
    if projection not in AXES:
        raise ValueError("projection must be xy, xz, or yz")
    basename = settings.get("basename", "trajectories")
    if (
        not isinstance(basename, str)
        or Path(basename).name != basename
        or basename in ("", ".", "..")
    ):
        raise ValueError("rendering.basename must be a single filename stem")
    size = np.asarray(settings.get("figsize_inches", [6.4, 5.2]), dtype=float)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("figsize_inches requires two positive values")
    dpi = positive_number(settings.get("dpi", 200), "dpi")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with plt.rc_context(
        {
            "font.family": settings.get("font_family", "DejaVu Sans"),
            "font.size": 10,
            "axes.labelsize": 11,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "path.simplify": False,
        }
    ):
        figure, axis = plt.subplots(
            figsize=size, facecolor="white", constrained_layout=True
        )
        axis.set_facecolor("white")
        handles = []
        axes = AXES[projection]
        name_indices = {
            spec["name"]: index for index, spec in enumerate(config["trajectories"])
        }
        for track in tracks:
            style = track_style(name_indices[track.spec["name"]], track.spec)
            style["zorder"] = 1 if track.spec.get("role") == "reference" else 2
            track.provenance["style"] = style
            label = track.spec["name"]
            if label in native_scale_tracks:
                label += " (native scale)"
            if (
                label == alignment["reference"]
                and not alignment["reference_is_ground_truth"]
            ):
                label += " (comparison reference)"
            handles.append(Line2D([], [], label=label, **style))
            parts = line_indices(track)
            track.provenance["drawn_segments"] = [
                dict(
                    start_index=int(part[0]),
                    end_index=int(part[-1]),
                    segment_id=str(track.segments[part[0]]),
                )
                for part in parts
            ]
            for part in parts:
                points = track.points[part][:, axes]
                if len(points) == 1:
                    axis.plot(points[:, 0], points[:, 1], marker=".", **style)
                else:
                    axis.plot(points[:, 0], points[:, 1], **style)
        for entry in missing:
            handles.append(
                Line2D(
                    [],
                    [],
                    color="0.55",
                    linestyle="none",
                    marker="x",
                    label=entry["name"] + " (unavailable)",
                )
            )
        axis.set_aspect("equal", adjustable="datalim")
        unit_label = "reference m" if native_scale_tracks else "m"
        axis.set_xlabel(projection[0] + " (" + unit_label + ")")
        axis.set_ylabel(projection[1] + " (" + unit_label + ")")
        axis.set_title(settings.get("title", "Trajectory comparison"))
        axis.grid(True, color="#e2e2e2", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.margins(0.06)
        axis.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            frameon=False,
            fontsize=9,
        )
        # Explicitly refuse replacement: one directory is one reproducible export.
        output_dir = output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=False)
        figure_paths = []
        try:
            for suffix in ("png", "pdf", "svg"):
                path = output_dir / (basename + "." + suffix)
                figure.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
                figure_paths.append(path)
            view = {
                "xlim_m": list(axis.get_xlim()),
                "ylim_m": list(axis.get_ylim()),
                "figsize_inches": size.tolist(),
                "dpi": dpi,
                "font_family": settings.get("font_family", "DejaVu Sans"),
            }
        finally:
            plt.close(figure)
    coordinates = output_dir / (basename + "-coordinates.csv")
    with coordinates.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "method",
                "timestamp_s",
                "clock",
                "segment_id",
                "line_segment",
                "x_m",
                "y_m",
                "z_m",
            ]
        )
        for track in tracks:
            for segment_index, indices in enumerate(line_indices(track)):
                writer.writerows(
                    (
                        track.spec["name"],
                        float(track.times[index]),
                        config["time_axis"]["clock"],
                        str(track.segments[index]),
                        segment_index,
                        *track.points[index].tolist(),
                    )
                    for index in indices
                )
    manifest = {
        "schema_name": "vistream.trajectory-visualization",
        "schema_version": 1,
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "effective_config": config,
        "base_dir": str(base_dir),
        "generator_sha256": sha256(Path(__file__)),
        "alignment_helper_sha256": sha256(Path(evaluate_uma_vi.__file__)),
        "layout": "single_axes_overlay",
        "projection": projection,
        "units": "reference meters" if native_scale_tracks else "meters",
        "native_model_scale_trajectories": native_scale_tracks,
        "view": view,
        "point_frame": config.get("point_frame", "camera"),
        "alignment": alignment,
        "unavailable": missing,
        "trajectories": [
            dict(name=track.spec["name"], **track.provenance) for track in tracks
        ],
        "outputs": [
            {"path": path.name, "sha256": sha256(path)}
            for path in figure_paths + [coordinates]
        ],
        "metrics_computed": False,
    }
    (output_dir / (basename + "-manifest.json")).write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return manifest


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="new directory; existing directories are never overwritten",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        help="explicit root for input paths; default is config directory",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        manifest = render(args.config, args.output_dir, args.base_dir)
        print(
            json.dumps(
                {
                    "output_dir": str(args.output_dir),
                    "trajectories": len(manifest["trajectories"]),
                    "unavailable": len(manifest["unavailable"]),
                }
            )
        )
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print("error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
