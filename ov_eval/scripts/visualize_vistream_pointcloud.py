#!/usr/bin/env python3
"""Render one VIStream reconstruction with pose-derived scale and RGB/time colors.

Each Depth frame takes the runtime scale packaged in the run HDF5.
"""

import argparse
import copy
import csv
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import yaml

from evaluate_vistream_reconstruction import (
    sha256_file,
    validate_rigid_transform,
    write_json_atomic,
)
import vistream_image_preprocess as preprocess
from vistream_pose_scale import (
    POSE_SCALE_KEYS,
    SCALE_SOURCE,
    SCALE_SOURCE_LABEL,
    check_runtime_configuration,
    hold_previous_configured,
    materialize,
    runtime_frame_scales,
    runtime_held_rows,
    runtime_scale_history,
    scale_source,
    validate_pose_sidecar,
)
import vistream_camera_frames as camera_frames


# scale.hold_previous: true: a Depth frame the estimator left without a scale
# takes the newest earlier one (vistream_pose_scale.hold_previous_scale). The key
# is written only when set, so configurations and caches without it keep their
# meaning. The pose-window keys may restate the run's packaged scale policy.
OPTIONAL_SCALE_KEYS = ("hold_previous",) + POSE_SCALE_KEYS
DEFAULTS = {
    "scale": {
        "source": SCALE_SOURCE,
        "timestamp_tolerance_s": 1e-5,
    },
    "sampling": {
        "frame_stride": 1,
        "pixel_stride": 4,
        "confidence_min": None,
        "depth_min_model": 1e-8,
        "depth_max_m": None,
        "max_points": 500000,
        "voxel_size_m": 0.0,
        "seed": 0,
    },
    "rendering": {
        **camera_frames.DEFAULTS,
        "color_source": "camera",
        "time_cmap": "turbo",
        "figsize_inches": [8, 6],
        "dpi": 200,
        "font_family": "DejaVu Sans",
        "point_size": 0.3,
        "elevation_deg": 30,
        "azimuth_deg": -60,
        "show_axes": False,
        "show_trajectory": False,
        "title": "VIStream",
        "basename": "pointcloud",
    },
}
PLY_SCALE_NOTE = "runtime pose_depth_scale applied to local Depth once"


def configuration(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if not isinstance(cfg, dict) or cfg.get("schema_version") != 1:
        raise ValueError("configuration requires schema_version: 1")
    if not isinstance(cfg.get("inputs"), dict):
        raise ValueError("inputs must be a mapping")
    for section, defaults in DEFAULTS.items():
        values = cfg.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(section + " must be a mapping")
        unknown = set(values) - set(defaults)
        if section == "scale":
            unknown -= set(OPTIONAL_SCALE_KEYS)
        if unknown:
            raise ValueError("unknown {} options: {}".format(section, sorted(unknown)))
        if section == "scale":
            scale_source(values)
        cfg[section] = dict(defaults, **values)
    if not hold_previous_configured(cfg["scale"]):
        cfg["scale"].pop("hold_previous", None)
    if set(cfg) - {"schema_version", "inputs", "scale", "sampling", "rendering"}:
        raise ValueError("unknown top-level configuration options")
    s, r = cfg["sampling"], cfg["rendering"]
    r.update(camera_frames.validate_settings(r))
    for key in ("frame_stride", "pixel_stride", "max_points"):
        if not isinstance(s[key], int) or isinstance(s[key], bool) or s[key] <= 0:
            raise ValueError(key + " must be a positive integer")
    for section, key in ((s, "depth_min_model"), (s, "voxel_size_m")):
        if not np.isfinite(section[key]) or section[key] < 0:
            raise ValueError(key + " must be finite and nonnegative")
    for key in ("confidence_min", "depth_max_m"):
        if s[key] is not None and (
            not np.isfinite(s[key]) or (key == "depth_max_m" and s[key] <= 0)
        ):
            raise ValueError("invalid " + key)
    if (
        not np.isfinite(cfg["scale"]["timestamp_tolerance_s"])
        or cfg["scale"]["timestamp_tolerance_s"] <= 0
    ):
        raise ValueError("timestamp_tolerance_s must be positive")
    window = cfg["scale"].get("window_intervals")
    if window is not None and (
        not isinstance(window, int) or isinstance(window, bool) or window < 1
    ):
        raise ValueError("window_intervals must be a positive integer or null")
    if r["color_source"] not in ("camera", "time"):
        raise ValueError("color_source must be camera or time")
    if (
        not isinstance(r["basename"], str)
        or Path(r["basename"]).name != r["basename"]
        or r["basename"] in ("", ".", "..")
    ):
        raise ValueError("basename must be a filename without directories")
    for key in ("point_size", "dpi"):
        if not np.isfinite(r[key]) or r[key] <= 0:
            raise ValueError(key + " must be positive")
    if (
        len(r["figsize_inches"]) != 2
        or not np.isfinite(r["figsize_inches"]).all()
        or min(r["figsize_inches"]) <= 0
    ):
        raise ValueError("figsize_inches must contain two positive values")
    if not np.isfinite([r["elevation_deg"], r["azimuth_deg"]]).all():
        raise ValueError("view angles must be finite")
    from matplotlib import colormaps

    colormaps.get_cmap(r["time_cmap"])
    return cfg


def resolve_inputs(cfg, base):
    values = copy.deepcopy(cfg["inputs"])
    if set(values) - {"run", "poses", "pose_provenance", "images"}:
        raise ValueError("unknown inputs options")
    for name in ("run", "poses"):
        if name not in values:
            raise ValueError("inputs requires " + name)
    files = {}
    for key in ("run", "poses", "pose_provenance"):
        if values.get(key):
            files[key] = (base / Path(values[key]).expanduser()).resolve()
    images = values.get("images")
    if images:
        if not isinstance(images, dict):
            raise ValueError("images must be a mapping")
        mode = images.get("mode", "bag")
        keys = (
            ("source_bag", "calibration", "estimator_config")
            if mode == "bag"
            else ("path",)
        )
        if mode not in ("bag", "model_rgb_npz") or set(images) - {"mode", *keys}:
            raise ValueError("images mode/options must describe bag or model_rgb_npz")
        for key in keys:
            if key not in images:
                raise ValueError("images requires " + key)
            files["images." + key] = (base / Path(images[key]).expanduser()).resolve()
    return files


def nearest_indices(reference, timestamps, tolerance):
    reference = np.asarray(reference, dtype=np.float64)
    if (
        reference.ndim != 1
        or not len(reference)
        or not np.isfinite(reference).all()
        or np.any(np.diff(reference) <= 0)
    ):
        raise ValueError(
            "association reference timestamps must be finite and increasing"
        )
    right = np.searchsorted(reference, timestamps).clip(0, len(reference) - 1)
    left = (right - 1).clip(0, len(reference) - 1)
    indices = np.where(
        abs(reference[left] - timestamps) <= abs(reference[right] - timestamps),
        left,
        right,
    )
    valid = abs(reference[indices] - timestamps) <= tolerance
    return indices, valid


def camera_arrays(poses, timestamps, intrinsics, cameras, tolerance):
    """Keep camera-to-world poses with their own matched Depth-grid intrinsics.

    Glyph availability is independent of point filtering and sampling. Cameras
    without a matching Depth record are excluded because their intrinsics are
    unavailable; the manifest reports the number available and selected.
    """
    timestamps = np.asarray(timestamps)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    cameras = np.asarray(cameras, dtype=np.float64)
    if intrinsics.shape != (len(timestamps), 3, 3) or cameras.shape != (
        len(timestamps),
        4,
        4,
    ):
        raise ValueError("camera frame intrinsics/pose shape mismatch")
    # Depth published late (such as an initialization-window frame) may be out of
    # file order; associate on a stable sorted view and keep file indices.
    order = np.argsort(timestamps, kind="stable")
    sorted_indices, matched = nearest_indices(
        timestamps[order], poses["timestamps_camera"], tolerance
    )
    depth_indices = order[sorted_indices]
    if not matched.any():
        raise ValueError("no camera frames match recorded Depth timestamps")
    indices = depth_indices[matched]
    selected_poses = np.asarray(poses["T_vio"])[matched]
    if not np.allclose(cameras[indices], selected_poses, rtol=0, atol=1e-10):
        raise ValueError("camera frame poses differ from recorded Depth poses")
    return {
        "camera_poses": selected_poses,
        "camera_intrinsics": intrinsics[indices],
        "camera_timestamps": poses["timestamps_camera"][matched],
        "camera_prediction_indices": poses["model_indices"][matched],
    }


def ensure_cached_camera_arrays(arrays, metadata, tolerance):
    """Upgrade an old cache in memory using verified pose/intrinsics metadata.

    No Depth values or original camera images are read. New cloud caches store
    these arrays directly and need no source inputs for camera-frame rerenders.
    """
    keys = (
        "camera_poses",
        "camera_intrinsics",
        "camera_timestamps",
        "camera_prediction_indices",
    )
    if all(key in arrays for key in keys):
        return "cloud_cache"
    paths = {}
    for key in ("poses", "run"):
        identity = metadata["inputs"][key]
        path = Path(identity["path"])
        if not path.is_file():
            raise ValueError(
                "old cache has no camera poses/intrinsics; restore its {} input "
                "or select camera_style: none".format(key)
            )
        if sha256_file(path) != identity["sha256"]:
            raise ValueError(
                "camera frame {} input hash differs from cache".format(key)
            )
        paths[key] = path
    with np.load(paths["poses"], allow_pickle=False) as source:
        poses = {key: source[key] for key in source.files}
    validate_pose_sidecar(poses)
    if not np.array_equal(
        poses["timestamps_camera"], arrays["trajectory_times"]
    ) or not np.array_equal(poses["T_vio"][:, :3, 3], arrays["trajectory"]):
        raise ValueError("camera frame pose timeline differs from cached trajectory")
    with h5py.File(paths["run"], "r") as h5:
        rec = h5["reconstruction"]
        arrays.update(
            camera_arrays(
                poses,
                rec["timestamp_camera"][:],
                rec["intrinsics"][:],
                rec["T_G_C"][:],
                tolerance,
            )
        )
    return "verified_pose_sidecar_and_run_metadata"


def make_camera_overlay(arrays, geometry, rendering):
    if rendering["camera_style"] == "none":
        return camera_frames.camera_segments(None, None, None, rendering)
    return camera_frames.camera_segments(
        arrays["camera_poses"],
        arrays["camera_intrinsics"],
        geometry["depth_grid"],
        rendering,
        timestamps=arrays["camera_timestamps"],
    )


def frame_points(depth, intrinsics, pose, scale, sampling, confidence=None):
    """Return evaluator-equivalent XYZ with its exact surviving source pixels."""
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("Depth must be H x W")
    k = np.asarray(intrinsics, dtype=np.float64)
    if k.shape != (3, 3) or not np.isfinite(k).all() or abs(np.linalg.det(k)) < 1e-12:
        raise ValueError("invalid intrinsics")
    validate_rigid_transform(pose, "T_G_C")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    rows, cols = np.mgrid[
        0 : depth.shape[0] : sampling["pixel_stride"],
        0 : depth.shape[1] : sampling["pixel_stride"],
    ]
    z = depth[rows, cols]
    valid = np.isfinite(z) & (z > sampling["depth_min_model"])
    if confidence is not None:
        confidence = np.asarray(confidence)
        if confidence.shape != depth.shape:
            raise ValueError("confidence grid differs from Depth")
        c = confidence[rows, cols]
        valid &= np.isfinite(c)
        if sampling["confidence_min"] is not None:
            valid &= c >= sampling["confidence_min"]
    elif sampling["confidence_min"] is not None:
        raise ValueError("confidence_min requested but confidence is absent")
    if sampling["depth_max_m"] is not None:
        valid &= scale * z < sampling["depth_max_m"]
    rows, cols, z = rows[valid], cols[valid], z[valid]
    rays = np.stack((cols, rows, np.ones(len(rows))), axis=1) @ np.linalg.inv(k).T
    points = materialize(rays, z, scale, pose)
    if not np.isfinite(points).all():
        raise ValueError("nonfinite reconstructed XYZ")
    return points, rows.astype(np.int32), cols.astype(np.int32)


def select_points(arrays, maximum, voxel_size):
    """Keep the lowest random priorities, then the first point in each voxel."""
    ids = np.arange(len(arrays["points"]))
    if len(ids) > maximum:
        ids = np.sort(np.argpartition(arrays["priority"], maximum - 1)[:maximum])
    if voxel_size > 0 and len(ids):
        with np.errstate(over="ignore", invalid="ignore"):
            keys = np.floor(arrays["points"][ids].astype(np.float64) / voxel_size)
        if (
            not np.isfinite(keys).all()
            or np.any(keys >= float(2**63))
            or np.any(keys < -float(2**63))
        ):
            raise ValueError(
                "voxel indices exceed int64 range; check geometry and voxel size"
            )
        keys = keys.astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        ids = ids[np.sort(first)]
    return {key: value[ids] for key, value in arrays.items()}


def collect_geometry(cfg, files):
    with np.load(files["poses"], allow_pickle=False) as handle:
        poses = {key: handle[key] for key in handle.files}
    validate_pose_sidecar(poses)
    scale_source(cfg["scale"])
    hold_previous = hold_previous_configured(cfg["scale"])
    sampling = cfg["sampling"]
    tolerance = cfg["scale"]["timestamp_tolerance_s"]
    random = np.random.default_rng(sampling["seed"])
    chunks, buffered, frames = [], 0, []
    with h5py.File(files["run"], "r") as h5:
        name = h5.attrs.get("schema_name")
        if isinstance(name, bytes):
            name = name.decode()
        if name != "vistream.run" or int(h5.attrs.get("schema_version", -1)) != 1:
            raise ValueError("expected vistream.run v1")
        # Each Depth row keeps the scale the estimator published for it.
        frame_scales, policy = runtime_frame_scales(h5, hold_previous)
        held = runtime_held_rows(h5, frame_scales)
        check_runtime_configuration(cfg["scale"], policy)
        history = runtime_scale_history(h5)
        rec, track = h5["reconstruction"], h5["tracking"]
        # A sidecar from a different trajectory cannot silently supply scale.
        ti, match = nearest_indices(
            track["timestamp_camera"][:], poses["timestamps_camera"], tolerance
        )
        if not match.all() or not np.allclose(
            track["T_G_C"][:][ti], poses["T_vio"], atol=1e-10, rtol=0
        ):
            raise ValueError(
                "pose sidecar does not match this run's tracking camera poses"
            )
        if (
            "evaluation_eligible" in track
            and not track["evaluation_eligible"][:].astype(bool)[ti].all()
        ):
            raise ValueError("pose sidecar includes ineligible tracking poses")
        depth = rec["depth_model"]
        times, intrinsics, cameras = (
            rec["timestamp_camera"][:],
            rec["intrinsics"][:],
            rec["T_G_C"][:],
        )
        if depth.ndim != 3 or not np.isfinite(times).all() or len(times) != len(depth):
            raise ValueError("invalid reconstruction timeline/Depth shape")
        if intrinsics.shape != (len(times), 3, 3) or cameras.shape != (
            len(times),
            4,
            4,
        ):
            raise ValueError("reconstruction pose/intrinsics shape mismatch")
        if len(np.unique(times)) != len(times):
            raise ValueError("Depth timestamps must be distinct within the selected run")
        prediction_ids, matched = nearest_indices(
            poses["timestamps_camera"], times, tolerance
        )
        accepted = (
            rec["accepted"][:].astype(bool)
            if "accepted" in rec
            else np.ones(len(times), dtype=bool)
        )
        if accepted.shape != times.shape:
            raise ValueError(
                "reconstruction accepted mask must match Depth frame count"
            )
        supported = matched & accepted & np.isfinite(frame_scales)
        selected = np.flatnonzero(supported)[:: sampling["frame_stride"]]
        # Unmatched frames may be out of order; rendered frames feed time-ordered
        # image association.
        if np.any(np.diff(times[selected]) <= 0):
            raise ValueError("rendered Depth timestamps must be increasing")
        confidence = rec.get("confidence")
        if confidence is not None and confidence.shape != depth.shape:
            raise ValueError("confidence grid differs from Depth")
        for frame in selected:
            prediction = prediction_ids[frame]
            if not np.allclose(
                cameras[frame], poses["T_vio"][prediction], atol=1e-10, rtol=0
            ):
                raise ValueError("Depth camera pose differs from the scale timeline")
            scale = frame_scales[frame]
            points, rows, cols = frame_points(
                depth[frame],
                intrinsics[frame],
                cameras[frame],
                scale,
                sampling,
                None if confidence is None else confidence[frame],
            )
            frames.append(
                {
                    "frame_index": int(frame),
                    "prediction_index": int(poses["model_indices"][prediction]),
                    "timestamp_camera": float(times[frame]),
                    "scale": float(scale),
                    "valid_pixels": len(points),
                }
            )
            if hold_previous and held[frame]:
                frames[-1]["scale_held"] = True
            if not len(points):
                continue
            chunk = {
                "points": points,
                "pixel_rows": rows,
                "pixel_columns": cols,
                "frame_indices": np.full(len(points), frame, dtype=np.int32),
                "timestamps_camera": np.full(len(points), times[frame]),
                "scales": np.full(len(points), scale),
                "priority": random.random(len(points)),
            }
            chunks.append(chunk)
            buffered += len(points)
            if buffered > 2 * sampling["max_points"]:
                combined = {
                    key: np.concatenate([c[key] for c in chunks]) for key in chunk
                }
                chunks = [select_points(combined, sampling["max_points"], 0)]
                buffered = len(chunks[0]["points"])
        if not chunks:
            raise ValueError("no supported initialized Depth points survive filtering")
        arrays = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
        arrays = select_points(arrays, sampling["max_points"], sampling["voxel_size_m"])
        arrays.pop("priority")
        arrays.update(camera_arrays(poses, times, intrinsics, cameras, tolerance))
        arrays["trajectory"] = poses["T_vio"][:, :3, 3]
        arrays["trajectory_times"] = poses["timestamps_camera"]
        arrays["time_range"] = np.array(
            [poses["timestamps_camera"][0], poses["timestamps_camera"][-1]]
        )
        geometry = {
            "depth_grid": list(depth.shape[1:]),
            "depth_frames": len(depth),
            "rejected_depth_frames": int((~accepted).sum()),
            "matched_depth_frames": int(matched.sum()),
            "initialized_depth_frames": int(supported.sum()),
            "selected_depth_frames": len(selected),
            "valid_pixels_before_sampling": sum(f["valid_pixels"] for f in frames),
            "points": len(arrays["points"]),
            "sample_order": "uniform priority cap, then first-point voxel selection",
            "gt_used": False,
            "scale_source": SCALE_SOURCE_LABEL,
            "coordinate_frame": "G",
            "units": "m",
            "scale_policy": policy,
        }
        if hold_previous:
            geometry["scale_held_depth_frames"] = int(held[selected].sum())
    return arrays, geometry, history, frames, intrinsics


def colorize_original(cfg, files, arrays, geometry, intrinsics):
    images = cfg["inputs"].get("images")
    if not images:
        if cfg["rendering"]["color_source"] == "camera":
            raise ValueError(
                "camera color requires inputs.images; provide original images or explicitly select time"
            )
        return None, {"source": "unavailable; time-only cache"}
    colors = np.empty((len(arrays["points"]), 3), dtype=np.uint8)
    frame_ids = np.unique(arrays["frame_indices"])
    if images.get("mode", "bag") == "model_rgb_npz":
        with np.load(files["images.path"], allow_pickle=False) as data:
            rgb, stamps, image_k = (
                data["rgb"],
                data["timestamps_camera"],
                data["intrinsics"],
            )
            if (
                rgb.dtype != np.uint8
                or rgb.ndim != 4
                or rgb.shape[0] != len(stamps)
                or rgb.shape[1:] != (*geometry["depth_grid"], 3)
            ):
                raise ValueError(
                    "model RGB archive must contain uint8 F x H x W x 3 on the Depth grid"
                )
            if image_k.shape == (3, 3):
                image_k = np.broadcast_to(image_k, (len(stamps), 3, 3))
            if image_k.shape != (len(stamps), 3, 3):
                raise ValueError("model RGB archive intrinsics shape mismatch")
            for frame in frame_ids:
                ids = np.flatnonzero(arrays["frame_indices"] == frame)
                idx, valid = nearest_indices(
                    stamps,
                    arrays["timestamps_camera"][ids[:1]],
                    cfg["scale"]["timestamp_tolerance_s"],
                )
                if not valid.all() or not np.allclose(
                    image_k[idx[0]], intrinsics[frame], rtol=0, atol=1e-5
                ):
                    raise ValueError("RGB timestamp/intrinsics do not match Depth")
                colors[ids] = rgb[
                    idx[0], arrays["pixel_rows"][ids], arrays["pixel_columns"][ids]
                ]
        return colors, {"source": "timestamped RGB already on model pixel grid"}
    plan = preprocess.make_image_preprocess_plan(
        files["images.calibration"], files["images.estimator_config"]
    )
    if list(plan.output_roi[2:][::-1]) != geometry["depth_grid"]:
        raise ValueError(
            "original camera preprocessing does not reproduce the Depth grid"
        )
    expected = np.array(
        [
            [plan.output_intrinsics[0], 0, plan.output_intrinsics[2]],
            [0, plan.output_intrinsics[1], plan.output_intrinsics[3]],
            [0, 0, 1],
        ]
    )
    if not np.allclose(intrinsics[frame_ids], expected, rtol=0, atol=1e-4):
        raise ValueError(
            "original camera preprocessing intrinsics differ from recorded model intrinsics"
        )
    groups = [np.flatnonzero(arrays["frame_indices"] == frame) for frame in frame_ids]
    samples = [
        SimpleNamespace(
            timestamp=float(arrays["timestamps_camera"][ids[0]]),
            pixel_rows=arrays["pixel_rows"][ids],
            pixel_columns=arrays["pixel_columns"][ids],
        )
        for ids in groups
    ]
    sampled, metadata = preprocess.load_original_camera_colors(
        files["images.source_bag"], plan, samples
    )
    colors[np.concatenate(groups)] = sampled
    return colors, metadata


def point_colors(arrays, rendering):
    from matplotlib import colormaps, colors

    if rendering["color_source"] == "camera":
        if "rgb" not in arrays:
            raise ValueError("cache has no original RGB; rebuild with inputs.images")
        return arrays["rgb"]
    start, end = arrays["time_range"]
    normalized = colors.Normalize(0, max(float(end - start), 1e-9))(
        arrays["timestamps_camera"] - start
    )
    return np.rint(
        colormaps.get_cmap(rendering["time_cmap"])(normalized)[:, :3] * 255
    ).astype(np.uint8)


def project_points(points, azimuth_deg, elevation_deg):
    """Rigid orthographic camera basis: screen horizontal, vertical, near depth."""
    azimuth, elevation = np.deg2rad([azimuth_deg, elevation_deg])
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    up = np.array(
        [
            -np.sin(elevation) * np.cos(azimuth),
            -np.sin(elevation) * np.sin(azimuth),
            np.cos(elevation),
        ]
    )
    return np.asarray(points) @ np.column_stack((right, up, np.cross(right, up)))


def render(arrays, rendering, output, camera_overlay, scale_note=PLY_SCALE_NOTE):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    from matplotlib.collections import LineCollection

    colors_rgb = point_colors(arrays, rendering)
    with plt.rc_context(
        {
            "font.family": rendering["font_family"],
            "font.size": 11,
            "figure.facecolor": "white",
        }
    ):
        fig, ax = plt.subplots(figsize=rendering["figsize_inches"])
        projected = project_points(
            arrays["points"], rendering["azimuth_deg"], rendering["elevation_deg"]
        )
        order = np.argsort(projected[:, 2], kind="stable")
        ax.scatter(
            *projected[order, :2].T,
            c=colors_rgb[order] / 255.0,
            s=rendering["point_size"],
            linewidths=0,
            rasterized=True,
        )
        if rendering["show_trajectory"]:
            trajectory = project_points(
                arrays["trajectory"],
                rendering["azimuth_deg"],
                rendering["elevation_deg"],
            )
            ax.plot(*trajectory[:, :2].T, color="#e86e13", linewidth=1.4)
        if len(camera_overlay["segments"]):
            segments = project_points(
                camera_overlay["segments"],
                rendering["azimuth_deg"],
                rendering["elevation_deg"],
            )[:, :, :2]
            ax.add_collection(
                LineCollection(
                    segments,
                    colors=camera_overlay["colors"],
                    linewidths=rendering["camera_linewidth"],
                    alpha=rendering["camera_alpha"],
                    zorder=4,
                )
            )
            ax.update_datalim(segments.reshape(-1, 2))
            ax.autoscale_view()
        ax.set_aspect("equal")
        ax.margins(0.025)
        if rendering["show_axes"]:
            ax.set(xlabel="View horizontal (m)", ylabel="View vertical (m)")
        else:
            ax.set_axis_off()
        ax.set_title(rendering["title"], pad=3)
        if rendering["color_source"] == "time":
            duration = float(np.diff(arrays["time_range"])[0])
            bar = cm.ScalarMappable(
                norm=colors.Normalize(0, max(duration, 1e-9)),
                cmap=rendering["time_cmap"],
            )
            fig.colorbar(
                bar, ax=ax, shrink=0.55, pad=0.01, label="Acquisition time (s)"
            )
        if camera_overlay["camera_time_range"] is not None:
            start, end = camera_overlay["camera_time_range"]
            camera_bar = cm.ScalarMappable(
                norm=colors.Normalize(0, max(end - start, 1e-9)),
                cmap=rendering["camera_time_cmap"],
            )
            fig.colorbar(
                camera_bar, ax=ax, shrink=0.55, pad=0.01, label="Camera time (s)"
            )
        fig.tight_layout(pad=0.3)
        path = output / (rendering["basename"] + ".png")
        fig.savefig(path, dpi=rendering["dpi"], facecolor="white")
        plt.close(fig)
    ply = output / (rendering["basename"] + ".ply")
    preprocess.write_binary_ply(
        ply,
        arrays["points"],
        colors_rgb,
        arrays["timestamps_camera"] - arrays["time_range"][0],
        [
            "VIStream G; meters; " + scale_note,
            "color_source=" + rendering["color_source"],
        ],
    )
    return {path.name: sha256_file(path), ply.name: sha256_file(ply)}


def write_csv(path, rows):
    if not rows:
        return
    # Rows may carry optional keys (scale_held only on held frames): the header is every key, in first-seen order.
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    cfg = configuration(args.config)
    base = (args.base_dir or args.config.resolve().parent).expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    basename = cfg["rendering"]["basename"]
    destinations = [
        output / (basename + suffix)
        for suffix in (".png", ".ply", ".json", ".effective.yaml")
    ]
    if cfg["rendering"]["camera_style"] != "none":
        destinations.append(output / (basename + ".cameras.json"))
    if not args.cache:
        destinations += [
            output / "cloud.npz",
            output / "scale_history.csv",
            output / "frames.csv",
        ]
    if any(path.exists() for path in destinations):
        raise ValueError(
            "output files already exist; choose a new output directory or basename"
        )
    geometry_cfg = {key: cfg[key] for key in ("inputs", "scale", "sampling")}
    if args.cache:
        with np.load(args.cache, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata_json"]))
            arrays = {
                key: stored[key] for key in stored.files if key != "metadata_json"
            }
        if metadata["geometry_config"] != geometry_cfg:
            raise ValueError(
                "cache geometry/input configuration differs; rebuild instead of rerendering"
            )
        requested_paths = {
            key: str(path) for key, path in resolve_inputs(cfg, base).items()
        }
        cached_paths = {key: item["path"] for key, item in metadata["inputs"].items()}
        if requested_paths != cached_paths:
            raise ValueError(
                "cache input paths differ from the requested base directory"
            )
        cache = args.cache.resolve()
    else:
        files = resolve_inputs(cfg, base)
        source_paths = [
            Path(__file__).with_name(name)
            for name in (
                Path(__file__).name,
                "vistream_pose_scale.py",
                "vistream_camera_frames.py",
                "vistream_image_preprocess.py",
            )
        ]
        source_hashes = {path.name: sha256_file(path) for path in source_paths}
        print("Verifying saved inputs...", flush=True)
        hashes = {name: sha256_file(path) for name, path in files.items()}
        if "pose_provenance" in files:
            provenance = json.loads(files["pose_provenance"].read_text())
            if (
                hashes["poses"] != provenance["output_sha256"]
                or hashes["run"] != provenance["inputs"]["run.vistream.h5"]
            ):
                raise ValueError(
                    "pose sidecar/run hashes differ from recorded provenance"
                )
        print("Materializing pose-scale Depth...", flush=True)
        arrays, geometry, history, frames, intrinsics = collect_geometry(cfg, files)
        print(
            "Associating original colors for {} sampled points...".format(
                len(arrays["points"])
            ),
            flush=True,
        )
        rgb, rgb_metadata = colorize_original(cfg, files, arrays, geometry, intrinsics)
        if rgb is not None:
            arrays["rgb"] = rgb
        if source_hashes != {path.name: sha256_file(path) for path in source_paths}:
            raise ValueError(
                "visualization source changed during materialization; rerun from a fixed revision"
            )
        environment = {
            "python": platform.python_version(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "scipy", "h5py", "matplotlib", "PyYAML")
            },
            "opencv": getattr(sys.modules.get("cv2"), "__version__", None),
        }
        metadata = {
            "geometry_config": geometry_cfg,
            "geometry": geometry,
            "colors": rgb_metadata,
            "environment": environment,
            "inputs": {
                key: {"path": str(path), "sha256": hashes[key]}
                for key, path in files.items()
            },
            "source_sha256": source_hashes,
        }
        cache = output / "cloud.npz"
        np.savez_compressed(
            cache, **arrays, metadata_json=json.dumps(metadata, sort_keys=True)
        )
        write_csv(output / "scale_history.csv", history)
        write_csv(output / "frames.csv", frames)
    camera_source = "disabled"
    if cfg["rendering"]["camera_style"] != "none":
        camera_source = ensure_cached_camera_arrays(
            arrays, metadata, cfg["scale"]["timestamp_tolerance_s"]
        )
    overlay = make_camera_overlay(arrays, metadata["geometry"], cfg["rendering"])
    selected = overlay["pose_indices"]
    camera_manifest = {
        "style": cfg["rendering"]["camera_style"],
        "source": camera_source,
        "available_poses": len(arrays.get("camera_poses", [])),
        "selected_poses": len(selected),
        "segments": len(overlay["segments"]),
        "convention": "T_G_C; camera +X right, +Y down, +Z forward",
        "units": "m",
        "cloud_scale_applied": False,
        "visibility": "wireframes drawn over points for visibility; no occlusion claim",
        "helper_sha256": sha256_file(Path(camera_frames.__file__)),
    }
    camera_manifest["color_source"] = cfg["rendering"]["camera_color_source"]
    if overlay["camera_time_range"] is not None:
        start, end = overlay["camera_time_range"]
        camera_manifest.update(
            {
                "time_color_origin_camera_s": float(start),
                "time_color_duration_s": float(end - start),
                "time_cmap": cfg["rendering"]["camera_time_cmap"],
            }
        )
    assets = render(arrays, cfg["rendering"], output, overlay)
    if len(selected):
        cameras_path = output / (basename + ".cameras.json")
        camera_export = dict(camera_manifest)
        camera_export.update(
            {
                "settings": {
                    key: cfg["rendering"][key] for key in camera_frames.DEFAULTS
                },
                "depth_grid": metadata["geometry"]["depth_grid"],
                "prediction_indices": arrays["camera_prediction_indices"][
                    selected
                ].tolist(),
                "timestamps_camera": arrays["camera_timestamps"][selected].tolist(),
                "T_G_C": arrays["camera_poses"][selected].tolist(),
                "intrinsics": arrays["camera_intrinsics"][selected].tolist(),
            }
        )
        write_json_atomic(cameras_path, camera_export)
        assets[cameras_path.name] = sha256_file(cameras_path)
    effective = output / (basename + ".effective.yaml")
    effective.write_text(yaml.safe_dump(cfg, sort_keys=False))
    manifest = {
        "schema_name": "vistream.pointcloud-figure",
        "schema_version": 1,
        "geometry": metadata["geometry"],
        "colors": metadata["colors"],
        "cache": {"path": str(cache), "sha256": sha256_file(cache)},
        "inputs": metadata["inputs"],
        "materializer_sha256": metadata["source_sha256"],
        "renderer_sha256": sha256_file(Path(__file__)),
        "rendering": cfg["rendering"],
        "camera_frames": camera_manifest,
        "environment": metadata.get("environment"),
        "time_color_origin_camera_s": float(arrays["time_range"][0]),
        "time_color_duration_s": float(np.diff(arrays["time_range"])[0]),
        "projection": "orthographic; metric camera basis from configured azimuth/elevation; full extents",
        "effective_config_sha256": sha256_file(effective),
        "outputs": assets,
        "archived_emitted_poses": True,
        "live_same_snapshot_validated": False,
    }
    write_json_atomic(output / (basename + ".json"), manifest)
    print(
        "Rendered {} points: {}".format(
            len(arrays["points"]), output / (basename + ".png")
        )
    )
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--base-dir",
        type=Path,
        help="resolve input paths here instead of beside the YAML",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="rerender existing cloud.npz; geometry options must match",
    )
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(2, "error: {}\n".format(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
