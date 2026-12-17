#!/usr/bin/env python3
"""Interactively inspect a frozen VIStream RGB point cloud and camera frames.

The native figure manifest and its hash-verified sibling PLY/camera JSON are
inputs. Optional fixed-scale display also needs the sibling cloud cache.
An optional RGB override binds replacement colors to the original point order.
Original bags, HDF5, ROS, and estimator execution are not needed.
The server binds localhost by default for use through an SSH port forward.
"""

import argparse
import hashlib
import html
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

import vistream_camera_frames as camera_frames


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_assets(manifest_path):
    """Select and verify the PLY and optional cameras JSON inside one directory."""
    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema_name") != "vistream.pointcloud-figure"
        or manifest.get("schema_version") != 1
    ):
        raise ValueError("expected a native vistream.pointcloud-figure v1 manifest")
    if (
        manifest.get("geometry", {}).get("coordinate_frame") != "G"
        or manifest.get("geometry", {}).get("units") != "m"
    ):
        raise ValueError("preview requires metric point coordinates in VIStream G")
    if manifest.get("rendering", {}).get("color_source") != "camera":
        raise ValueError("preview requires the original-camera RGB point-cloud export")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("manifest.outputs must map filenames to SHA-256 hashes")
    selected = {}
    for name, expected in outputs.items():
        if (
            not isinstance(name, str)
            or name in ("", ".", "..")
            or Path(name).name != name
            or "\\" in name
        ):
            raise ValueError("manifest output names must be sibling basenames")
        if (
            not isinstance(expected, str)
            or re.fullmatch(r"[a-fA-F0-9]{64}", expected) is None
        ):
            raise ValueError("manifest output SHA-256 is invalid: " + name)
        kind = (
            "cameras"
            if name.endswith(".cameras.json")
            else "ply" if name.endswith(".ply") else None
        )
        if kind is None:
            continue
        if kind in selected:
            raise ValueError("manifest contains more than one " + kind + " output")
        path = (manifest_path.parent / name).resolve()
        if path.parent != manifest_path.parent:
            raise ValueError("manifest output resolves outside its directory")
        if sha256(path) != expected.lower():
            raise ValueError("SHA-256 mismatch for " + name)
        selected[kind] = path
    if "ply" not in selected:
        raise ValueError("manifest has no PLY output")
    if (
        manifest.get("camera_frames", {}).get("selected_poses", 0)
        and "cameras" not in selected
    ):
        raise ValueError(
            "manifest declares camera frames but has no cameras JSON output"
        )
    return manifest, selected


def reconstruct_cameras(record):
    """Recover the saved, already selected camera glyphs without selecting twice."""
    if record.get("units") != "m" or record.get("cloud_scale_applied") is not False:
        raise ValueError(
            "camera JSON must contain metric poses without cloud-scale application"
        )
    if not str(record.get("convention", "")).startswith("T_G_C;"):
        raise ValueError("camera JSON must declare camera-to-G T_G_C poses")
    poses = np.asarray(record["T_G_C"], dtype=np.float64)
    intrinsics = np.asarray(record["intrinsics"], dtype=np.float64)
    timestamps = np.asarray(record["timestamps_camera"], dtype=np.float64)
    if record.get("selected_poses") != len(poses):
        raise ValueError("camera JSON selected count differs from its pose array")
    settings = camera_frames.validate_settings(record["settings"])
    # The export already applied its configured stride. Reapplying it here
    # would turn the current 124 camera frames into only about 14.
    settings["camera_stride"] = 1
    overlay = camera_frames.camera_segments(
        poses, intrinsics, record["depth_grid"], settings, timestamps
    )
    if overlay["camera_time_range"] is not None:
        start = float(record["time_color_origin_camera_s"])
        duration = float(record["time_color_duration_s"])
        if (
            not np.isfinite([start, duration]).all()
            or duration < 0
            or not np.allclose(
                overlay["camera_time_range"],
                [start, start + duration],
                atol=1e-6,
                rtol=0,
            )
        ):
            raise ValueError(
                "saved camera time range differs from exported endpoint timestamps"
            )
    if record.get("segments") != len(overlay["segments"]):
        raise ValueError("reconstructed camera segments differ from the saved count")
    axes_settings = dict(settings, camera_style="axes", camera_color_source="fixed")
    axes = camera_frames.camera_segments(poses, None, None, axes_settings)
    return overlay, axes, settings


PLY_SCALAR_FORMATS = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "long": "i8",
    "int64": "i8",
    "ulong": "u8",
    "uint64": "u8",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def _read_ply(path):
    """Read finite XYZ and optional RGB from a scalar-vertex PLY, NumPy only.

    Returns an object with ``positions`` (N, 3) float32 and ``rgb`` (N, 3)
    uint8 or None. Non-finite vertices are dropped; float colors in [0, 1]
    are scaled to 8 bits.
    """
    input_path = Path(path).expanduser().resolve()
    with input_path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError("{} is not a PLY file".format(input_path))
        file_format = None
        vertex_count = None
        current_element = None
        vertex_properties = []
        while True:
            raw_line = stream.readline()
            if not raw_line:
                raise ValueError("PLY header is missing end_header")
            try:
                line = raw_line.decode("ascii").strip()
            except UnicodeDecodeError as error:
                raise ValueError("PLY header must be ASCII") from error
            if not line or line.startswith("comment") or line.startswith("obj_info"):
                continue
            tokens = line.split()
            if tokens[0] == "format" and len(tokens) >= 2:
                file_format = tokens[1]
            elif tokens[0] == "element" and len(tokens) == 3:
                current_element = tokens[1]
                if current_element == "vertex":
                    vertex_count = int(tokens[2])
                    if vertex_count < 0:
                        raise ValueError("PLY vertex count must be non-negative")
            elif tokens[0] == "property" and current_element == "vertex":
                if len(tokens) != 3 or tokens[1] == "list":
                    raise ValueError("PLY vertex list properties are unsupported")
                scalar_format = PLY_SCALAR_FORMATS.get(tokens[1].lower())
                if scalar_format is None:
                    raise ValueError("unsupported PLY scalar type '{}'".format(tokens[1]))
                vertex_properties.append((tokens[2], scalar_format))
            elif tokens[0] == "end_header":
                break
        if file_format not in ("ascii", "binary_little_endian", "binary_big_endian"):
            raise ValueError("unsupported PLY format '{}'".format(file_format))
        if vertex_count is None or not vertex_properties:
            raise ValueError("PLY has no scalar vertex element")
        endian = ">" if file_format == "binary_big_endian" else "<"
        dtype = np.dtype(
            [
                (name, fmt if np.dtype(fmt).itemsize == 1 else endian + fmt)
                for name, fmt in vertex_properties
            ]
        )
        if file_format == "ascii":
            vertices = np.atleast_1d(np.loadtxt(stream, dtype=dtype, max_rows=vertex_count))
        elif vertex_count == 0:
            vertices = np.empty((0,), dtype=dtype)
        else:
            vertices = np.fromfile(stream, dtype=dtype, count=vertex_count)
        if len(vertices) != vertex_count:
            raise ValueError(
                "PLY contains {} of {} declared vertices".format(len(vertices), vertex_count)
            )

    names = {name.lower(): name for name in vertices.dtype.names or ()}
    if not {"x", "y", "z"}.issubset(names):
        raise ValueError("PLY vertices must contain x, y, and z")
    positions = np.column_stack(
        (vertices[names["x"]], vertices[names["y"]], vertices[names["z"]])
    ).astype(np.float32, copy=False)
    rgb = None
    if {"red", "green", "blue"}.issubset(names):
        raw_rgb = np.column_stack(
            (vertices[names["red"]], vertices[names["green"]], vertices[names["blue"]])
        )
        if np.issubdtype(raw_rgb.dtype, np.floating) and raw_rgb.size and np.nanmax(raw_rgb) <= 1.0:
            raw_rgb = raw_rgb * 255.0
        rgb = np.rint(np.clip(raw_rgb, 0.0, 255.0)).astype(np.uint8)
    finite = np.isfinite(positions).all(axis=1)
    return SimpleNamespace(
        positions=positions[finite],
        rgb=None if rgb is None else rgb[finite],
    )


def line_colors(colors):
    """Viser needs an RGB value for both endpoints of every line segment."""
    from matplotlib.colors import to_rgb

    rgb = np.rint(255 * np.array([to_rgb(color) for color in colors])).astype(np.uint8)
    return np.repeat(rgb[:, None, :], 2, axis=1)


def fixed_scale_points(manifest_path, manifest, points, rgb, camera_record, scale):
    """Rescale frozen points about their own metric camera centers, in memory.

    The original point selection, colors, poses, and saved artifacts remain
    unchanged. This is a display diagnostic: depth limits and voxel selection
    are not reapplied after changing the scale.
    """
    if isinstance(scale, (bool, np.bool_)) or not np.isscalar(scale):
        raise ValueError("fixed-scale must be finite and positive")
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("fixed-scale must be finite and positive")
    directory = Path(manifest_path).expanduser().resolve().parent
    cache = manifest.get("cache", {})
    if not isinstance(cache, dict) or not isinstance(cache.get("path"), str):
        raise ValueError("fixed-scale display requires manifest.cache.path and sha256")
    cache_path = Path(cache["path"]).expanduser()
    cache_path = (directory / cache_path).resolve()
    if cache_path.parent != directory:
        raise ValueError("fixed-scale cache must resolve to a sibling of the manifest")
    expected = cache.get("sha256")
    if (
        not isinstance(expected, str)
        or re.fullmatch(r"[a-fA-F0-9]{64}", expected) is None
    ):
        raise ValueError("fixed-scale cache SHA-256 is invalid")
    if sha256(cache_path) != expected.lower():
        raise ValueError("SHA-256 mismatch for fixed-scale cache")
    count = len(points)
    with np.load(cache_path, allow_pickle=False) as saved:
        if not np.array_equal(saved["points"], points) or not np.array_equal(
            saved["rgb"], rgb
        ):
            raise ValueError(
                "fixed-scale cache XYZ/RGB must exactly equal the loaded PLY"
            )
        scales = np.asarray(saved["scales"], dtype=np.float64)
        times = np.asarray(saved["timestamps_camera"], dtype=np.float64)
        frame_ids = saved["frame_indices"]
        poses = camera_frames._validate_poses(saved["camera_poses"])
        camera_times = np.asarray(saved["camera_timestamps"], dtype=np.float64)
    if scales.shape != (count,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError(
            "cached point scales must be finite, positive, and match point count"
        )
    if times.shape != (count,) or not np.isfinite(times).all():
        raise ValueError("cached point timestamps must be finite and match point count")
    if (
        camera_times.shape != (len(poses),)
        or not np.isfinite(camera_times).all()
        or np.any(np.diff(camera_times) <= 0)
    ):
        raise ValueError(
            "cached camera timestamps must be finite and strictly increasing"
        )

    def associate(timestamps):
        indices = np.searchsorted(camera_times, timestamps)
        if np.any(indices == len(camera_times)) or not np.array_equal(
            camera_times[indices], timestamps
        ):
            raise ValueError("timestamps must exactly match the cached camera timeline")
        return indices

    indices = associate(times)
    frame_count = manifest["geometry"].get("depth_frames")
    if (
        isinstance(frame_count, bool)
        or not isinstance(frame_count, int)
        or frame_count <= 0
        or frame_ids.shape != (count,)
        or not np.issubdtype(frame_ids.dtype, np.integer)
        or np.any(frame_ids < 0)
        or np.any(frame_ids >= frame_count)
    ):
        raise ValueError(
            "cached point frame indices must lie within the declared Depth frames"
        )
    # Repeated assignment picks a representative; the following checks require
    # every point in that Depth frame to agree, independently of point order.
    frame_camera = np.full(frame_count, -1, dtype=np.int64)
    frame_scale = np.zeros(frame_count, dtype=np.float64)
    frame_camera[frame_ids] = indices
    frame_scale[frame_ids] = scales
    if not np.array_equal(frame_camera[frame_ids], indices) or not np.array_equal(
        frame_scale[frame_ids], scales
    ):
        raise ValueError(
            "cached points in one Depth frame disagree on camera timestamp or scale"
        )
    if camera_record is not None:
        selected = associate(
            np.asarray(camera_record["timestamps_camera"], dtype=np.float64)
        )
        if not np.array_equal(
            poses[selected], np.asarray(camera_record["T_G_C"], dtype=np.float64)
        ):
            raise ValueError("cached camera poses differ from exported camera poses")
    transformed = np.empty_like(points)
    # Bound temporary memory for millions of points; every chunk is vectorized.
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, count, 262144):
            end = min(start + 262144, count)
            origins = poses[indices[start:end], :3, 3]
            transformed[start:end] = origins + (scale / scales[start:end, None]) * (
                points[start:end].astype(np.float64) - origins
            )
    if not np.isfinite(transformed).all():
        raise ValueError("fixed-scale produces non-finite float32 point coordinates")
    return transformed, {
        "mode": "fixed_scale_display_diagnostic",
        "fixed_scale": scale,
        "cache_path": str(cache_path),
        "cache_sha256": expected.lower(),
        "source_scale_range": [float(scales.min()), float(scales.max())],
        "points": count,
        "source_camera_poses": len(poses),
        "support": "frozen; depth limits and voxel selection are not reapplied",
        "formula": "p_camera + (fixed_scale / saved_point_scale) * (P_saved - p_camera)",
    }


def load_rgb_override(override_path, manifest_path, points, rgb):
    """Verify replacement colors against the native, pre-fixed-scale point order."""
    override_path = Path(override_path).expanduser().resolve()
    record = json.loads(override_path.read_text())
    if (
        not isinstance(record, dict)
        or record.get("schema_name") != "vistream.pointcloud-rgb-override"
        or type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
    ):
        raise ValueError("expected a vistream.pointcloud-rgb-override v1 JSON")
    if type(record.get("points")) is not int or record["points"] != len(points):
        raise ValueError("RGB override point count differs from the native PLY")
    label = record.get("color_label")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("RGB override color_label must be a nonempty string")

    def verify_digest(field, actual):
        expected = record.get(field)
        if (
            not isinstance(expected, str)
            or re.fullmatch(r"[a-fA-F0-9]{64}", expected) is None
        ):
            raise ValueError("RGB override " + field + " must be a SHA-256 digest")
        if expected.lower() != actual:
            raise ValueError(
                "RGB override " + field + " mismatch with the native source"
            )

    source_ids = {
        "source_manifest_sha256": sha256(Path(manifest_path).expanduser().resolve()),
        "source_xyz_sha256": hashlib.sha256(
            memoryview(np.ascontiguousarray(points, dtype="<f4")).cast("B")
        ).hexdigest(),
        "source_rgb_sha256": hashlib.sha256(
            memoryview(np.ascontiguousarray(rgb, dtype="u1")).cast("B")
        ).hexdigest(),
    }
    for field, digest in source_ids.items():
        verify_digest(field, digest)
    asset = record.get("rgb")
    if not isinstance(asset, dict) or not isinstance(asset.get("path"), str):
        raise ValueError("RGB override rgb must contain path and sha256")
    name = asset["path"]
    if name in ("", ".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError("RGB override NPY path must be a sibling basename")
    path = (override_path.parent / name).resolve()
    if path.parent != override_path.parent:
        raise ValueError("RGB override NPY resolves outside its directory")
    expected = asset.get("sha256")
    if (
        not isinstance(expected, str)
        or re.fullmatch(r"[a-fA-F0-9]{64}", expected) is None
    ):
        raise ValueError("RGB override NPY sha256 must be a SHA-256 digest")
    if sha256(path) != expected.lower():
        raise ValueError("SHA-256 mismatch for RGB override NPY")
    replacement = np.load(path, allow_pickle=False)
    if not isinstance(replacement, np.ndarray):
        if hasattr(replacement, "close"):
            replacement.close()
        raise ValueError("RGB override requires one NPY array, not an archive")
    if replacement.dtype != np.uint8 or replacement.shape != (len(points), 3):
        raise ValueError("RGB override NPY must be uint8 with shape (points, 3)")
    return replacement, {
        "mode": "rgb_override",
        "color_label": label,
        "override_path": str(override_path),
        "override_sha256": sha256(override_path),
        "rgb_path": str(path),
        "rgb_file_sha256": expected.lower(),
        "points": len(points),
        **source_ids,
    }


def load_display_mask(mask_path, manifest_path, points):
    """Verify a display-only selection against the final, fixed-scale XYZ order."""
    mask_path = Path(mask_path).expanduser().resolve()
    record = json.loads(mask_path.read_text())
    if (
        not isinstance(record, dict)
        or record.get("schema_name") != "vistream.pointcloud-display-mask"
        or type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
    ):
        raise ValueError("expected a vistream.pointcloud-display-mask v1 JSON")
    if type(record.get("points")) is not int or record["points"] != len(points):
        raise ValueError("display mask point count differs from the source cloud")
    count = record.get("retained_points")
    if type(count) is not int or not 0 < count <= len(points):
        raise ValueError("display mask retained_points must be positive and <= points")
    source_frames = record.get("source_depth_frames")
    retained_frames = record.get("retained_depth_frames")
    if (
        type(source_frames) is not int
        or not 0 < source_frames <= len(points)
        or type(retained_frames) is not int
        or not 0 < retained_frames <= min(source_frames, count)
    ):
        raise ValueError(
            "display mask frame counts must be positive and retained <= source"
        )
    label = record.get("filter_label")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("display mask filter_label must be a nonempty string")
    identities = {
        "source_manifest_sha256": sha256(Path(manifest_path).expanduser().resolve()),
        "source_display_xyz_sha256": hashlib.sha256(
            memoryview(np.ascontiguousarray(points, dtype="<f4")).cast("B")
        ).hexdigest(),
    }
    for key, actual in identities.items():
        expected = record.get(key)
        if (
            not isinstance(expected, str)
            or re.fullmatch(r"[a-fA-F0-9]{64}", expected) is None
        ):
            raise ValueError("display mask " + key + " must be a SHA-256 digest")
        if expected.lower() != actual:
            raise ValueError(
                "display mask " + key + " mismatch with the display source"
            )
    asset = record.get("mask")
    if not isinstance(asset, dict) or not isinstance(asset.get("path"), str):
        raise ValueError("display mask mask must contain path and sha256")
    name = asset["path"]
    if name in ("", ".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError("display mask NPY path must be a sibling basename")
    path = (mask_path.parent / name).resolve()
    if path.parent != mask_path.parent:
        raise ValueError("display mask NPY resolves outside its directory")
    expected = asset.get("sha256")
    if (
        not isinstance(expected, str)
        or re.fullmatch(r"[a-fA-F0-9]{64}", expected) is None
    ):
        raise ValueError("display mask NPY sha256 must be a SHA-256 digest")
    if sha256(path) != expected.lower():
        raise ValueError("SHA-256 mismatch for display mask NPY")
    mask = np.load(path, allow_pickle=False)
    if not isinstance(mask, np.ndarray):
        if hasattr(mask, "close"):
            mask.close()
        raise ValueError("display mask requires one NPY array, not an archive")
    if mask.dtype != np.bool_ or mask.shape != (len(points),):
        raise ValueError("display mask NPY must be bool with shape (points,)")
    if np.count_nonzero(mask) != count:
        raise ValueError("display mask retained_points differs from its true count")
    return mask, {
        "filter_label": label,
        "points": len(points),
        "retained_points": count,
        "source_depth_frames": source_frames,
        "retained_depth_frames": retained_frames,
        "manifest_path": str(mask_path),
        "manifest_sha256": sha256(mask_path),
        "mask_path": str(path),
        "mask_sha256": expected.lower(),
        **identities,
    }


def display_payload(scene, filtered=True):
    """Select paired XYZ/RGB in source order without changing the full scene."""
    mask = scene["filter_mask"]
    metadata = scene["filter_metadata"]
    active = filtered and mask is not None
    return {
        "points": scene["points"][mask] if active else scene["points"],
        "rgb": scene["rgb"][mask] if active else scene["rgb"],
        "displayed_points": (
            metadata["retained_points"] if active else len(scene["points"])
        ),
        "displayed_depth_frames": (
            (
                metadata["retained_depth_frames"]
                if active
                else metadata["source_depth_frames"]
            )
            if metadata is not None
            else None
        ),
    }


def load_scene(
    manifest_path,
    ply_reader=None,
    fixed_scale=None,
    rgb_override=None,
    filter_mask=None,
):
    manifest, assets = verified_assets(manifest_path)
    cloud = (ply_reader or _read_ply)(assets["ply"])
    if cloud.rgb is None or not len(cloud.positions):
        raise ValueError("point-cloud PLY must contain nonempty original RGB points")
    points = np.asarray(cloud.positions, dtype=np.float32)
    rgb = np.asarray(cloud.rgb, dtype=np.uint8)
    if not np.isfinite(points).all() or rgb.shape != points.shape:
        raise ValueError("point cloud must contain finite XYZ with corresponding RGB")
    if manifest["geometry"].get("points") != len(points):
        raise ValueError(
            "PLY point count differs from the manifest; no preview subsampling is applied"
        )
    replacement_rgb = None
    color_metadata = {
        "mode": "original_camera_rgb",
        "color_label": "Original camera RGB",
    }
    if rgb_override is not None:
        replacement_rgb, color_metadata = load_rgb_override(
            rgb_override, manifest_path, points, rgb
        )
    camera_record = None
    if "cameras" in assets:
        camera_record = json.loads(assets["cameras"].read_text())
        overlay, axes, settings = reconstruct_cameras(camera_record)
    else:
        overlay = camera_frames.camera_segments(
            None, None, None, {"camera_style": "none"}
        )
        axes, settings = overlay, camera_frames.validate_settings(
            {"camera_style": "none"}
        )
    scale_metadata = {"mode": "saved_pose_derived_per_frame"}
    if fixed_scale is not None:
        points, scale_metadata = fixed_scale_points(
            manifest_path, manifest, points, rgb, camera_record, fixed_scale
        )
    # Fixed-scale validation must first see the native RGB stored with its cache.
    if replacement_rgb is not None:
        rgb = replacement_rgb
    mask = filter_metadata = None
    if filter_mask is not None:
        mask, filter_metadata = load_display_mask(filter_mask, manifest_path, points)
    extent_points = np.concatenate(
        (points, overlay["segments"].reshape(-1, 3), axes["segments"].reshape(-1, 3))
    )
    lower, upper = extent_points.min(axis=0), extent_points.max(axis=0)
    return {
        "manifest": manifest,
        "assets": assets,
        "points": points,
        "rgb": rgb,
        "cameras": overlay,
        "axes": axes,
        "camera_settings": settings,
        "camera_record": camera_record,
        "scale_metadata": scale_metadata,
        "color_metadata": color_metadata,
        "filter_mask": mask,
        "filter_metadata": filter_metadata,
        "center": (lower + upper) / 2,
        "view_points": extent_points,
        "radius": max(float(np.linalg.norm(upper - lower) / 2), 0.1),
    }


def camera_view(center, radius, aspect=1.0, top=False, points=None):
    """Fit the actual point/line support to the perspective view with 8% padding."""
    vertical_fov = np.deg2rad(50.0)
    aspect = max(float(aspect), 0.05)
    horizontal_fov = 2 * np.arctan(np.tan(vertical_fov / 2) * aspect)
    # A tiny horizontal component keeps top-view camera up well-defined.
    direction = np.array([0.0, -1e-3, 1.0]) if top else np.array([1.0, -1.5, 1.1])
    direction /= np.linalg.norm(direction)
    if points is None:
        distance = 1.1 * radius / np.sin(min(vertical_fov, horizontal_fov) / 2)
    else:
        right = np.cross([0.0, 0.0, 1.0], direction)
        right /= np.linalg.norm(right)
        up = np.cross(direction, right)
        projected = (np.asarray(points) - center) @ np.column_stack(
            (right, up, direction)
        )
        # A point's positive camera depth is distance - projected_z. Solve
        # |x| <= depth*tan(horizontal_fov/2), and likewise for y, for every
        # cloud point and camera-line endpoint rather than fitting a sphere.
        horizontal = projected[:, 2] + 1.08 * np.abs(projected[:, 0]) / np.tan(
            horizontal_fov / 2
        )
        vertical = projected[:, 2] + 1.08 * np.abs(projected[:, 1]) / np.tan(
            vertical_fov / 2
        )
        distance = float(
            max(horizontal.max(), vertical.max(), projected[:, 2].max() + 0.02, 0.1)
        )
    return {
        "position": np.asarray(center) + distance * direction,
        "look_at": np.asarray(center),
        "up_direction": (0.0, 0.0, 1.0),
        "fov": vertical_fov,
        "near": 0.01,
        "far": max(10000.0, distance + 3 * radius),
    }


def time_legend(record):
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    if record is None or record.get("color_source") != "time":
        return ""
    duration = float(record["time_color_duration_s"])
    colors = colormaps[record["time_cmap"]](np.linspace(0, 1, 15))
    gradient = ",".join(to_hex(color) for color in colors)
    return (
        '<div style="font-size:13px">Camera acquisition time'
        '<div style="height:14px;margin-top:5px;background:linear-gradient(to right,'
        + gradient
        + ')"></div>'
        '<div style="display:flex;justify-content:space-between"><span>0 s</span><span>'
        + html.escape(format(duration, ".1f"))
        + " s</span></div></div>"
    )


def saved_camera_view(pose, intrinsics, depth_grid, aspect):
    """Inspect a recorded optical pose while retaining its complete sensor FOV.

    Viser exposes a centered vertical FOV. The smallest centered view enclosing
    all four calibrated sensor-border rays also covers off-center/skewed K and
    narrow browser viewports. This changes only the browser camera, not points.
    """
    if not np.isfinite(aspect) or aspect <= 0:
        raise ValueError("browser aspect must be finite and positive")
    pose = np.asarray(pose, dtype=np.float64)
    glyph = camera_frames.camera_segments(
        pose[None],
        intrinsics,
        depth_grid,
        {"camera_style": "frustum", "camera_size_m": 1.0, "camera_stride": 1},
    )
    rays = (glyph["segments"][:4, 1] - pose[:3, 3]) @ pose[:3, :3]
    tangents = np.abs(rays[:, :2] / rays[:, 2:])
    vertical_fov = 2 * np.arctan(
        max(tangents[:, 1].max(), tangents[:, 0].max() / aspect)
    )
    return {
        "position": pose[:3, 3].copy(),
        "look_at": pose[:3, 3] + 5.0 * pose[:3, 2],
        "up_direction": -pose[:3, 1],
        "fov": float(vertical_fov),
        "near": 0.01,
        "far": 10000.0,
    }


def serve(scene, host, port, point_size):
    import viser

    server = viser.ViserServer(host=host, port=port)
    if server.get_port() != port:
        actual_port = server.get_port()
        server.stop()
        raise OSError(
            "requested port {} unavailable (Viser chose {}); choose an explicit free port".format(
                port, actual_port
            )
        )
    server.gui.configure_theme(
        titlebar_content=None,
        control_layout="collapsible",
        dark_mode=False,
        show_logo=False,
        show_share_button=False,
    )
    server.scene.set_up_direction("+z")
    server.scene.world_axes.visible = False
    title = str(scene["manifest"].get("rendering", {}).get("title", "VIStream"))
    count = len(scene["cameras"]["pose_indices"])
    payload = display_payload(scene)

    def summary(payload):
        if scene["filter_metadata"] is None:
            counts = "{:,} RGB points · {} camera frames".format(
                len(scene["points"]), count
            )
        else:
            counts = "{:,} / {:,} RGB points · {} camera frames\n\n{} / {} Depth frames".format(
                payload["displayed_points"],
                len(scene["points"]),
                count,
                payload["displayed_depth_frames"],
                scene["filter_metadata"]["source_depth_frames"],
            )
        return "## {}\n\n{}\n\nDrag to orbit · scroll to zoom".format(title, counts)

    heading = server.gui.add_markdown(summary(payload))
    scale_metadata = scene["scale_metadata"]
    if scale_metadata["mode"] == "fixed_scale_display_diagnostic":
        server.gui.add_markdown(
            "**Fixed scale: s = {:.12g}**".format(scale_metadata["fixed_scale"])
        )
    if scene["color_metadata"]["mode"] == "rgb_override":
        server.gui.add_html(
            "<div><strong>"
            + html.escape(scene["color_metadata"]["color_label"])
            + "</strong></div>"
        )
    legend = time_legend(scene["camera_record"])
    if legend:
        server.gui.add_html(legend)
    point_slider = server.gui.add_slider(
        "Point size (m)",
        min=min(0.001, point_size),
        max=max(0.5, point_size * 2),
        step=0.001,
        initial_value=point_size,
    )
    show_cloud = server.gui.add_checkbox("Show cloud", initial_value=True)
    noise_filter = None
    if scene["filter_mask"] is not None:
        noise_filter = server.gui.add_checkbox("Filter noise", initial_value=True)
        server.gui.add_html(
            "<div>" + html.escape(scene["filter_metadata"]["filter_label"]) + "</div>"
        )
    show_cameras = server.gui.add_checkbox("Show cameras", initial_value=True)
    show_axes = server.gui.add_checkbox("Camera XYZ axes", initial_value=False)
    reset = server.gui.add_button("Reset view")
    top = server.gui.add_button("Top view")
    camera_selector = go_camera = None
    camera_labels = ()
    record = scene["camera_record"]
    if record is not None:
        timestamps = np.asarray(record["timestamps_camera"])
        origin = record.get("time_color_origin_camera_s", float(timestamps[0]))
        camera_labels = tuple(
            "{:03d} · {:.1f} s".format(index + 1, timestamp - origin)
            for index, timestamp in enumerate(timestamps)
        )
        camera_selector = server.gui.add_dropdown(
            "Camera acquisition time", camera_labels, initial_value=camera_labels[0]
        )
        go_camera = server.gui.add_button("Go to camera")
    cloud = server.scene.add_point_cloud(
        "/vistream/cloud",
        points=payload["points"],
        colors=payload["rgb"],
        point_size=point_size,
        point_shape="circle",
        point_shading="flat",
        precision="float32",
    )
    frames = axes = None
    if len(scene["cameras"]["segments"]):
        frames = server.scene.add_line_segments(
            "/vistream/cameras",
            points=scene["cameras"]["segments"],
            colors=line_colors(scene["cameras"]["colors"]),
            line_width=2.5,
        )
        axes = server.scene.add_line_segments(
            "/vistream/camera_axes",
            points=scene["axes"]["segments"],
            colors=line_colors(scene["axes"]["colors"]),
            line_width=2.5,
            visible=False,
        )

    @point_slider.on_update
    def change_point_size(event):
        cloud.point_size = point_slider.value

    @show_cloud.on_update
    def change_cloud_visibility(event):
        cloud.visible = show_cloud.value

    if noise_filter is not None:

        @noise_filter.on_update
        def change_noise_filter(event):
            selected = display_payload(scene, noise_filter.value)
            with server.atomic():
                cloud.points = selected["points"]
                cloud.colors = selected["rgb"]
                heading.content = summary(selected)

    @show_cameras.on_update
    def change_camera_visibility(event):
        if frames is not None:
            frames.visible = show_cameras.value

    @show_axes.on_update
    def change_axes_visibility(event):
        if axes is not None:
            axes.visible = show_axes.value

    def apply_view(client, view):
        with client.atomic():
            # Set position before up/look-at to avoid looking along +Z while
            # temporarily applying a parallel +Z up vector in a top view.
            client.camera.position = view["position"]
            client.camera.up_direction = view["up_direction"]
            client.camera.look_at = view["look_at"]
            client.camera.fov = view["fov"]
            client.camera.near = view["near"]
            client.camera.far = view["far"]

    def fit_client(client, top_view=False):
        apply_view(
            client,
            camera_view(
                scene["center"],
                scene["radius"],
                client.camera.aspect,
                top_view,
                scene["view_points"],
            ),
        )

    @server.on_client_connect
    def connected(client):
        fit_client(client)

    @reset.on_click
    def reset_view(event):
        if event.client is not None:
            fit_client(event.client)

    @top.on_click
    def top_view(event):
        if event.client is not None:
            fit_client(event.client, True)

    if go_camera is not None:

        @go_camera.on_click
        def inspect_camera(event):
            if event.client is None:
                return
            index = camera_labels.index(camera_selector.value)
            view = saved_camera_view(
                record["T_G_C"][index],
                record["intrinsics"][index],
                record["depth_grid"],
                event.client.camera.aspect,
            )
            apply_view(event.client, view)

    print(
        "VIStream preview ready at http://{}:{} — {:,} RGB points / {} camera frames".format(
            host, port, len(scene["points"]), count
        ),
        flush=True,
    )
    return server


def share_in_background(server):
    """Create a public link only on request, without blocking the local viewer."""

    def request():
        try:
            address = server.request_share_url(verbose=False)
            if address:
                print("VIStream public preview: " + address, flush=True)
            else:
                print(
                    "Public preview link was not created; local viewer remains available.",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as error:
            print(
                "Public preview link failed: " + str(error), file=sys.stderr, flush=True
            )

    thread = threading.Thread(
        target=request, name="vistream-preview-share", daemon=True
    )
    thread.start()
    return thread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--point-size", type=float, default=0.06)
    parser.add_argument(
        "--fixed-scale",
        type=float,
        help="display frozen points with one positive scale; requires hash-verified sibling cache",
    )
    parser.add_argument(
        "--rgb-override",
        type=Path,
        help="verified RGB override JSON bound to the native point order",
    )
    parser.add_argument(
        "--filter-mask",
        type=Path,
        help="verified display-mask JSON enabling reversible noise filtering",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="explicitly request a temporary public Viser preview link",
    )
    args = parser.parse_args(argv)
    if (
        not 1 <= args.port <= 65535
        or not np.isfinite(args.point_size)
        or args.point_size <= 0
    ):
        parser.error("port must be 1..65535 and point-size must be finite and positive")
    if args.fixed_scale is not None and (
        not np.isfinite(args.fixed_scale) or args.fixed_scale <= 0
    ):
        parser.error("fixed-scale must be finite and positive")
    server = None
    try:
        print("Verifying and loading saved RGB cloud and camera frames...", flush=True)
        scene = load_scene(
            args.manifest,
            fixed_scale=args.fixed_scale,
            rgb_override=args.rgb_override,
            filter_mask=args.filter_mask,
        )
        server = serve(scene, args.host, args.port, args.point_size)
        if args.share:
            share_in_background(server)
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, KeyError, ImportError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    finally:
        if server is not None:
            server.stop()


if __name__ == "__main__":
    sys.exit(main())
