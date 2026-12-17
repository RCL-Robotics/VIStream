#!/usr/bin/env python3
"""Materialize VIStream depth and evaluate metric reconstruction geometry.

The primary protocol is deliberately scale preserving: depth is expressed in
model units, ``model_to_metric`` converts only the back-projected camera-frame
point, and ``T_G_C`` already has metric translation.  No evaluation-time scale
alignment is performed by this tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


RUN_SCHEMA_NAME = "vistream.run"
RUN_SCHEMA_VERSION = 1
EVALUATION_SCHEMA_NAME = "vistream.reconstruction-evaluation"
EVALUATION_SCHEMA_VERSION = 1
DISTANCE_PERCENTILES = (50, 90, 95, 99, 100)
SCALE_MODES = ("final", "per-frame", "depth")
# Scale mode "depth": a frame without a per-frame Depth scale takes its pose scale times the median ratio of Depth to
# pose scale over this many preceding frames that have one.
DEPTH_SCALE_FALLBACK_FRAMES = 25


@dataclass(frozen=True)
class MaterializationConfig:
    scale_mode: str = "final"
    pixel_stride: int = 1
    confidence_min: Optional[float] = None
    depth_min_model: float = 1.0e-8
    depth_max_m: Optional[float] = None


@dataclass(frozen=True)
class PointcloudPreparation:
    voxel_size_m: Optional[float] = None
    max_points: Optional[int] = None
    seed: int = 0
    crop_min_m: Optional[Tuple[float, float, float]] = None
    crop_max_m: Optional[Tuple[float, float, float]] = None


@dataclass(frozen=True)
class MaterializedPointcloud:
    points_m: np.ndarray
    frame_count_total: int
    frame_count_used: int
    point_count_before_preparation: int
    selected_scales: np.ndarray
    scale_mode: str


def _decode_attribute(value: object) -> object:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _require_finite_matrix(
    name: str, value: np.ndarray, shape: Tuple[int, ...]
) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != shape:
        raise ValueError(
            "{} must have shape {}, got {}".format(name, shape, matrix.shape)
        )
    if not np.isfinite(matrix).all():
        raise ValueError("{} contains non-finite values".format(name))
    return matrix


def validate_rigid_transform(value: np.ndarray, name: str = "transform") -> np.ndarray:
    transform = _require_finite_matrix(name, value, (4, 4))
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1.0e-9):
        raise ValueError(
            "{} must have homogeneous bottom row [0, 0, 0, 1]".format(name)
        )
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-6):
        raise ValueError("{} rotation must be orthonormal".format(name))
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1.0e-6):
        raise ValueError("{} rotation must have determinant +1".format(name))
    return transform


def _validate_materialization_config(config: MaterializationConfig) -> None:
    if config.scale_mode not in SCALE_MODES:
        raise ValueError("scale_mode must be one of {}".format(", ".join(SCALE_MODES)))
    if config.pixel_stride <= 0:
        raise ValueError("pixel_stride must be positive")
    if not np.isfinite(config.depth_min_model) or config.depth_min_model < 0.0:
        raise ValueError("depth_min_model must be finite and non-negative")
    if config.depth_max_m is not None and (
        not np.isfinite(config.depth_max_m) or config.depth_max_m <= 0.0
    ):
        raise ValueError("depth_max_m must be finite and positive")
    if config.confidence_min is not None and not np.isfinite(config.confidence_min):
        raise ValueError("confidence_min must be finite")


def select_model_to_metric_scales(
    frame_timestamps: np.ndarray,
    scale_timestamps: np.ndarray,
    scale_values: np.ndarray,
    scale_valid: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Select scale values without interpolating across optimizer updates.

    ``final`` applies the last valid scale to the complete reconstruction.
    ``per-frame`` uses a causal zero-order hold at each depth timestamp.
    """

    frame_timestamps = np.asarray(frame_timestamps, dtype=np.float64).reshape(-1)
    scale_timestamps = np.asarray(scale_timestamps, dtype=np.float64).reshape(-1)
    scale_values = np.asarray(scale_values, dtype=np.float64).reshape(-1)
    scale_valid = np.asarray(scale_valid, dtype=bool).reshape(-1)
    if mode not in ("final", "per-frame"):
        raise ValueError("scale mode must be final or per-frame")
    if not (len(scale_timestamps) == len(scale_values) == len(scale_valid)):
        raise ValueError(
            "scale timestamp, value, and validity arrays must have equal length"
        )
    valid = (
        scale_valid
        & np.isfinite(scale_timestamps)
        & np.isfinite(scale_values)
        & (scale_values > 0.0)
    )
    if not np.any(valid):
        raise ValueError("artifact contains no valid positive model_to_metric scale")
    timestamps = scale_timestamps[valid]
    values = scale_values[valid]
    order = np.argsort(timestamps, kind="stable")
    timestamps = timestamps[order]
    values = values[order]
    if mode == "final":
        return np.full(len(frame_timestamps), values[-1], dtype=np.float64)

    indices = np.searchsorted(timestamps, frame_timestamps, side="right") - 1
    if np.any(indices < 0):
        first_frame = float(frame_timestamps[np.flatnonzero(indices < 0)[0]])
        raise ValueError(
            "no causal valid scale exists at reconstruction timestamp {:.9f}".format(
                first_frame
            )
        )
    return values[indices]


def select_depth_scales(
    frame_timestamps: np.ndarray,
    pose_scales: np.ndarray,
    depth_scales: np.ndarray,
    depth_scale_valid: np.ndarray,
    fallback_frames: int = DEPTH_SCALE_FALLBACK_FRAMES,
) -> np.ndarray:
    """Per-frame Depth scales s_i^D of the paper's maps (scale mode ``depth``).

    A frame with a valid ``reconstruction/pose_depth_scale`` uses it. A frame
    without one uses its pose scale times the median ratio s^D / s^P of the
    ``fallback_frames`` preceding frames (in time order) that have one, or its
    pose scale when there is none yet.
    """

    frame_timestamps = np.asarray(frame_timestamps, dtype=np.float64).reshape(-1)
    pose_scales = np.asarray(pose_scales, dtype=np.float64).reshape(-1)
    depth_scales = np.asarray(depth_scales, dtype=np.float64).reshape(-1)
    depth_scale_valid = np.asarray(depth_scale_valid).reshape(-1)
    if not (len(frame_timestamps) == len(pose_scales) == len(depth_scales) == len(depth_scale_valid)):
        raise ValueError("frame timestamps, pose scales and Depth scales must have equal length")
    valid = (depth_scale_valid > 0) & np.isfinite(depth_scales) & (depth_scales > 0.0)
    selected = depth_scales.copy()
    ratios: List[float] = []
    for index in np.argsort(frame_timestamps, kind="stable"):
        pose_scale = pose_scales[index]
        pose_scale_ok = bool(np.isfinite(pose_scale) and pose_scale > 0.0)
        if valid[index]:
            ratios.append(depth_scales[index] / pose_scale if pose_scale_ok else np.nan)
            continue
        recent = [ratio for ratio in ratios[-fallback_frames:] if np.isfinite(ratio)]
        selected[index] = pose_scale * (float(np.median(recent)) if recent else 1.0)
    return selected


def backproject_depth_frame(
    depth_model: np.ndarray,
    intrinsics: np.ndarray,
    T_G_C: np.ndarray,
    model_to_metric: float,
    *,
    confidence: Optional[np.ndarray] = None,
    config: Optional[MaterializationConfig] = None,
) -> np.ndarray:
    """Back-project one camera-z depth image into the metric global frame."""

    config = config or MaterializationConfig()
    _validate_materialization_config(config)
    depth = np.asarray(depth_model, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("depth_model must have shape (H, W)")
    height, width = depth.shape
    K = _require_finite_matrix("intrinsics", intrinsics, (3, 3))
    pose = validate_rigid_transform(T_G_C, "T_G_C")
    if not np.isfinite(model_to_metric) or model_to_metric <= 0.0:
        raise ValueError("model_to_metric must be finite and positive")
    if abs(float(K[0, 0])) <= 1.0e-12 or abs(float(K[1, 1])) <= 1.0e-12:
        raise ValueError("intrinsics focal lengths must be non-zero")

    conf = None
    if confidence is not None:
        conf = np.asarray(confidence, dtype=np.float64)
        if conf.shape != depth.shape:
            raise ValueError(
                "confidence shape {} does not match depth {}".format(
                    conf.shape, depth.shape
                )
            )

    stride = config.pixel_stride
    rows, cols = np.mgrid[0:height:stride, 0:width:stride]
    z_model = depth[rows, cols]
    valid = np.isfinite(z_model) & (z_model > config.depth_min_model)
    if conf is not None:
        sampled_conf = conf[rows, cols]
        valid &= np.isfinite(sampled_conf)
        if config.confidence_min is not None:
            valid &= sampled_conf >= config.confidence_min
    elif config.confidence_min is not None:
        raise ValueError(
            "confidence_min was requested but the artifact has no confidence dataset"
        )
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)

    u = cols[valid].astype(np.float64)
    v = rows[valid].astype(np.float64)
    z_model = z_model[valid]
    pixels = np.stack((u, v, np.ones_like(u)), axis=0)
    points_camera_model = (np.linalg.inv(K) @ pixels) * z_model[None, :]

    # The pose is already metric.  Applying scale to T_G_C[:3, 3] would scale
    # the VIO trajectory twice and is forbidden by the artifact contract.
    points_camera_m = float(model_to_metric) * points_camera_model
    points_global_m = (pose[:3, :3] @ points_camera_m + pose[:3, 3:4]).T
    if config.depth_max_m is not None:
        # ``depth`` is camera-z, so the metric cutoff must use camera z rather
        # than Euclidean range.  This matches the HorizonStream depth filter
        # and keeps off-axis pixels from being rejected merely for large x/y.
        points_global_m = points_global_m[
            float(model_to_metric) * z_model < config.depth_max_m
        ]
    return points_global_m


def _read_required_dataset(group: object, name: str) -> np.ndarray:
    if name not in group:
        raise ValueError("artifact is missing required dataset {}".format(name))
    return np.asarray(group[name])


def materialize_artifact(
    path: Path,
    config: Optional[MaterializationConfig] = None,
    preparation: Optional[PointcloudPreparation] = None,
    prediction_to_reference: Optional[np.ndarray] = None,
) -> MaterializedPointcloud:
    """Materialize reconstruction points from a canonical ``*.vistream.h5`` file."""

    config = config or MaterializationConfig()
    preparation = preparation or PointcloudPreparation()
    _validate_materialization_config(config)
    _validate_preparation(preparation)
    rigid_transform = (
        None
        if prediction_to_reference is None
        else validate_rigid_transform(
            prediction_to_reference, "prediction_to_reference"
        )
    )
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("reading *.vistream.h5 requires the h5py package") from exc

    point_frames: List[np.ndarray] = []
    sampled_points = np.empty((0, 3), dtype=np.float64)
    sampled_priorities = np.empty(0, dtype=np.float64)
    random = np.random.default_rng(preparation.seed)
    occupied_voxels = set()
    point_count_before_preparation = 0
    with h5py.File(str(path), "r") as handle:
        schema_name = _decode_attribute(handle.attrs.get("schema_name"))
        schema_version = int(_decode_attribute(handle.attrs.get("schema_version", -1)))
        if schema_name != RUN_SCHEMA_NAME or schema_version != RUN_SCHEMA_VERSION:
            raise ValueError(
                "unsupported artifact schema {!r} version {} (expected {!r} version {})".format(
                    schema_name, schema_version, RUN_SCHEMA_NAME, RUN_SCHEMA_VERSION
                )
            )
        if "reconstruction" not in handle or "tracking" not in handle:
            raise ValueError("artifact must contain reconstruction and tracking groups")
        reconstruction = handle["reconstruction"]
        tracking = handle["tracking"]
        depth = reconstruction.get("depth_model")
        if depth is None or depth.ndim != 3:
            raise ValueError("reconstruction/depth_model must have shape (F, H, W)")
        timestamps = (
            _read_required_dataset(reconstruction, "timestamp_camera")
            .astype(np.float64)
            .reshape(-1)
        )
        intrinsics = _read_required_dataset(reconstruction, "intrinsics").astype(
            np.float64
        )
        poses = _read_required_dataset(reconstruction, "T_G_C").astype(np.float64)
        frame_count = depth.shape[0]
        if timestamps.shape != (frame_count,):
            raise ValueError("reconstruction timestamps do not match depth frame count")
        if intrinsics.shape != (frame_count, 3, 3):
            raise ValueError("reconstruction intrinsics must have shape (F, 3, 3)")
        if poses.shape != (frame_count, 4, 4):
            raise ValueError("reconstruction T_G_C must have shape (F, 4, 4)")
        accepted = np.ones(frame_count, dtype=bool)
        if "accepted" in reconstruction:
            accepted = np.asarray(reconstruction["accepted"], dtype=bool).reshape(-1)
            if accepted.shape != (frame_count,):
                raise ValueError(
                    "reconstruction accepted mask does not match depth frame count"
                )
        confidence_dataset = reconstruction.get("confidence")
        if confidence_dataset is not None and confidence_dataset.shape != depth.shape:
            raise ValueError(
                "reconstruction confidence shape does not match depth_model"
            )

        scale_timestamps = _read_required_dataset(tracking, "timestamp_camera")
        scale_values = _read_required_dataset(tracking, "model_to_metric")
        scale_valid = _read_required_dataset(tracking, "model_to_metric_valid")
        if config.scale_mode == "depth":
            selected_scales = select_depth_scales(
                timestamps,
                select_model_to_metric_scales(
                    timestamps, scale_timestamps, scale_values, scale_valid, "per-frame"
                ),
                _read_required_dataset(reconstruction, "pose_depth_scale"),
                _read_required_dataset(reconstruction, "pose_depth_scale_valid"),
            )
        else:
            selected_scales = select_model_to_metric_scales(
                timestamps, scale_timestamps, scale_values, scale_valid, config.scale_mode
            )

        used = 0
        for index in range(frame_count):
            if not accepted[index]:
                continue
            confidence = (
                None
                if confidence_dataset is None
                else np.asarray(confidence_dataset[index])
            )
            frame_points = backproject_depth_frame(
                np.asarray(depth[index]),
                intrinsics[index],
                poses[index],
                float(selected_scales[index]),
                confidence=confidence,
                config=config,
            )
            if rigid_transform is not None and len(frame_points):
                frame_points = (
                    rigid_transform[:3, :3] @ frame_points.T
                ).T + rigid_transform[:3, 3]
            point_count_before_preparation += len(frame_points)
            frame_points = frame_points[np.isfinite(frame_points).all(axis=1)]
            if preparation.crop_min_m is not None and len(frame_points):
                lower = np.asarray(preparation.crop_min_m, dtype=np.float64)
                upper = np.asarray(preparation.crop_max_m, dtype=np.float64)
                frame_points = frame_points[
                    np.all((frame_points >= lower) & (frame_points <= upper), axis=1)
                ]
            if preparation.voxel_size_m is not None and len(frame_points):
                voxels = np.floor(frame_points / preparation.voxel_size_m).astype(
                    np.int64
                )
                _, local_keep = np.unique(voxels, axis=0, return_index=True)
                global_keep = []
                for local_index in np.sort(local_keep):
                    key = tuple(int(value) for value in voxels[local_index])
                    if key not in occupied_voxels:
                        occupied_voxels.add(key)
                        global_keep.append(local_index)
                frame_points = frame_points[np.asarray(global_keep, dtype=np.int64)]
            if len(frame_points) and preparation.max_points is not None:
                priorities = random.random(len(frame_points))
                sampled_points = np.concatenate((sampled_points, frame_points), axis=0)
                sampled_priorities = np.concatenate(
                    (sampled_priorities, priorities), axis=0
                )
                if len(sampled_points) > preparation.max_points:
                    keep = np.argpartition(
                        sampled_priorities, preparation.max_points - 1
                    )[: preparation.max_points]
                    sampled_points = sampled_points[keep]
                    sampled_priorities = sampled_priorities[keep]
            elif len(frame_points):
                point_frames.append(frame_points)
            used += 1

    if preparation.max_points is not None:
        order = np.argsort(sampled_priorities, kind="stable")
        points = sampled_points[order]
    else:
        points = (
            np.concatenate(point_frames, axis=0)
            if point_frames
            else np.empty((0, 3), dtype=np.float64)
        )
    return MaterializedPointcloud(
        points_m=points,
        frame_count_total=frame_count,
        frame_count_used=used,
        point_count_before_preparation=point_count_before_preparation,
        selected_scales=selected_scales,
        scale_mode=config.scale_mode,
    )


def _ply_scalar_type(name: str, endian: str) -> str:
    aliases = {
        "char": "b",
        "int8": "b",
        "uchar": "B",
        "uint8": "B",
        "short": "h",
        "int16": "h",
        "ushort": "H",
        "uint16": "H",
        "int": "i",
        "int32": "i",
        "uint": "I",
        "uint32": "I",
        "float": "f",
        "float32": "f",
        "double": "d",
        "float64": "d",
    }
    if name not in aliases:
        raise ValueError("unsupported PLY scalar type: {}".format(name))
    return endian + aliases[name]


def read_ply_xyz(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        first = stream.readline().decode("ascii", errors="strict").strip()
        if first != "ply":
            raise ValueError("{} is not a PLY file".format(path))
        fmt = None
        vertex_count = None
        in_vertex = False
        properties: List[Tuple[str, str]] = []
        while True:
            raw = stream.readline()
            if not raw:
                raise ValueError("truncated PLY header in {}".format(path))
            line = raw.decode("ascii", errors="strict").strip()
            fields = line.split()
            if not fields or fields[0] in ("comment", "obj_info"):
                continue
            if fields[0] == "format":
                fmt = fields[1]
            elif fields[0] == "element":
                in_vertex = fields[1] == "vertex"
                if in_vertex:
                    vertex_count = int(fields[2])
                    properties = []
            elif fields[0] == "property" and in_vertex:
                if fields[1] == "list":
                    raise ValueError(
                        "list properties in the PLY vertex element are unsupported"
                    )
                properties.append((fields[2], fields[1]))
            elif fields[0] == "end_header":
                break
        if fmt is None or vertex_count is None:
            raise ValueError("PLY header is missing format or vertex count")
        names = [item[0] for item in properties]
        try:
            xyz_indices = [names.index(axis) for axis in ("x", "y", "z")]
        except ValueError as exc:
            raise ValueError(
                "PLY vertex element must contain x, y, and z properties"
            ) from exc

        result = np.empty((vertex_count, 3), dtype=np.float64)
        if fmt == "ascii":
            for row in range(vertex_count):
                line = stream.readline().decode("ascii", errors="strict").split()
                if len(line) < len(properties):
                    raise ValueError("truncated PLY vertex data")
                result[row] = [float(line[index]) for index in xyz_indices]
            return result
        if fmt not in ("binary_little_endian", "binary_big_endian"):
            raise ValueError("unsupported PLY format: {}".format(fmt))
        endian = "<" if fmt == "binary_little_endian" else ">"
        formats = [_ply_scalar_type(item[1], endian) for item in properties]
        row_size = sum(struct.calcsize(item) for item in formats)
        for row in range(vertex_count):
            raw = stream.read(row_size)
            if len(raw) != row_size:
                raise ValueError("truncated PLY vertex data")
            offset = 0
            values: List[float] = []
            for scalar_format in formats:
                size = struct.calcsize(scalar_format)
                values.append(
                    float(struct.unpack(scalar_format, raw[offset : offset + size])[0])
                )
                offset += size
            result[row] = [values[index] for index in xyz_indices]
        return result


def load_pointcloud(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        points = np.load(str(path), allow_pickle=False)
    elif suffix == ".npz":
        with np.load(str(path), allow_pickle=False) as archive:
            if "points" in archive:
                points = archive["points"]
            elif len(archive.files) == 1:
                points = archive[archive.files[0]]
            else:
                raise ValueError("NPZ point cloud must contain a 'points' array")
    elif suffix == ".ply":
        points = read_ply_xyz(path)
    elif suffix in (".txt", ".xyz", ".csv"):
        points = np.loadtxt(str(path), delimiter="," if suffix == ".csv" else None)
    else:
        raise ValueError("unsupported point-cloud format: {}".format(suffix))
    points = np.asarray(points, dtype=np.float64)
    if points.ndim == 1 and points.size == 3:
        points = points.reshape(1, 3)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("point cloud must have shape (N, 3) or (N, >=3)")
    return points[:, :3]


def transform_points_rigid(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    transform = validate_rigid_transform(transform, "prediction_to_reference")
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return (transform[:3, :3] @ points.T).T + transform[:3, 3]


def _validate_preparation(config: PointcloudPreparation) -> None:
    if config.voxel_size_m is not None and (
        not np.isfinite(config.voxel_size_m) or config.voxel_size_m <= 0.0
    ):
        raise ValueError("voxel_size_m must be finite and positive")
    if config.max_points is not None and config.max_points <= 0:
        raise ValueError("max_points must be positive")
    if (config.crop_min_m is None) != (config.crop_max_m is None):
        raise ValueError("crop_min_m and crop_max_m must be specified together")
    if config.crop_min_m is not None:
        lower = np.asarray(config.crop_min_m, dtype=np.float64)
        upper = np.asarray(config.crop_max_m, dtype=np.float64)
        if (
            not np.isfinite(lower).all()
            or not np.isfinite(upper).all()
            or np.any(lower >= upper)
        ):
            raise ValueError("crop bounds must be finite and crop_min_m < crop_max_m")


def prepare_pointcloud(
    points: np.ndarray,
    config: Optional[PointcloudPreparation] = None,
    *,
    seed_offset: int = 0,
) -> np.ndarray:
    config = config or PointcloudPreparation()
    _validate_preparation(config)
    prepared = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    prepared = prepared[np.isfinite(prepared).all(axis=1)]
    if config.crop_min_m is not None:
        lower = np.asarray(config.crop_min_m, dtype=np.float64)
        upper = np.asarray(config.crop_max_m, dtype=np.float64)
        prepared = prepared[np.all((prepared >= lower) & (prepared <= upper), axis=1)]
    if config.voxel_size_m is not None and len(prepared):
        voxels = np.floor(prepared / config.voxel_size_m).astype(np.int64)
        _, keep = np.unique(voxels, axis=0, return_index=True)
        prepared = prepared[np.sort(keep)]
    if config.max_points is not None and len(prepared) > config.max_points:
        random = np.random.default_rng(config.seed + seed_offset)
        priorities = random.random(len(prepared))
        keep = np.argpartition(priorities, config.max_points - 1)[: config.max_points]
        prepared = prepared[keep[np.argsort(priorities[keep], kind="stable")]]
    return prepared


def nearest_neighbor_distances(
    query: np.ndarray, reference: np.ndarray, *, workers: int = 1
) -> np.ndarray:
    query = np.asarray(query, dtype=np.float64).reshape(-1, 3)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1, 3)
    if len(query) == 0 or len(reference) == 0:
        raise ValueError(
            "nearest-neighbor distance requires two non-empty point clouds"
        )
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(reference)
        try:
            distances, _ = tree.query(query, k=1, workers=workers)
        except TypeError:
            distances, _ = tree.query(query, k=1)
        return np.asarray(distances, dtype=np.float64)
    except ImportError:
        # Small-fixture fallback for minimal ROS Python environments.  Real
        # reconstruction evaluation should install SciPy for its cKDTree.
        result = np.empty(len(query), dtype=np.float64)
        max_pairs = 2_000_000
        block = max(1, max_pairs // len(reference))
        for start in range(0, len(query), block):
            stop = min(start + block, len(query))
            delta = query[start:stop, None, :] - reference[None, :, :]
            result[start:stop] = np.sqrt(np.min(np.sum(delta * delta, axis=2), axis=1))
        return result


def _threshold_key(threshold: float) -> str:
    return "{:g}".format(float(threshold))


def evaluate_pointclouds(
    prediction_points_m: np.ndarray,
    reference_points_m: np.ndarray,
    thresholds_m: Sequence[float],
    *,
    primary_threshold_m: Optional[float] = None,
    preparation: Optional[PointcloudPreparation] = None,
    workers: int = 1,
) -> Tuple[Mapping[str, object], np.ndarray, np.ndarray]:
    """Compute directed means, symmetric Chamfer-L1, and strict-threshold F1."""

    ordered_thresholds: List[float] = []
    for raw in thresholds_m:
        threshold = float(raw)
        if not np.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("all F1 thresholds must be finite and positive")
        if threshold not in ordered_thresholds:
            ordered_thresholds.append(threshold)
    if not ordered_thresholds:
        raise ValueError("at least one F1 threshold is required")
    if primary_threshold_m is None:
        primary_threshold_m = ordered_thresholds[0]
    primary_threshold_m = float(primary_threshold_m)
    if not np.isfinite(primary_threshold_m) or primary_threshold_m <= 0.0:
        raise ValueError("primary_threshold_m must be finite and positive")
    if primary_threshold_m not in ordered_thresholds:
        ordered_thresholds.append(primary_threshold_m)

    preparation = preparation or PointcloudPreparation()
    prediction = prepare_pointcloud(prediction_points_m, preparation, seed_offset=0)
    reference = prepare_pointcloud(reference_points_m, preparation, seed_offset=1)
    if len(prediction) == 0:
        raise ValueError("prediction point cloud is empty after preparation")
    if len(reference) == 0:
        raise ValueError("reference point cloud is empty after preparation")

    prediction_to_reference = nearest_neighbor_distances(
        prediction, reference, workers=workers
    )
    reference_to_prediction = nearest_neighbor_distances(
        reference, prediction, workers=workers
    )
    accuracy = float(np.mean(prediction_to_reference))
    completeness = float(np.mean(reference_to_prediction))
    precision: Dict[str, float] = {}
    recall: Dict[str, float] = {}
    f1: Dict[str, float] = {}
    for threshold in ordered_thresholds:
        key = _threshold_key(threshold)
        # Strict '<' intentionally matches the HorizonStream evaluator.
        threshold_precision = float(np.mean(prediction_to_reference < threshold))
        threshold_recall = float(np.mean(reference_to_prediction < threshold))
        denominator = threshold_precision + threshold_recall
        precision[key] = threshold_precision
        recall[key] = threshold_recall
        f1[key] = (
            0.0
            if denominator <= 0.0
            else float(2.0 * threshold_precision * threshold_recall / denominator)
        )
    primary_key = _threshold_key(primary_threshold_m)

    metrics: Mapping[str, object] = {
        "units": "m",
        "accuracy_mean_m": accuracy,
        "completeness_mean_m": completeness,
        "chamfer_l1_mean_m": 0.5 * (accuracy + completeness),
        "primary_threshold_m": primary_threshold_m,
        "precision": precision[primary_key],
        "recall": recall[primary_key],
        "f1": f1[primary_key],
        "precision_by_threshold_m": precision,
        "recall_by_threshold_m": recall,
        "f1_by_threshold_m": f1,
        "prediction_to_reference_distance_percentiles_m": {
            str(percentile): float(np.percentile(prediction_to_reference, percentile))
            for percentile in DISTANCE_PERCENTILES
        },
        "reference_to_prediction_distance_percentiles_m": {
            str(percentile): float(np.percentile(reference_to_prediction, percentile))
            for percentile in DISTANCE_PERCENTILES
        },
        "prediction_point_count": int(len(prediction)),
        "reference_point_count": int(len(reference)),
        "prediction_bbox_min_m": prediction.min(axis=0).tolist(),
        "prediction_bbox_max_m": prediction.max(axis=0).tolist(),
        "reference_bbox_min_m": reference.min(axis=0).tolist(),
        "reference_bbox_max_m": reference.max(axis=0).tolist(),
    }
    return metrics, prediction, reference


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_transform(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        value = np.load(str(path), allow_pickle=False)
    else:
        value = np.loadtxt(str(path))
    return validate_rigid_transform(value, "prediction_to_reference")


def _path_record(path: Path) -> Mapping[str, object]:
    resolved = path.expanduser().resolve()
    return {
        "path": str(resolved),
        "size_bytes": int(resolved.stat().st_size),
        "sha256": sha256_file(resolved),
    }


def write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, str(path))
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def _triplet(values: Optional[Sequence[float]]) -> Optional[Tuple[float, float, float]]:
    return (
        None
        if values is None
        else (float(values[0]), float(values[1]), float(values[2]))
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--run", type=Path, help="canonical *.vistream.h5 algorithm output"
    )
    source.add_argument(
        "--prediction",
        type=Path,
        help="pre-materialized prediction (.npy/.npz/.ply/.xyz/.txt/.csv)",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        required=True,
        help="reference surface point cloud in meters",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="evaluation JSON (kept separate from algorithm output)",
    )
    parser.add_argument(
        "--dataset-profile",
        help="dataset/profile name recorded as provenance (e.g. oxford)",
    )
    parser.add_argument(
        "--threshold",
        dest="thresholds",
        action="append",
        type=float,
        required=True,
        help="F1 distance threshold in meters; repeat for multiple thresholds",
    )
    parser.add_argument(
        "--primary-threshold",
        type=float,
        help="primary F1 threshold; defaults to first --threshold",
    )
    parser.add_argument(
        "--scale-mode",
        choices=SCALE_MODES,
        default="final",
        help="model-to-metric scale of each Depth frame: the final pose scale, the pose scale at the frame, or the "
        "per-frame Depth scale of the paper's maps",
    )
    parser.add_argument("--pixel-stride", type=int, default=1)
    parser.add_argument("--confidence-min", type=float)
    parser.add_argument("--depth-min-model", type=float, default=1.0e-8)
    parser.add_argument("--depth-max-m", type=float)
    parser.add_argument(
        "--voxel-size",
        type=float,
        help="shared prediction/reference voxel size in meters",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        help="deterministic cap applied independently to both clouds",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--workers",
        type=int,
        default=-1,
        help="threads of the nearest-neighbour queries (-1: all cores)",
    )
    parser.add_argument("--crop-min", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--crop-max", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--prediction-to-reference",
        type=Path,
        help="optional rigid 4x4 transform; scale alignment is intentionally unsupported",
    )
    return parser


def run(arguments: argparse.Namespace) -> Mapping[str, object]:
    ground_truth_path = arguments.ground_truth.expanduser().resolve()
    reference_points = load_pointcloud(ground_truth_path)
    rigid_transform = None
    alignment: Mapping[str, object] = {
        "mode": "none",
        "scale_applied": False,
    }
    if arguments.prediction_to_reference is not None:
        transform_path = arguments.prediction_to_reference.expanduser().resolve()
        rigid_transform = load_transform(transform_path)
        alignment = {
            "mode": "provided-rigid",
            "scale_applied": False,
            "prediction_to_reference": rigid_transform.tolist(),
            "transform_file": _path_record(transform_path),
        }
    preparation = PointcloudPreparation(
        voxel_size_m=arguments.voxel_size,
        max_points=arguments.max_points,
        seed=arguments.seed,
        crop_min_m=_triplet(arguments.crop_min),
        crop_max_m=_triplet(arguments.crop_max),
    )
    materialization_record: Optional[Mapping[str, object]] = None
    if arguments.run is not None:
        prediction_path = arguments.run.expanduser().resolve()
        materialization_config = MaterializationConfig(
            scale_mode=arguments.scale_mode,
            pixel_stride=arguments.pixel_stride,
            confidence_min=arguments.confidence_min,
            depth_min_model=arguments.depth_min_model,
            depth_max_m=arguments.depth_max_m,
        )
        materialized = materialize_artifact(
            prediction_path,
            materialization_config,
            preparation,
            rigid_transform,
        )
        prediction_points = materialized.points_m
        materialization_record = {
            "source": "depth_model",
            "depth_convention": "camera_z",
            "scale_mode": materialized.scale_mode,
            "scale_application": "p_G = R_G_C * (model_to_metric * p_C_model) + t_G_C_m",
            "frame_count_total": materialized.frame_count_total,
            "frame_count_used": materialized.frame_count_used,
            "point_count_before_preparation": materialized.point_count_before_preparation,
            "point_count_after_preparation": int(len(prediction_points)),
            "selected_scale_min": float(np.min(materialized.selected_scales)),
            "selected_scale_max": float(np.max(materialized.selected_scales)),
            "config": {
                "pixel_stride": materialization_config.pixel_stride,
                "confidence_min": materialization_config.confidence_min,
                "depth_min_model": materialization_config.depth_min_model,
                "depth_max_m": materialization_config.depth_max_m,
            },
        }
    else:
        prediction_path = arguments.prediction.expanduser().resolve()
        prediction_points = load_pointcloud(prediction_path)
        if rigid_transform is not None:
            prediction_points = transform_points_rigid(
                prediction_points, rigid_transform
            )

    metrics, _, _ = evaluate_pointclouds(
        prediction_points,
        reference_points,
        arguments.thresholds,
        primary_threshold_m=arguments.primary_threshold,
        preparation=preparation,
        workers=arguments.workers,
    )
    payload: Dict[str, object] = {
        "schema_name": EVALUATION_SCHEMA_NAME,
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "status": "complete",
        "protocol": {
            "distance": "euclidean-nearest-neighbor",
            "accuracy_direction": "prediction-to-reference",
            "completeness_direction": "reference-to-prediction",
            "chamfer_l1": "(accuracy_mean_m + completeness_mean_m) / 2",
            "threshold_comparison": "strict-less-than",
            "primary_alignment": "scale-preserving",
            "dataset_profile": arguments.dataset_profile,
        },
        "inputs": {
            "prediction": _path_record(prediction_path),
            "reference": _path_record(ground_truth_path),
        },
        "alignment": alignment,
        "preparation": {
            "voxel_size_m": preparation.voxel_size_m,
            "max_points": preparation.max_points,
            "seed": preparation.seed,
            "sampling_method": "random-priority-without-replacement",
            "voxel_representative": "first-input-point",
            "crop_min_m": preparation.crop_min_m,
            "crop_max_m": preparation.crop_max_m,
        },
        "metrics": metrics,
    }
    if materialization_record is not None:
        payload["materialization"] = materialization_record
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = make_parser()
    arguments = parser.parse_args(argv)
    try:
        payload = run(arguments)
        write_json_atomic(arguments.output, payload)
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
