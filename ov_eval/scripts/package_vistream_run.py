#!/usr/bin/env python3
"""Package one completed VIStream run into a canonical ``*.vistream.h5`` file.

The ROS bag is a capture transport used by the current runner.  The HDF5 file
is the algorithm-output contract: initialization, metric tracking (including
the estimated model scale), and camera-z depth live in one versioned file.
No point cloud and no reconstruction chunk partition are stored.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from vistream_names import (
    CAPTURE_BAG,
    ESTIMATE,
    ESTIMATOR_OUTPUT_STATE_TOPIC,
    ESTIMATOR_POSE_DEPTH_SCALE_TOPIC,
    FF3D_DEPTH_TOPIC,
    FF3D_POSES_TOPIC,
    current_topic,
    run_file,
    topic_aliases,
)


RUN_SCHEMA_NAME = "vistream.run"
RUN_SCHEMA_VERSION = 1
OUTPUT_STATE_SCHEMA_LABEL = (
    "vistream.output-state.v1:timestamp_camera,timestamp_imu,q_GtoI_xyzw,"
    "p_IinG_m,v_IinG_mps,bg_radps,ba_mps2,model_to_metric,"
    "model_to_metric_valid,T_G_C_row_major"
)
OUTPUT_STATE_SIZE = 36
POSE_DEPTH_SCALE_SCHEMA_LABEL = (
    "vistream.pose-depth-scale.v1:timestamp_camera,model_session_epoch,window_intervals,"
    "minimum_vio_displacement_m,step_available,vio_displacement_m,model_displacement,step_admissible,"
    "window_admissible_steps,window_scale,applied_scale,applied_valid,decision"
)
POSE_DEPTH_SCALE_SIZE = 13
POSE_DEPTH_SCALE_DECISIONS = (
    "no_previous_pair",
    "accepted",
    "no_admissible_step",
    "out_of_order",
    "invalid_input",
)
CAMERA_FRAME = re.compile(r"^cam([0-9]+)(?:;session=([0-9]+))?$")
TRAJECTORY_MATCH_TOLERANCE_S = 1.0e-4


@dataclass(frozen=True)
class TrackingRecord:
    timestamp_camera: float
    timestamp_imu: float
    q_GtoI_xyzw: np.ndarray
    p_IinG_m: np.ndarray
    v_IinG_mps: np.ndarray
    bg_radps: np.ndarray
    ba_mps2: np.ndarray
    model_to_metric: float
    model_to_metric_valid: bool
    T_G_C: np.ndarray


@dataclass(frozen=True)
class PoseDepthScaleRecord:
    """One runtime Pose-derived Depth scale decision (reconstruction output only)."""

    timestamp_camera: float
    model_session_epoch: int
    window_intervals: int
    minimum_vio_displacement_m: float
    step_available: bool
    vio_displacement_m: float
    model_displacement: float
    step_admissible: bool
    window_admissible_steps: int
    window_scale: float
    applied_scale: float
    applied_valid: bool
    decision: int


@dataclass(frozen=True)
class ModelFrameRecord:
    timestamp_camera: float
    intrinsics: np.ndarray
    camera_id: int


@dataclass(frozen=True)
class DepthRecord:
    timestamp_camera: float
    depth_model: np.ndarray
    confidence: np.ndarray
    camera_id: int


def _stamp_seconds(stamp: object) -> float:
    if hasattr(stamp, "to_sec"):
        return float(stamp.to_sec())
    if hasattr(stamp, "secs") and hasattr(stamp, "nsecs"):
        return float(stamp.secs) + 1.0e-9 * float(stamp.nsecs)
    return float(stamp)


def _validate_rigid_transform(transform: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(transform, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError("{} must be one finite 4x4 matrix".format(name))
    if not np.allclose(value[3], [0.0, 0.0, 0.0, 1.0], atol=1.0e-9):
        raise ValueError("{} has an invalid homogeneous bottom row".format(name))
    rotation = value[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-5):
        raise ValueError("{} rotation is not orthonormal".format(name))
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1.0e-5):
        raise ValueError("{} rotation does not have determinant +1".format(name))
    return value


def parse_output_state_message(message: object) -> TrackingRecord:
    data = np.asarray(message.data, dtype=np.float64).reshape(-1)
    if data.shape != (OUTPUT_STATE_SIZE,):
        raise ValueError(
            "VIStream output-state v1 must contain {} doubles, got {}".format(
                OUTPUT_STATE_SIZE, len(data)
            )
        )
    layout = getattr(message, "layout", None)
    dimensions = getattr(layout, "dim", [])
    label = str(dimensions[0].label) if len(dimensions) == 1 else ""
    if label != OUTPUT_STATE_SCHEMA_LABEL:
        raise ValueError("VIStream output-state message has an unknown schema label")
    if (
        int(getattr(dimensions[0], "size", -1)) != OUTPUT_STATE_SIZE
        or int(getattr(dimensions[0], "stride", -1)) != OUTPUT_STATE_SIZE
    ):
        raise ValueError("VIStream output-state layout size/stride does not match v1")
    if int(getattr(layout, "data_offset", 0)) != 0:
        raise ValueError("VIStream output-state layout data_offset must be zero")
    timestamp_camera = float(data[0])
    timestamp_imu = float(data[1])
    quaternion = data[2:6].copy()
    if (
        not np.isfinite(timestamp_camera)
        or timestamp_camera < 0.0
        or not np.isfinite(timestamp_imu)
        or timestamp_imu < 0.0
    ):
        raise ValueError("output-state timestamps must be finite and non-negative")
    if not np.isfinite(data[:18]).all() or not np.isfinite(data[19]):
        raise ValueError("output-state tracking fields contain non-finite values")
    if not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1.0e-5):
        raise ValueError("output-state q_GtoI quaternion is not normalized")
    if data[19] not in (0.0, 1.0):
        raise ValueError("output-state model_to_metric_valid must be 0 or 1")
    scale_valid = bool(data[19])
    scale = float(data[18])
    if scale_valid and (not np.isfinite(scale) or scale <= 0.0):
        raise ValueError(
            "valid output-state model_to_metric must be finite and positive"
        )
    transform = _validate_rigid_transform(
        data[20:36].reshape(4, 4), "output-state T_G_C"
    )
    return TrackingRecord(
        timestamp_camera=timestamp_camera,
        timestamp_imu=timestamp_imu,
        q_GtoI_xyzw=quaternion,
        p_IinG_m=data[6:9].copy(),
        v_IinG_mps=data[9:12].copy(),
        bg_radps=data[12:15].copy(),
        ba_mps2=data[15:18].copy(),
        model_to_metric=scale,
        model_to_metric_valid=scale_valid,
        T_G_C=transform.copy(),
    )


def _layout_label(message: object, size: int, description: str) -> str:
    layout = getattr(message, "layout", None)
    dimensions = getattr(layout, "dim", [])
    label = str(dimensions[0].label) if len(dimensions) == 1 else ""
    if len(dimensions) == 1 and (
        int(getattr(dimensions[0], "size", -1)) != size
        or int(getattr(dimensions[0], "stride", -1)) != size
    ):
        raise ValueError("{} layout size/stride does not match".format(description))
    if int(getattr(layout, "data_offset", 0)) != 0:
        raise ValueError("{} layout data_offset must be zero".format(description))
    return label


def parse_pose_depth_scale_message(message: object) -> PoseDepthScaleRecord:
    data = np.asarray(message.data, dtype=np.float64).reshape(-1)
    if data.shape != (POSE_DEPTH_SCALE_SIZE,):
        raise ValueError(
            "Pose-derived Depth scale v1 must contain {} doubles, got {}".format(
                POSE_DEPTH_SCALE_SIZE, len(data)
            )
        )
    if _layout_label(message, POSE_DEPTH_SCALE_SIZE, "Pose-derived Depth scale") != (
        POSE_DEPTH_SCALE_SCHEMA_LABEL
    ):
        raise ValueError("Pose-derived Depth scale message has an unknown schema label")
    integers = data[[1, 2, 8, 12]]
    flags = data[[4, 7, 11]]
    if not np.isfinite(data[[0, 1, 2, 3, 4, 7, 8, 11, 12]]).all() or data[0] < 0.0:
        raise ValueError("Pose-derived Depth scale identity fields must be finite")
    if np.any(integers < 0) or np.any(integers != np.round(integers)):
        raise ValueError("Pose-derived Depth scale integer fields must be non-negative integers")
    if np.any((flags != 0.0) & (flags != 1.0)):
        raise ValueError("Pose-derived Depth scale flags must be 0 or 1")
    if data[2] < 1 or data[3] <= 0.0:
        raise ValueError("Pose-derived Depth scale policy must have a positive window and motion threshold")
    decision = int(data[12])
    if decision >= len(POSE_DEPTH_SCALE_DECISIONS):
        raise ValueError("Pose-derived Depth scale decision code is unknown")
    applied_valid = bool(data[11])
    if applied_valid and (not np.isfinite(data[10]) or data[10] <= 0.0):
        raise ValueError("a valid applied Pose-derived Depth scale must be finite and positive")
    if POSE_DEPTH_SCALE_DECISIONS[decision] == "accepted" and not (
        applied_valid and data[9] == data[10]
    ):
        raise ValueError("an accepted Pose-derived Depth scale must equal its applied scale")
    return PoseDepthScaleRecord(
        timestamp_camera=float(data[0]),
        model_session_epoch=int(data[1]),
        window_intervals=int(data[2]),
        minimum_vio_displacement_m=float(data[3]),
        step_available=bool(data[4]),
        vio_displacement_m=float(data[5]),
        model_displacement=float(data[6]),
        step_admissible=bool(data[7]),
        window_admissible_steps=int(data[8]),
        window_scale=float(data[9]),
        applied_scale=float(data[10]),
        applied_valid=applied_valid,
        decision=decision,
    )


def parse_model_pose_message(
    message: object, default_camera_id: int = 0
) -> List[ModelFrameRecord]:
    data = np.asarray(message.data, dtype=np.float64).reshape(-1)
    if len(data) == 0 or len(data) % 17 != 0:
        raise ValueError("model pose message length must be a positive multiple of 17")
    records: List[ModelFrameRecord] = []
    for values in data.reshape(-1, 17):
        timestamp = float(values[0])
        if not np.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("model pose timestamp must be finite and non-negative")
        rotation = values[1:10].reshape(3, 3)
        translation = values[10:13]
        if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            raise ValueError("model pose extrinsics contain non-finite values")
        fx, fy, cx, cy = values[13:17]
        if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0.0 or fy <= 0.0:
            raise ValueError("model pose intrinsics are invalid")
        intrinsics = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        records.append(ModelFrameRecord(timestamp, intrinsics, default_camera_id))
    return records


def _camera_id(header: object) -> int:
    frame_id = str(getattr(header, "frame_id", ""))
    match = CAMERA_FRAME.fullmatch(frame_id)
    if match is None:
        raise ValueError(
            "depth frame_id must use cam<N>[;session=<uint32>], got {!r}".format(
                frame_id
            )
        )
    if match.group(2) is not None and int(match.group(2)) > 0xFFFFFFFF:
        raise ValueError("depth frame_id session exceeds uint32")
    return int(match.group(1))


def parse_depth_message(message: object) -> DepthRecord:
    encoding = str(message.encoding).upper()
    if encoding not in ("32FC1", "32FC2"):
        raise ValueError(
            "depth message encoding must be 32FC1 or 32FC2, got {}".format(encoding)
        )
    channels = 1 if encoding == "32FC1" else 2
    height = int(message.height)
    width = int(message.width)
    step = int(message.step)
    if height <= 0 or width <= 0:
        raise ValueError("depth image dimensions must be positive")
    row_bytes = width * channels * 4
    if step < row_bytes:
        raise ValueError("depth image step is shorter than one encoded row")
    raw = bytes(message.data)
    if len(raw) < step * height:
        raise ValueError("depth image data is truncated")
    dtype = np.dtype(">f4" if bool(message.is_bigendian) else "<f4")
    rows: List[np.ndarray] = []
    for row in range(height):
        offset = row * step
        rows.append(
            np.frombuffer(
                raw[offset : offset + row_bytes], dtype=dtype, count=width * channels
            )
        )
    image = (
        np.stack(rows, axis=0)
        .reshape(height, width, channels)
        .astype(np.float32, copy=False)
    )
    depth = image[..., 0]
    confidence = (
        image[..., 1] if channels == 2 else np.ones_like(depth, dtype=np.float32)
    )
    return DepthRecord(
        timestamp_camera=_stamp_seconds(message.header.stamp),
        depth_model=depth.copy(),
        confidence=confidence.copy(),
        camera_id=_camera_id(message.header),
    )


def deduplicate_tracking(records: Iterable[TrackingRecord]) -> List[TrackingRecord]:
    latest: Dict[float, TrackingRecord] = {}
    for record in records:
        latest[record.timestamp_camera] = record
    return [latest[timestamp] for timestamp in sorted(latest)]


def parse_estimate_trajectory_timestamps(value: str) -> np.ndarray:
    """Read the runtime trajectory population from the ``# Est Traj`` rows of estimate.txt."""

    timestamps: List[float] = []
    in_trajectory = False
    for line_number, raw_line in enumerate(value.splitlines(), start=1):
        line = raw_line.strip()
        if line.startswith("#"):
            in_trajectory = line.startswith("# Est Traj")
            continue
        if not line or not in_trajectory:
            continue
        fields = line.split()
        if len(fields) < 8:
            raise ValueError(
                "malformed # Est Traj row at line {}: expected at least 8 fields".format(
                    line_number
                )
            )
        try:
            timestamp = float(fields[0])
        except ValueError as exc:
            raise ValueError(
                "malformed # Est Traj timestamp at line {}".format(line_number)
            ) from exc
        if not np.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError(
                "# Est Traj timestamp at line {} must be finite and non-negative".format(
                    line_number
                )
            )
        timestamps.append(timestamp)
    if not timestamps:
        raise ValueError("initialization result contains no # Est Traj rows")
    result = np.asarray(sorted(set(timestamps)), dtype=np.float64)
    if len(result) > 1 and not np.all(np.diff(result) > 0.0):
        raise ValueError("# Est Traj timestamps must be strictly increasing")
    return result


def tracking_evaluation_mask(
    records: Sequence[TrackingRecord],
    evaluation_timestamps_imu: Sequence[float],
    tolerance_s: float = TRAJECTORY_MATCH_TOLERANCE_S,
) -> np.ndarray:
    """Mark records belonging to the maintained runtime tracking population."""

    if not np.isfinite(tolerance_s) or tolerance_s < 0.0:
        raise ValueError("trajectory match tolerance must be finite and non-negative")
    record_timestamps = np.asarray(
        [record.timestamp_imu for record in records], dtype=np.float64
    )
    if len(record_timestamps) == 0 or not np.all(np.diff(record_timestamps) > 0.0):
        raise ValueError("tracking IMU timestamps must be strictly increasing")
    expected = np.asarray(evaluation_timestamps_imu, dtype=np.float64).reshape(-1)
    if len(expected) == 0 or not np.isfinite(expected).all():
        raise ValueError("tracking evaluation timestamps must be non-empty and finite")
    expected = np.unique(expected)
    mask = np.zeros(len(records), dtype=np.uint8)
    for timestamp in expected:
        insertion = int(np.searchsorted(record_timestamps, timestamp))
        candidates = [
            index
            for index in (insertion - 1, insertion)
            if 0 <= index < len(record_timestamps)
        ]
        index = min(
            candidates,
            key=lambda candidate: abs(record_timestamps[candidate] - timestamp),
        )
        delta = abs(record_timestamps[index] - timestamp)
        if delta > tolerance_s:
            raise ValueError(
                "# Est Traj timestamp {:.9f} has no output-state record within {:.9f} s".format(
                    timestamp, tolerance_s
                )
            )
        if mask[index]:
            raise ValueError(
                "multiple # Est Traj timestamps matched output-state record {:.9f}".format(
                    record_timestamps[index]
                )
            )
        mask[index] = 1
    return mask


def deduplicate_model_frames(
    records: Iterable[ModelFrameRecord],
) -> List[ModelFrameRecord]:
    latest: Dict[Tuple[int, float], ModelFrameRecord] = {}
    for record in records:
        latest[(record.camera_id, record.timestamp_camera)] = record
    return [latest[key] for key in sorted(latest, key=lambda item: (item[1], item[0]))]


def nearest_record(
    timestamp: float,
    camera_id: int,
    records: Sequence[object],
    timestamps: np.ndarray,
    tolerance_s: float,
    name: str,
) -> object:
    if len(records) == 0:
        raise ValueError("no {} records are available".format(name))
    insertion = int(np.searchsorted(timestamps, timestamp))
    candidates = [
        index for index in (insertion - 1, insertion) if 0 <= index < len(records)
    ]
    candidates = [
        index
        for index in candidates
        if getattr(records[index], "camera_id", camera_id) == camera_id
    ]
    if not candidates:
        raise ValueError("no {} record exists for cam{}".format(name, camera_id))
    index = min(
        candidates, key=lambda candidate: abs(float(timestamps[candidate]) - timestamp)
    )
    delta = abs(float(timestamps[index]) - timestamp)
    if delta > tolerance_s:
        raise ValueError(
            "nearest {} for cam{} at {:.9f} is {:.9f} s away (limit {:.9f} s)".format(
                name, camera_id, timestamp, delta, tolerance_s
            )
        )
    return records[index]


def collect_bag_metadata(
    bag_path: Path,
    tracking_topic: str,
    model_pose_topic: str,
) -> Tuple[List[TrackingRecord], List[ModelFrameRecord]]:
    try:
        import rosbag
    except ImportError as exc:
        raise RuntimeError(
            "packaging the ROS capture requires the ROS 1 rosbag Python package"
        ) from exc
    tracking: List[TrackingRecord] = []
    model_frames: List[ModelFrameRecord] = []
    with rosbag.Bag(str(bag_path), "r") as bag:
        # Captures recorded before the rename hold the same messages under the legacy topic names.
        tracking_topic, model_pose_topic = current_topic(tracking_topic), current_topic(model_pose_topic)
        for topic, message, _ in bag.read_messages(
            topics=topic_aliases(tracking_topic) + topic_aliases(model_pose_topic)
        ):
            topic = current_topic(topic)
            if topic == tracking_topic:
                tracking.append(parse_output_state_message(message))
            elif topic == model_pose_topic:
                model_frames.extend(parse_model_pose_message(message))
    return deduplicate_tracking(tracking), deduplicate_model_frames(model_frames)


def collect_pose_depth_scale(
    bag_path: Path, pose_depth_scale_topic: str
) -> List[PoseDepthScaleRecord]:
    """Runtime Pose-derived Depth scale records; empty for captures without the topic."""
    try:
        import rosbag
    except ImportError as exc:
        raise RuntimeError(
            "packaging the ROS capture requires the ROS 1 rosbag Python package"
        ) from exc
    with rosbag.Bag(str(bag_path), "r") as bag:
        return [
            parse_pose_depth_scale_message(message)
            for _, message, _ in bag.read_messages(topics=topic_aliases(pose_depth_scale_topic))
        ]


def iter_bag_depth(bag_path: Path, depth_topic: str) -> Iterator[DepthRecord]:
    try:
        import rosbag
    except ImportError as exc:
        raise RuntimeError(
            "packaging the ROS capture requires the ROS 1 rosbag Python package"
        ) from exc
    with rosbag.Bag(str(bag_path), "r") as bag:
        for _, message, _ in bag.read_messages(topics=topic_aliases(depth_topic)):
            yield parse_depth_message(message)


def _tracking_arrays(records: Sequence[TrackingRecord]) -> Mapping[str, np.ndarray]:
    if not records:
        raise ValueError("capture contains no VIStream output-state records")
    return {
        "timestamp_camera": np.asarray(
            [record.timestamp_camera for record in records], dtype=np.float64
        ),
        "timestamp_imu": np.asarray(
            [record.timestamp_imu for record in records], dtype=np.float64
        ),
        "q_GtoI_xyzw": np.stack([record.q_GtoI_xyzw for record in records]),
        "p_IinG_m": np.stack([record.p_IinG_m for record in records]),
        "v_IinG_mps": np.stack([record.v_IinG_mps for record in records]),
        "bg_radps": np.stack([record.bg_radps for record in records]),
        "ba_mps2": np.stack([record.ba_mps2 for record in records]),
        "model_to_metric": np.asarray(
            [record.model_to_metric for record in records], dtype=np.float64
        ),
        "model_to_metric_valid": np.asarray(
            [record.model_to_metric_valid for record in records], dtype=np.uint8
        ),
        "T_G_C": np.stack([record.T_G_C for record in records]),
    }


def _append(dataset: object, value: np.ndarray) -> None:
    next_index = dataset.shape[0]
    dataset.resize(next_index + 1, axis=0)
    dataset[next_index] = value


def write_artifact(
    output_path: Path,
    initialization_path: Path,
    manifest_path: Optional[Path],
    tracking_records: Sequence[TrackingRecord],
    model_frame_records: Sequence[ModelFrameRecord],
    depth_records: Iterable[DepthRecord],
    *,
    pose_tolerance_s: float = 1.0e-6,
    trajectory_tolerance_s: float = TRAJECTORY_MATCH_TOLERANCE_S,
    tracking_evaluation_timestamps_imu: Optional[Sequence[float]] = None,
    force: bool = False,
    source_bag_path: Optional[Path] = None,
    pose_depth_scale_records: Optional[Sequence[PoseDepthScaleRecord]] = None,
) -> Mapping[str, int]:
    if not np.isfinite(pose_tolerance_s) or pose_tolerance_s < 0.0:
        raise ValueError("pose_tolerance_s must be finite and non-negative")
    output_path = output_path.expanduser().resolve()
    initialization_path = initialization_path.expanduser().resolve()
    if not initialization_path.is_file():
        raise FileNotFoundError(
            "initialization result not found: {}".format(initialization_path)
        )
    if output_path.exists() and not force:
        raise FileExistsError(
            "output already exists (pass --force to replace): {}".format(output_path)
        )
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("writing *.vistream.h5 requires the h5py package") from exc

    pose_depth_scale_records = list(pose_depth_scale_records or [])
    if pose_depth_scale_records:
        policies = {
            (record.window_intervals, record.minimum_vio_displacement_m)
            for record in pose_depth_scale_records
        }
        if len(policies) != 1:
            raise ValueError("Pose-derived Depth scale records mix window policies")
    initialization_text = initialization_path.read_text(encoding="utf-8")
    tracking_records = deduplicate_tracking(tracking_records)
    model_frame_records = deduplicate_model_frames(model_frame_records)
    tracking_arrays = _tracking_arrays(tracking_records)
    if tracking_evaluation_timestamps_imu is None:
        tracking_evaluation_timestamps_imu = parse_estimate_trajectory_timestamps(
            initialization_text
        )
    evaluation_eligible = tracking_evaluation_mask(
        tracking_records,
        tracking_evaluation_timestamps_imu,
        trajectory_tolerance_s,
    )
    tracking_arrays = dict(tracking_arrays)
    tracking_arrays["evaluation_eligible"] = evaluation_eligible
    if not model_frame_records:
        raise ValueError("capture contains no model-pose/intrinsics records")
    tracking_timestamps = tracking_arrays["timestamp_camera"]
    model_timestamps = np.asarray(
        [record.timestamp_camera for record in model_frame_records], dtype=np.float64
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=output_path.name + ".", suffix=".tmp", dir=str(output_path.parent)
    )
    os.close(descriptor)
    os.unlink(temporary_name)
    frame_count = 0
    source_depth_message_count = 0
    skipped_depth_without_tracking_pose = 0
    duplicate_depth_update_count = 0
    depth_indices: Dict[Tuple[int, float], int] = {}
    try:
        with h5py.File(temporary_name, "w") as handle:
            handle.attrs["schema_name"] = RUN_SCHEMA_NAME
            handle.attrs["schema_version"] = np.uint32(RUN_SCHEMA_VERSION)
            handle.attrs["status"] = "complete"
            handle.attrs["created_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
            handle.attrs["coordinate_frame"] = "G"
            if source_bag_path is not None:
                source = source_bag_path.expanduser().resolve()
                handle.attrs["source_capture_path"] = str(source)
                handle.attrs["source_capture_size_bytes"] = np.uint64(
                    source.stat().st_size
                )

            strings = h5py.string_dtype(encoding="utf-8")
            initialization = handle.create_group("initialization")
            initialization.attrs["format"] = "estimate.sections.v1"
            initialization.create_dataset(
                "summary_text",
                data=initialization_text,
                dtype=strings,
            )
            metadata = handle.create_group("metadata")
            if manifest_path is not None:
                manifest = manifest_path.expanduser().resolve()
                if not manifest.is_file():
                    raise FileNotFoundError(
                        "run manifest not found: {}".format(manifest)
                    )
                metadata.create_dataset(
                    "run_manifest_text",
                    data=manifest.read_text(encoding="utf-8"),
                    dtype=strings,
                )

            tracking = handle.create_group("tracking")
            tracking.attrs["pose_convention"] = (
                "T_G_C maps camera coordinates into global coordinates"
            )
            tracking.attrs["translation_unit"] = "m"
            tracking.attrs["model_to_metric_unit"] = "m/model_unit"
            tracking.attrs["timestamp_camera_clock"] = (
                "estimator camera measurement time"
            )
            tracking.attrs["timestamp_imu_clock"] = (
                "camera time plus estimated calib_dt_CAMtoIMU"
            )
            tracking.attrs["evaluation_population"] = (
                "records matching runtime rows under initialization/summary_text # Est Traj"
            )
            tracking.attrs["evaluation_eligible_count"] = np.uint64(
                np.count_nonzero(evaluation_eligible)
            )
            for name, values in tracking_arrays.items():
                tracking.create_dataset(name, data=values)

            if pose_depth_scale_records:
                scale_group = handle.create_group("pose_depth_scale")
                window, minimum = next(iter(policies))
                scale_group.attrs["schema"] = POSE_DEPTH_SCALE_SCHEMA_LABEL
                scale_group.attrs["window_intervals"] = np.uint32(window)
                scale_group.attrs["minimum_vio_displacement_m"] = minimum
                scale_group.attrs["decision_names"] = ",".join(POSE_DEPTH_SCALE_DECISIONS)
                scale_group.attrs["definition"] = (
                    "Runtime causal path-length window: sum of admissible same-snapshot VIO "
                    "camera-centre displacements over the sum of model camera-centre "
                    "displacements, per model session; held without an admissible step. "
                    "Multiplies camera-z model Depth only; never used by the estimator."
                )
                columns = {
                    "timestamp_camera": ("f8", lambda r: r.timestamp_camera),
                    "model_session_epoch": ("u4", lambda r: r.model_session_epoch),
                    "step_available": ("u1", lambda r: r.step_available),
                    "vio_displacement_m": ("f8", lambda r: r.vio_displacement_m),
                    "model_displacement": ("f8", lambda r: r.model_displacement),
                    "step_admissible": ("u1", lambda r: r.step_admissible),
                    "window_admissible_steps": ("u4", lambda r: r.window_admissible_steps),
                    "window_scale": ("f8", lambda r: r.window_scale),
                    "applied_scale": ("f8", lambda r: r.applied_scale),
                    "applied_valid": ("u1", lambda r: r.applied_valid),
                    "decision": ("u1", lambda r: r.decision),
                }
                for name, (dtype, field) in columns.items():
                    scale_group.create_dataset(
                        name,
                        data=np.asarray(
                            [field(record) for record in pose_depth_scale_records],
                            dtype=dtype,
                        ),
                    )

            reconstruction = handle.create_group("reconstruction")
            reconstruction.attrs["representation"] = "depth-only"
            reconstruction.attrs["depth_convention"] = "camera_z"
            reconstruction.attrs["depth_unit"] = "model_unit"
            reconstruction.attrs["pose_convention"] = "T_G_C"
            reconstruction.attrs["pose_translation_unit"] = "m"
            reconstruction.attrs["pointcloud_stored"] = np.uint8(0)
            reconstruction.attrs["chunk_partitioned"] = np.uint8(0)
            timestamp_dataset = reconstruction.create_dataset(
                "timestamp_camera", shape=(0,), maxshape=(None,), dtype="f8"
            )
            camera_dataset = reconstruction.create_dataset(
                "camera_id", shape=(0,), maxshape=(None,), dtype="i4"
            )
            intrinsics_dataset = reconstruction.create_dataset(
                "intrinsics", shape=(0, 3, 3), maxshape=(None, 3, 3), dtype="f8"
            )
            pose_dataset = reconstruction.create_dataset(
                "T_G_C", shape=(0, 4, 4), maxshape=(None, 4, 4), dtype="f8"
            )
            depth_dataset = None
            confidence_dataset = None

            for depth_record in depth_records:
                source_depth_message_count += 1
                key = (depth_record.camera_id, depth_record.timestamp_camera)
                if depth_record.camera_id != 0:
                    raise ValueError(
                        "run schema v1 currently supports reconstruction camera cam0 only"
                    )
                model_record = nearest_record(
                    depth_record.timestamp_camera,
                    depth_record.camera_id,
                    model_frame_records,
                    model_timestamps,
                    pose_tolerance_s,
                    "model intrinsics",
                )
                try:
                    tracking_record = nearest_record(
                        depth_record.timestamp_camera,
                        depth_record.camera_id,
                        tracking_records,
                        tracking_timestamps,
                        pose_tolerance_s,
                        "tracking pose",
                    )
                except ValueError:
                    # The model is reset and queried again on each initializer
                    # attempt. Rejected attempts legitimately emit Depth but
                    # never acquire a global VIO pose, so they are transport
                    # records rather than materializable reconstruction frames.
                    skipped_depth_without_tracking_pose += 1
                    continue
                depth = np.asarray(depth_record.depth_model, dtype=np.float32)
                confidence = np.asarray(depth_record.confidence, dtype=np.float32)
                if depth.ndim != 2 or confidence.shape != depth.shape:
                    raise ValueError(
                        "depth and confidence must have matching (H, W) shapes"
                    )
                if depth_dataset is None:
                    height, width = depth.shape
                    chunks = (1, min(height, 256), min(width, 256))
                    depth_dataset = reconstruction.create_dataset(
                        "depth_model",
                        shape=(0, height, width),
                        maxshape=(None, height, width),
                        chunks=chunks,
                        compression="lzf",
                        dtype="f4",
                    )
                    confidence_dataset = reconstruction.create_dataset(
                        "confidence",
                        shape=(0, height, width),
                        maxshape=(None, height, width),
                        chunks=chunks,
                        compression="lzf",
                        dtype="f4",
                    )
                elif depth.shape != depth_dataset.shape[1:]:
                    raise ValueError(
                        "all reconstruction frames must share one resolution in schema v1; got {} after {}".format(
                            depth.shape, depth_dataset.shape[1:]
                        )
                    )
                if key in depth_indices:
                    frame_index = depth_indices[key]
                    timestamp_dataset[frame_index] = depth_record.timestamp_camera
                    camera_dataset[frame_index] = depth_record.camera_id
                    intrinsics_dataset[frame_index] = model_record.intrinsics
                    pose_dataset[frame_index] = tracking_record.T_G_C
                    depth_dataset[frame_index] = depth
                    confidence_dataset[frame_index] = confidence
                    duplicate_depth_update_count += 1
                else:
                    frame_index = frame_count
                    depth_indices[key] = frame_index
                    _append(
                        timestamp_dataset, np.asarray(depth_record.timestamp_camera)
                    )
                    _append(
                        camera_dataset,
                        np.asarray(depth_record.camera_id, dtype=np.int32),
                    )
                    _append(intrinsics_dataset, model_record.intrinsics)
                    _append(pose_dataset, tracking_record.T_G_C)
                    _append(depth_dataset, depth)
                    _append(confidence_dataset, confidence)
                    frame_count += 1

            if frame_count == 0:
                raise ValueError(
                    "capture contains no depth records with associated tracking poses"
                )
            reconstruction.attrs["source_depth_message_count"] = np.uint64(
                source_depth_message_count
            )
            reconstruction.attrs["skipped_depth_without_tracking_pose"] = np.uint64(
                skipped_depth_without_tracking_pose
            )
            reconstruction.attrs["duplicate_depth_update_count"] = np.uint64(
                duplicate_depth_update_count
            )
            if pose_depth_scale_records:
                # Each Depth frame takes the decision recorded for its own model prediction;
                # rejected out-of-order or invalid records never define a frame scale.
                usable = [
                    record
                    for record in pose_depth_scale_records
                    if POSE_DEPTH_SCALE_DECISIONS[record.decision]
                    in ("no_previous_pair", "accepted", "no_admissible_step")
                ]
                by_time = {}
                for record in usable:
                    by_time.setdefault(record.timestamp_camera, record)
                record_times = np.asarray(sorted(by_time), dtype=np.float64)
                frame_scale = np.full(frame_count, np.nan)
                frame_valid = np.zeros(frame_count, dtype=np.uint8)
                for index, timestamp in enumerate(timestamp_dataset[:]):
                    if record_times.size == 0:
                        break
                    nearest = int(np.argmin(np.abs(record_times - timestamp)))
                    if abs(record_times[nearest] - timestamp) > pose_tolerance_s:
                        continue
                    record = by_time[float(record_times[nearest])]
                    if record.applied_valid:
                        frame_scale[index] = record.applied_scale
                        frame_valid[index] = 1
                reconstruction.create_dataset("pose_depth_scale", data=frame_scale)
                reconstruction.create_dataset("pose_depth_scale_valid", data=frame_valid)
                pose_depth_scale_frames = int(frame_valid.sum())
            handle.flush()
        os.replace(temporary_name, str(output_path))
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    summary = {
        "tracking_records": len(tracking_records),
        "tracking_evaluation_records": int(np.count_nonzero(evaluation_eligible)),
        "depth_frames": frame_count,
        "source_depth_messages": source_depth_message_count,
        "skipped_unposed_depth_frames": skipped_depth_without_tracking_pose,
        "duplicate_depth_updates": duplicate_depth_update_count,
    }
    if pose_depth_scale_records:
        summary["pose_depth_scale_records"] = len(pose_depth_scale_records)
        summary["pose_depth_scale_frames"] = pose_depth_scale_frames
    return summary


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--bag", type=Path, help="ROS capture; defaults to RUN_DIR/" + CAPTURE_BAG
    )
    parser.add_argument(
        "--initialization", type=Path, help="defaults to RUN_DIR/" + ESTIMATE
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="defaults to RUN_DIR/run_manifest.env when present",
    )
    parser.add_argument(
        "--output", type=Path, help="defaults to RUN_DIR/run.vistream.h5"
    )
    parser.add_argument(
        "--tracking-topic", default=ESTIMATOR_OUTPUT_STATE_TOPIC
    )
    parser.add_argument("--model-pose-topic", default=FF3D_POSES_TOPIC)
    parser.add_argument(
        "--pose-depth-scale-topic",
        default=ESTIMATOR_POSE_DEPTH_SCALE_TOPIC,
    )
    parser.add_argument("--depth-topic", default=FF3D_DEPTH_TOPIC)
    parser.add_argument(
        "--pose-tolerance",
        type=float,
        default=1.0e-6,
        help="timestamp association limit in seconds",
    )
    parser.add_argument(
        "--trajectory-tolerance",
        type=float,
        default=TRAJECTORY_MATCH_TOLERANCE_S,
        help="match limit between # Est Traj and output-state IMU timestamps",
    )
    parser.add_argument("--force", action="store_true")
    return parser


def run(arguments: argparse.Namespace) -> Mapping[str, int]:
    run_dir = arguments.run_dir.expanduser().resolve()
    bag_path = (arguments.bag or run_file(run_dir, CAPTURE_BAG)).expanduser().resolve()
    initialization_path = (
        (arguments.initialization or run_file(run_dir, ESTIMATE)).expanduser().resolve()
    )
    output_path = (
        (arguments.output or run_dir / "run.vistream.h5").expanduser().resolve()
    )
    default_manifest = run_dir / "run_manifest.env"
    manifest_path = (
        arguments.manifest.expanduser().resolve()
        if arguments.manifest
        else (default_manifest if default_manifest.is_file() else None)
    )
    if not bag_path.is_file():
        raise FileNotFoundError("ROS capture not found: {}".format(bag_path))
    tracking, model_frames = collect_bag_metadata(
        bag_path, arguments.tracking_topic, arguments.model_pose_topic
    )
    return write_artifact(
        output_path,
        initialization_path,
        manifest_path,
        tracking,
        model_frames,
        iter_bag_depth(bag_path, arguments.depth_topic),
        pose_tolerance_s=arguments.pose_tolerance,
        trajectory_tolerance_s=arguments.trajectory_tolerance,
        force=arguments.force,
        source_bag_path=bag_path,
        pose_depth_scale_records=collect_pose_depth_scale(
            bag_path, arguments.pose_depth_scale_topic
        ),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = make_parser()
    arguments = parser.parse_args(argv)
    try:
        summary = run(arguments)
        output = arguments.output or arguments.run_dir / "run.vistream.h5"
        print(
            "Wrote {} ({} tracking records, {} evaluation eligible, {} depth frames; {} unposed skipped, {} duplicates updated)".format(
                output,
                summary["tracking_records"],
                summary["tracking_evaluation_records"],
                summary["depth_frames"],
                summary["skipped_unposed_depth_frames"],
                summary["duplicate_depth_updates"],
            )
        )
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
