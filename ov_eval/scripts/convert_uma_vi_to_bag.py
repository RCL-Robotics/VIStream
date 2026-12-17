#!/usr/bin/env python3
"""Convert one extracted UMA-VI sequence into a deterministic monocular ROS bag.

The default camera is the physical left uEye camera, ``cam2``.  Its official
topic and calibration are used unchanged by ``config/uma_vi``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import math
import os
import re
import statistics
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


CAMERA_RESOLUTIONS = {
    "cam0": (1024, 768),  # left Bumblebee color camera
    "cam2": (752, 480),   # left uEye monochrome camera
}


@dataclass(frozen=True)
class CameraRecord:
    timestamp_ns: int
    filename: str
    exposure_ns: Optional[str]


@dataclass(frozen=True)
class StreamSummary:
    csv_rows: int
    written_rows: int
    missing_rows: int
    first_timestamp_ns: int
    last_timestamp_ns: int
    median_period_seconds: float


@dataclass(frozen=True)
class Inspection:
    camera_records: Tuple[CameraRecord, ...]
    camera: StreamSummary
    imu: StreamSummary


def _column(header: Sequence[str], fragment: str) -> int:
    normalized = [value.strip().lower().lstrip("#") for value in header]
    matches = [index for index, value in enumerate(normalized) if fragment in value]
    if len(matches) != 1:
        raise ValueError("expected one {!r} column, found {} in {}".format(fragment, len(matches), header))
    return matches[0]


def _strict_timestamp(value: str, source: Path, line_number: int, previous: Optional[int]) -> int:
    try:
        timestamp = int(value)
    except ValueError as exc:
        raise ValueError("{}:{} has invalid nanosecond timestamp {!r}".format(source, line_number, value)) from exc
    if timestamp < 0:
        raise ValueError("{}:{} has a negative timestamp".format(source, line_number))
    if previous is not None and timestamp <= previous:
        raise ValueError("{}:{} timestamps are not strictly increasing".format(source, line_number))
    return timestamp


def _period(timestamps: Sequence[int]) -> float:
    if len(timestamps) < 2:
        return 0.0
    return statistics.median(b - a for a, b in zip(timestamps, timestamps[1:])) * 1e-9


def inspect_camera(sequence: Path, camera: str, allow_missing: bool) -> Tuple[Tuple[CameraRecord, ...], StreamSummary]:
    csv_path = sequence / camera / "data.csv"
    data_dir = sequence / camera / "data"
    if not csv_path.is_file():
        raise FileNotFoundError("camera CSV not found: {}".format(csv_path))
    if not data_dir.is_dir():
        raise FileNotFoundError("camera image directory not found: {}".format(data_dir))

    records: List[CameraRecord] = []
    missing: List[str] = []
    csv_timestamps: List[int] = []
    previous: Optional[int] = None
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise ValueError("empty camera CSV: {}".format(csv_path))
        timestamp_index = _column(header, "timestamp")
        filename_index = _column(header, "filename")
        exposure_matches = [i for i, value in enumerate(header) if "exposure" in value.lower()]
        exposure_index = exposure_matches[0] if len(exposure_matches) == 1 else None
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            required = max(timestamp_index, filename_index, exposure_index or 0)
            if len(row) <= required:
                raise ValueError("{}:{} has too few columns".format(csv_path, line_number))
            timestamp = _strict_timestamp(row[timestamp_index].strip(), csv_path, line_number, previous)
            previous = timestamp
            csv_timestamps.append(timestamp)
            filename = row[filename_index].strip()
            if Path(filename).name != filename or not re.fullmatch(r"[0-9]+\.(png|jpg|jpeg)", filename, re.IGNORECASE):
                raise ValueError("{}:{} has unsafe image filename {!r}".format(csv_path, line_number, filename))
            image_path = data_dir / filename
            if not image_path.is_file():
                if len(missing) < 10:
                    missing.append(filename)
                continue
            exposure = row[exposure_index].strip() if exposure_index is not None else None
            records.append(CameraRecord(timestamp, filename, exposure))

    if not csv_timestamps:
        raise ValueError("camera CSV has no data rows: {}".format(csv_path))
    missing_count = len(csv_timestamps) - len(records)
    if missing_count and not allow_missing:
        raise ValueError(
            "{} references {} missing images (examples: {}); use --allow-missing-images only for the official sparse sample".format(
                csv_path, missing_count, ", ".join(missing)
            )
        )
    if not records:
        raise ValueError("no referenced camera images are present in {}".format(data_dir))

    written_timestamps = [record.timestamp_ns for record in records]
    summary = StreamSummary(
        csv_rows=len(csv_timestamps),
        written_rows=len(records),
        missing_rows=missing_count,
        first_timestamp_ns=written_timestamps[0],
        last_timestamp_ns=written_timestamps[-1],
        median_period_seconds=_period(written_timestamps),
    )
    return tuple(records), summary


def _iter_imu_rows(csv_path: Path) -> Iterator[Tuple[int, Tuple[float, float, float, float, float, float]]]:
    previous: Optional[int] = None
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or len(header) < 7:
            raise ValueError("invalid IMU CSV header: {}".format(csv_path))
        timestamp_index = _column(header, "timestamp")
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) < 7:
                raise ValueError("{}:{} has too few columns".format(csv_path, line_number))
            timestamp = _strict_timestamp(row[timestamp_index].strip(), csv_path, line_number, previous)
            previous = timestamp
            try:
                values = tuple(float(value) for value in row[1:7])
            except ValueError as exc:
                raise ValueError("{}:{} has a non-numeric IMU value".format(csv_path, line_number)) from exc
            if not all(math.isfinite(value) for value in values):
                raise ValueError("{}:{} has a non-finite IMU value".format(csv_path, line_number))
            yield timestamp, values  # type: ignore[misc]


def inspect_imu(sequence: Path) -> StreamSummary:
    csv_path = sequence / "imu0" / "data.csv"
    if not csv_path.is_file():
        raise FileNotFoundError("IMU CSV not found: {}".format(csv_path))
    count = 0
    first = 0
    last = 0
    periods: List[int] = []
    previous: Optional[int] = None
    for timestamp, _ in _iter_imu_rows(csv_path):
        if count == 0:
            first = timestamp
        if previous is not None:
            periods.append(timestamp - previous)
        previous = timestamp
        last = timestamp
        count += 1
    if count == 0:
        raise ValueError("IMU CSV has no data rows: {}".format(csv_path))
    return StreamSummary(
        csv_rows=count,
        written_rows=count,
        missing_rows=0,
        first_timestamp_ns=first,
        last_timestamp_ns=last,
        median_period_seconds=(statistics.median(periods) * 1e-9 if periods else 0.0),
    )


def inspect_sequence(sequence: Path, camera: str, allow_missing: bool) -> Inspection:
    sequence = sequence.resolve()
    records, camera_summary = inspect_camera(sequence, camera, allow_missing)
    imu_summary = inspect_imu(sequence)
    return Inspection(records, camera_summary, imu_summary)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ros_time(rospy_module, timestamp_ns: int):
    seconds, nanoseconds = divmod(timestamp_ns, 1_000_000_000)
    return rospy_module.Time(secs=seconds, nsecs=nanoseconds)


def _camera_message(cv2_module, image_type, rospy_module, image_path: Path, record: CameraRecord, camera: str, sequence: int):
    image = cv2_module.imread(str(image_path), cv2_module.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("OpenCV could not decode {}".format(image_path))
    expected = CAMERA_RESOLUTIONS.get(camera)
    if expected is not None and (image.shape[1], image.shape[0]) != expected:
        raise ValueError(
            "{} has resolution {}x{}, expected {}x{}".format(
                image_path, image.shape[1], image.shape[0], expected[0], expected[1]
            )
        )
    if image.dtype.name != "uint8":
        raise ValueError("{} is {}, expected uint8".format(image_path, image.dtype))
    if image.ndim == 2:
        encoding = "mono8"
        step = image.shape[1]
    elif image.ndim == 3 and image.shape[2] == 3:
        encoding = "bgr8"
        step = image.shape[1] * 3
    else:
        raise ValueError("{} has unsupported shape {}".format(image_path, image.shape))
    message = image_type()
    message.header.seq = sequence
    message.header.stamp = _ros_time(rospy_module, record.timestamp_ns)
    # Preserve the official converter convention: frame_id stores exposure ns.
    message.header.frame_id = record.exposure_ns if record.exposure_ns is not None else camera
    message.height = image.shape[0]
    message.width = image.shape[1]
    message.encoding = encoding
    message.is_bigendian = 0
    message.step = step
    message.data = image.tobytes(order="C")
    return message


def _imu_message(imu_type, rospy_module, timestamp_ns: int, values: Sequence[float], sequence: int):
    message = imu_type()
    message.header.seq = sequence
    message.header.stamp = _ros_time(rospy_module, timestamp_ns)
    message.header.frame_id = "imu0"
    message.angular_velocity.x, message.angular_velocity.y, message.angular_velocity.z = values[:3]
    message.linear_acceleration.x, message.linear_acceleration.y, message.linear_acceleration.z = values[3:]
    return message


def write_bag(sequence: Path, output: Path, camera: str, topic: str, compression: str, inspection: Inspection) -> None:
    try:
        import cv2
        import rosbag
        import rospy
        from sensor_msgs.msg import Image, Imu
    except ImportError as exc:
        raise RuntimeError("ROS Noetic Python packages are required; run this script with /usr/bin/python3") from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_handle = tempfile.NamedTemporaryFile(prefix=output.name + ".", suffix=".partial", dir=str(output.parent), delete=False)
    temporary = Path(temporary_handle.name)
    temporary_handle.close()
    camera_data = sequence / camera / "data"
    camera_rows = ((record.timestamp_ns, 0, record) for record in inspection.camera_records)
    imu_rows = ((timestamp, 1, values) for timestamp, values in _iter_imu_rows(sequence / "imu0" / "data.csv"))
    camera_sequence = 0
    imu_sequence = 0
    try:
        with rosbag.Bag(str(temporary), "w", compression=compression) as bag:
            for timestamp, kind, payload in heapq.merge(camera_rows, imu_rows):
                stamp = _ros_time(rospy, timestamp)
                if kind == 0:
                    record = payload
                    message = _camera_message(cv2, Image, rospy, camera_data / record.filename, record, camera, camera_sequence)
                    bag.write(topic, message, t=stamp)
                    camera_sequence += 1
                else:
                    message = _imu_message(Imu, rospy, timestamp, payload, imu_sequence)
                    bag.write("/imu0/data", message, t=stamp)
                    imu_sequence += 1
        os.replace(str(temporary), str(output))
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_manifest(path: Path, sequence: Path, output: Path, camera: str, topic: str, compression: str, inspection: Inspection) -> None:
    payload: Dict[str, object] = {
        "format": "uma-vi-monocular-rosbag-v1",
        "source_sequence": str(sequence.resolve()),
        "output_bag": str(output.resolve()),
        "camera": camera,
        "camera_topic": topic,
        "imu_topic": "/imu0/data",
        "compression": compression,
        "camera_csv_sha256": _sha256(sequence / camera / "data.csv"),
        "imu_csv_sha256": _sha256(sequence / "imu0" / "data.csv"),
        "camera_summary": asdict(inspection.camera),
        "imu_summary": asdict(inspection.imu),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        prefix=path.name + ".",
        suffix=".partial",
        dir=str(path.parent),
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(str(temporary), str(path))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path, help="extracted UMA-VI sequence directory")
    parser.add_argument("output", type=Path, help="output .bag path")
    parser.add_argument("--camera", default="cam2", choices=tuple(CAMERA_RESOLUTIONS), help="physical dataset camera")
    parser.add_argument("--camera-topic", help="ROS image topic; defaults to /CAMERA/image_raw")
    parser.add_argument("--compression", choices=("none", "bz2", "lz4"), default="lz4")
    parser.add_argument(
        "--allow-missing-images",
        action="store_true",
        help="write only present images; intended for the official sparse sample.zip, never a normal full sequence",
    )
    parser.add_argument("--force", action="store_true", help="atomically replace an existing output bag and manifest")
    parser.add_argument("--dry-run", action="store_true", help="validate and summarize without writing a bag")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = make_parser().parse_args(argv)
    sequence = arguments.sequence.expanduser().resolve()
    output = arguments.output.expanduser().resolve()
    if output.suffix != ".bag":
        raise ValueError("output must end in .bag: {}".format(output))
    manifest = output.with_suffix(".manifest.json")
    if not arguments.dry_run and not arguments.force:
        for path in (output, manifest):
            if path.exists():
                raise FileExistsError("refusing to replace {}; pass --force explicitly".format(path))
    topic = arguments.camera_topic or "/{}/image_raw".format(arguments.camera)
    if not topic.startswith("/"):
        raise ValueError("camera topic must be absolute: {}".format(topic))

    inspection = inspect_sequence(sequence, arguments.camera, arguments.allow_missing_images)
    print("UMA-VI preflight passed")
    print("  sequence: {}".format(sequence))
    print(
        "  camera: {} on {} ({} present / {} CSV rows, median {:.6f}s)".format(
            arguments.camera,
            topic,
            inspection.camera.written_rows,
            inspection.camera.csv_rows,
            inspection.camera.median_period_seconds,
        )
    )
    print(
        "  IMU: /imu0/data ({} rows, median {:.6f}s)".format(
            inspection.imu.written_rows, inspection.imu.median_period_seconds
        )
    )
    if inspection.camera.missing_rows:
        print("  missing camera rows skipped: {}".format(inspection.camera.missing_rows))
    if arguments.dry_run:
        return 0

    write_bag(sequence, output, arguments.camera, topic, arguments.compression, inspection)
    write_manifest(manifest, sequence, output, arguments.camera, topic, arguments.compression, inspection)
    print("  bag: {}".format(output))
    print("  manifest: {}".format(manifest))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        sys.exit(2)
