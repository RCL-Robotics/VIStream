#!/usr/bin/env python3
"""Stream every eligible Depth pixel into memory-mappable cloud arrays.

The native eligibility and depth gate of visualize_vistream_pointcloud.py are
preserved. Every frame keeps its native float32 XYZ at its own scale, the
runtime scale packaged in the run (``display.scale_mode: per_frame``). Colors
use the camera preprocessing of vistream_image_preprocess.py and exact JPEG
timestamp association.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import zipfile

import cv2
import h5py
import numpy as np
import yaml

import recolor_vistream_pointcloud as recolor
import vistream_image_preprocess as preprocess
import visualize_vistream_pointcloud as native
from vistream_pose_scale import (
    check_runtime_configuration,
    hold_previous_configured,
    runtime_frame_scales,
    runtime_held_rows,
    scale_source,
    validate_pose_sidecar,
)


PER_FRAME_SELECTION = "per-frame packaged runtime pose_depth_scale, also used for XYZ"
PER_FRAME_XYZ = (
    "native_float32_XYZ = float32(R_G_C @ (native_scale * Depth * inverse(K) "
    "@ [column, row, 1]) + p_camera); no remap"
)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def file_record(path, relative_to=None):
    return {
        "path": str(path if relative_to is None else path.relative_to(relative_to)),
        "sha256": preprocess.sha256_file(path),
        "bytes": path.stat().st_size,
    }


def check_display_scale(cfg):
    """Require ``display.scale_mode: per_frame`` (the default) and no fixed scale."""
    display = cfg["display"]
    if display.get("scale_mode", "per_frame") != "per_frame":
        raise ValueError("display.scale_mode must be per_frame")
    if display.get("fixed_scale") is not None:
        raise ValueError("per_frame display scale requires fixed_scale absent or null")


def eligible_frames(h5, poses, cfg):
    """Apply the same sidecar, pose, acceptance, and scale checks as the native exporter.

    Also returns the runtime scale policy packaged in the run.
    """
    name = h5.attrs.get("schema_name")
    if isinstance(name, bytes):
        name = name.decode()
    if name != "vistream.run" or int(h5.attrs.get("schema_version", -1)) != 1:
        raise ValueError("expected vistream.run v1")
    rec, track = h5["reconstruction"], h5["tracking"]
    tolerance = cfg["scale"]["timestamp_tolerance_s"]
    scale_source(cfg["scale"])
    hold_previous = hold_previous_configured(cfg["scale"])
    frame_scales, policy = runtime_frame_scales(h5, hold_previous)
    held = runtime_held_rows(h5, frame_scales)
    check_runtime_configuration(cfg["scale"], policy)
    ti, matched = native.nearest_indices(
        track["timestamp_camera"][:], poses["timestamps_camera"], tolerance
    )
    if not matched.all() or not np.allclose(
        track["T_G_C"][:][ti], poses["T_vio"], atol=1e-10, rtol=0
    ):
        raise ValueError("pose sidecar does not match tracking camera poses")
    if (
        "evaluation_eligible" in track
        and not track["evaluation_eligible"][:].astype(bool)[ti].all()
    ):
        raise ValueError("pose sidecar includes ineligible tracking poses")
    times, intrinsics, cameras = (
        rec["timestamp_camera"][:],
        rec["intrinsics"][:],
        rec["T_G_C"][:],
    )
    # A late Depth frame (such as an initialization frame) may be stored out of order.
    if not np.isfinite(times).all() or len(np.unique(times)) != len(times):
        raise ValueError("Depth timestamps must be finite and distinct")
    if rec["depth_model"].shape != (len(times), *cfg["expected"]["depth_grid"]):
        raise ValueError("Depth grid differs from the configured depth_grid")
    if rec["confidence"].shape != rec["depth_model"].shape:
        raise ValueError("confidence grid differs from Depth")
    if intrinsics.shape != (len(times), 3, 3) or cameras.shape != (len(times), 4, 4):
        raise ValueError("invalid reconstruction pose/intrinsics shapes")
    prediction, matched = native.nearest_indices(
        poses["timestamps_camera"], times, tolerance
    )
    accepted = (
        rec["accepted"][:].astype(bool)
        if "accepted" in rec
        else np.ones(len(times), dtype=bool)
    )
    if accepted.shape != times.shape:
        raise ValueError("accepted mask differs from Depth timeline")
    selected = np.flatnonzero(matched & accepted & np.isfinite(frame_scales))
    # Exported frames feed time-ordered association and neighbor-frame filters.
    if np.any(np.diff(times[selected]) <= 0):
        raise ValueError("eligible Depth timestamps must be increasing")
    if len(selected) != cfg["expected"]["eligible_depth_frames"]:
        raise ValueError("eligible frame count changed")
    result = []
    for frame in selected:
        pred = prediction[frame]
        if not np.allclose(cameras[frame], poses["T_vio"][pred], atol=1e-10, rtol=0):
            raise ValueError("Depth camera pose differs from scale timeline")
        result.append(
            {
                "frame_index": int(frame),
                "prediction_index": int(poses["model_indices"][pred]),
                "timestamp_camera": float(times[frame]),
                "native_scale": float(frame_scales[frame]),
                "T_G_C": cameras[frame].tolist(),
                "intrinsics": intrinsics[frame].tolist(),
            }
        )
        # The estimator left this frame without a scale; it holds an earlier frame's.
        if hold_previous and held[frame]:
            result[-1]["scale_held"] = True
    return result, policy


def points_for_frame(rec, frame, sampling):
    """Return one frame's XYZ, source pixels, and confidence.

    XYZ is the native float32 materialization at the frame's own scale.
    """
    fid = frame["frame_index"]
    confidence = rec["confidence"][fid]
    points, rows, columns = native.frame_points(
        rec["depth_model"][fid],
        np.asarray(frame["intrinsics"]),
        np.asarray(frame["T_G_C"], dtype=np.float64),
        frame["native_scale"],
        sampling,
        confidence,
    )
    return points, rows, columns, confidence[rows, columns].astype(np.float32)


def run(args):
    started = time.monotonic()
    config_path = args.config.expanduser().resolve()
    cfg = yaml.safe_load(config_path.read_text())
    base = args.base_dir.expanduser().resolve()
    files = {key: (base / value).resolve() for key, value in cfg["inputs"].items()}
    output = (base / cfg["output_dir"]).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory is not empty")
    if (
        cfg["sampling"]["pixel_stride"] != 1
        or cfg["sampling"]["frame_stride"] != 1
        or cfg["sampling"]["max_points"] is not None
        or cfg["sampling"]["voxel_size_m"] != 0
    ):
        raise ValueError("full-resolution export requires no sampling or point cap")
    check_display_scale(cfg)
    input_records = {key: file_record(path) for key, path in files.items()}
    for key, expected in cfg.get("input_sha256", {}).items():
        if input_records[key]["sha256"] != expected:
            raise ValueError("configured input SHA-256 mismatch: " + key)
    plan = preprocess.make_image_preprocess_plan(
        files["images.calibration"], files["images.estimator_config"]
    )
    if list(plan.output_roi[2:][::-1]) != cfg["expected"]["depth_grid"]:
        raise ValueError("preprocessing grid differs from the configured depth_grid")
    with np.load(files["poses"], allow_pickle=False) as sidecar:
        poses = {key: sidecar[key] for key in sidecar.files}
    validate_pose_sidecar(poses)
    with h5py.File(files["run"], "r") as h5:
        frames, policy = eligible_frames(h5, poses, cfg)
        rec = h5["reconstruction"]
        fx, fy, cx, cy = plan.output_intrinsics
        expected_k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        if any(
            not np.allclose(frame["intrinsics"], expected_k, rtol=0, atol=1e-4)
            for frame in frames
        ):
            raise ValueError("Depth intrinsics differ from RGB preprocessing")
        offset = 0
        for index, frame in enumerate(frames):
            points, _, _, _ = points_for_frame(rec, frame, cfg["sampling"])
            frame.update(start=offset, count=len(points))
            offset += len(points)
            if (index + 1) % 100 == 0 or index + 1 == len(frames):
                print(
                    "Counted {}/{} frames: {:,} points".format(
                        index + 1, len(frames), offset
                    ),
                    flush=True,
                )
        if not offset or any(frame["count"] == 0 for frame in frames):
            raise ValueError("empty eligible Depth frame")
        output.mkdir(parents=True, exist_ok=True)
        specs = {
            "xyz": (np.dtype("<f4"), (offset, 3)),
            "rgb": (np.dtype("u1"), (offset, 3)),
            "confidence": (np.dtype("<f4"), (offset,)),
            "pixel_indices": (np.dtype("<u4"), (offset,)),
        }
        arrays = {
            key: np.lib.format.open_memmap(
                str(output / (key + ".npy")), mode="w+", dtype=dtype, shape=shape
            )
            for key, (dtype, shape) in specs.items()
        }
        bounds_min, bounds_max = np.full(3, np.inf), np.full(3, -np.inf)
        height, width = cfg["expected"]["depth_grid"]
        with zipfile.ZipFile(files["images_zip"]) as archive:
            matches = recolor.associate_images(
                archive, [frame["timestamp_camera"] for frame in frames]
            )
            for index, (frame, match) in enumerate(zip(frames, matches)):
                points, rows, columns, confidence = points_for_frame(
                    rec, frame, cfg["sampling"]
                )
                if len(points) != frame["count"]:
                    raise ValueError("source changed between count and export passes")
                member, image_time, delta = match
                jpeg = archive.read(member)
                image = cv2.imdecode(
                    np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if image is None:
                    raise ValueError("cannot decode " + member.filename)
                processed = preprocess.apply_image_preprocess_plan(plan, image)
                if processed.shape != (height, width, 3):
                    raise ValueError("RGB grid differs from Depth")
                rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)[rows, columns]
                span = slice(frame["start"], frame["start"] + frame["count"])
                arrays["xyz"][span], arrays["rgb"][span], arrays["confidence"][span] = (
                    points,
                    rgb,
                    confidence,
                )
                arrays["pixel_indices"][span] = rows.astype(
                    np.uint32
                ) * width + columns.astype(np.uint32)
                bounds_min, bounds_max = np.minimum(
                    bounds_min, points.min(axis=0)
                ), np.maximum(bounds_max, points.max(axis=0))
                frame.update(
                    archive_member=member.filename,
                    image_timestamp_decimal=image_time,
                    timestamp_delta_s=delta,
                    jpeg_sha256=hashlib.sha256(jpeg).hexdigest(),
                    zip_crc32=member.CRC,
                )
                if (index + 1) % 100 == 0 or index + 1 == len(frames):
                    for array in arrays.values():
                        array.flush()
                    print(
                        "Exported {}/{} frames".format(index + 1, len(frames)),
                        flush=True,
                    )
    for key, path in files.items():
        if preprocess.sha256_file(path) != input_records[key]["sha256"]:
            raise ValueError("source changed during export: " + key)
    frame_path = output / "frames.json"
    write_json(frame_path, frames)
    source_files = [
        Path(__file__),
        Path(native.__file__),
        Path(preprocess.__file__),
        Path(recolor.__file__),
        Path(__file__).with_name("vistream_pose_scale.py"),
    ]
    result = {
        "schema_name": "vistream.fullres-pointcloud",
        "schema_version": 1,
        "points": offset,
        "depth_frames": len(frames),
        "fixed_scale": None,
        "bounds_xyz": [bounds_min.tolist(), bounds_max.tolist()],
        "arrays": {
            key: dict(
                file_record(output / (key + ".npy"), output),
                dtype=dtype.str,
                shape=list(shape),
            )
            for key, (dtype, shape) in specs.items()
        },
        "frames": file_record(frame_path, output),
        "geometry": {
            "coordinate_frame": "G",
            "units": "m",
            "gt_used": False,
            "depth_grid": [height, width],
            "eligible_source_pixels": len(frames) * height * width,
            "frame_order": "ascending Depth frame index",
            "pixel_order": "row-major surviving pixels",
            "pixel_index_formula": "row * width + column",
            "sampling": cfg["sampling"],
            "selection_depth_scale": PER_FRAME_SELECTION,
            "xyz_formula": PER_FRAME_XYZ,
        },
        "colors": {
            "label": recolor.COLOR_LABEL,
            "timestamp_tolerance_s": float(recolor.TIMESTAMP_TOLERANCE),
            "preprocessed_intrinsics": plan.output_intrinsics.tolist(),
        },
        "provenance": {
            "inputs": input_records,
            "config": file_record(config_path),
            "source_files": {path.name: file_record(path) for path in source_files},
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "opencv": cv2.__version__,
                "h5py": h5py.__version__,
                "PyYAML": yaml.__version__,
            },
            "elapsed_s": time.monotonic() - started,
        },
    }
    native_scales = [frame["native_scale"] for frame in frames]
    result["display_scale"] = {
        "mode": "per_frame",
        "source": scale_source(cfg["scale"]),
        "policy": policy,
        "frame_field": "native_scale",
        "min": float(np.min(native_scales)),
        "median": float(np.median(native_scales)),
        "max": float(np.max(native_scales)),
    }
    if hold_previous_configured(cfg["scale"]):
        result["display_scale"]["hold_previous"] = True
        result["display_scale"]["held_frames"] = sum(
            1 for frame in frames if frame.get("scale_held")
        )
    write_json(output / "manifest.json", result)
    print(
        json.dumps(
            {
                "manifest": str(output / "manifest.json"),
                "points": offset,
            }
        ),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
        parser.exit(2, "error: {}\n".format(error))


if __name__ == "__main__":
    main()
