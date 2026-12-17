#!/usr/bin/env python3
"""Recreate complete official RGB grids for a verified full-resolution cloud.

This preparation stage performs no sky inference or filtering. A completed
preprocessing.json binds the memory-mappable RGB grids to their source cloud,
source pixel associations, JPEG archive, and recorded preprocessing code.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import zipfile

import cv2
import numpy as np

import export_vistream_fullres_cloud as fullres
import recolor_vistream_pointcloud as recolor
import vistream_image_preprocess as preprocess


def prepare(args):
    started = time.monotonic()
    manifest_path = args.manifest.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("schema_name"), manifest.get("schema_version")) != (
        "vistream.fullres-pointcloud",
        1,
    ):
        raise ValueError("expected vistream.fullres-pointcloud v1")
    directory = manifest_path.parent
    output = args.output_dir.expanduser().resolve()
    grid_path, record_path = output / "rgb-grid.npy", output / "preprocessing.json"
    if grid_path.exists() or record_path.exists():
        raise ValueError("RGB-grid preparation outputs already exist")
    expected_env = manifest["provenance"]["environment"]
    if (
        cv2.__version__ != expected_env["opencv"]
        or np.__version__ != expected_env["numpy"]
    ):
        raise ValueError("OpenCV and NumPy must match full-resolution export")
    helper = Path(preprocess.__file__)
    if (
        preprocess.sha256_file(helper)
        != manifest["provenance"]["source_files"][helper.name]["sha256"]
    ):
        raise ValueError("preprocessing helper differs from full-resolution export")
    frames_path = recolor.verified_path(
        manifest["frames"], directory, "frame associations"
    )
    frames = json.loads(frames_path.read_text())
    height, width = manifest["geometry"]["depth_grid"]
    if len(frames) != manifest["depth_frames"] or any(
        first["frame_index"] >= second["frame_index"]
        for first, second in zip(frames, frames[1:])
    ):
        raise ValueError("invalid frame ordering/count")
    offset = 0
    for frame in frames:
        if frame["start"] != offset or frame["count"] <= 0:
            raise ValueError("invalid frame point offsets")
        offset += frame["count"]
    if offset != manifest["points"]:
        raise ValueError("frame point counts do not match cloud")
    input_specs = manifest["provenance"]["inputs"]
    files = {
        key: recolor.verified_path(input_specs[key], directory, key)
        for key in ("images_zip", "images.calibration", "images.estimator_config")
    }
    pixel_path = recolor.verified_path(
        manifest["arrays"]["pixel_indices"], directory, "cloud source pixels"
    )
    rgb_path = recolor.verified_path(manifest["arrays"]["rgb"], directory, "cloud RGB")
    pixels = np.load(pixel_path, mmap_mode="r", allow_pickle=False)
    cloud_rgb = np.load(rgb_path, mmap_mode="r", allow_pickle=False)
    if (
        pixels.shape != (offset,)
        or cloud_rgb.shape != (offset, 3)
        or cloud_rgb.dtype != np.uint8
    ):
        raise ValueError("cloud pixel/RGB array shapes differ from point count")
    plan = preprocess.make_image_preprocess_plan(
        files["images.calibration"], files["images.estimator_config"]
    )
    if list(plan.output_roi[2:][::-1]) != [height, width] or not np.array_equal(
        plan.output_intrinsics, manifest["colors"]["preprocessed_intrinsics"]
    ):
        raise ValueError(
            "preprocessing grid/intrinsics differ from full-resolution cloud"
        )
    source_records = {
        "fullres_manifest": fullres.file_record(manifest_path),
        "frames": fullres.file_record(frames_path),
        "pixel_indices": fullres.file_record(pixel_path),
        "cloud_rgb": fullres.file_record(rgb_path),
        **{key: fullres.file_record(path) for key, path in files.items()},
    }
    output.mkdir(parents=True, exist_ok=True)
    grid = np.lib.format.open_memmap(
        str(grid_path), mode="w+", dtype=np.uint8, shape=(len(frames), height, width, 3)
    )
    validation = []
    with zipfile.ZipFile(files["images_zip"]) as archive:
        matches = recolor.associate_images(
            archive, [frame["timestamp_camera"] for frame in frames]
        )
        for index, (frame, match) in enumerate(zip(frames, matches)):
            member, image_time, delta = match
            if (
                member.filename != frame["archive_member"]
                or member.CRC != frame["zip_crc32"]
            ):
                raise ValueError("JPEG member identity differs from cloud export")
            jpeg = archive.read(member)
            if hashlib.sha256(jpeg).hexdigest() != frame["jpeg_sha256"]:
                raise ValueError("JPEG payload differs from cloud export")
            image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("cannot decode " + member.filename)
            rgb = cv2.cvtColor(
                preprocess.apply_image_preprocess_plan(plan, image), cv2.COLOR_BGR2RGB
            )
            if rgb.shape != (height, width, 3):
                raise ValueError("RGB grid differs from native Depth")
            start, count = frame["start"], frame["count"]
            frame_pixels = pixels[start : start + count]
            if np.any(frame_pixels >= height * width) or np.any(
                frame_pixels[1:] <= frame_pixels[:-1]
            ):
                raise ValueError("invalid native pixel indices")
            if not np.array_equal(
                rgb.reshape(-1, 3)[frame_pixels], cloud_rgb[start : start + count]
            ):
                raise ValueError(
                    "RGB-grid pixels differ from full-resolution cloud RGB"
                )
            grid[index] = rgb
            validation.append(
                {
                    "grid_index": index,
                    "frame_index": frame["frame_index"],
                    "timestamp_camera": frame["timestamp_camera"],
                    "archive_member": member.filename,
                    "image_timestamp_decimal": image_time,
                    "timestamp_delta_s": delta,
                    "jpeg_sha256": frame["jpeg_sha256"],
                    "cloud_points_checked": count,
                    "rgb_grid_raw_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                }
            )
            if (index + 1) % 100 == 0 or index + 1 == len(frames):
                grid.flush()
                print(
                    "Verified full RGB grids {}/{}".format(index + 1, len(frames)),
                    flush=True,
                )
    for record in source_records.values():
        if preprocess.sha256_file(Path(record["path"])) != record["sha256"]:
            raise ValueError("source changed during RGB-grid preparation")
    scripts = [Path(__file__), helper, Path(recolor.__file__), Path(fullres.__file__)]
    result = {
        "schema_name": "vistream.fullres-rgb-grid",
        "schema_version": 1,
        "rgb_grid": dict(
            fullres.file_record(grid_path, output),
            dtype="uint8",
            shape=list(grid.shape),
            color_order="RGB",
            frame_order="exact fullres frames.json order",
        ),
        "sources": source_records,
        "preprocessing": {
            "source_files": {path.name: fullres.file_record(path) for path in scripts},
            "depth_grid": [height, width],
            "intrinsics": plan.output_intrinsics.tolist(),
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "opencv": cv2.__version__,
            },
        },
        "validation": {
            "cloud_rgb_bit_exact": True,
            "frames_checked": len(frames),
            "points_checked": offset,
            "frame_associations": validation,
        },
        "elapsed_s": time.monotonic() - started,
    }
    fullres.write_json(record_path, result)
    print(
        json.dumps(
            {
                "preprocessing": str(record_path),
                "frames": len(frames),
                "cloud_points_checked": offset,
                "cloud_rgb_bit_exact": True,
            }
        ),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        prepare(args)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
        parser.exit(2, "error: {}\n".format(error))


if __name__ == "__main__":
    main()
