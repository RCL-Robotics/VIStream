#!/usr/bin/env python3
"""Export official Oxford JPEG colors for a native point-cloud cache.

Run with the OpenCV version recorded by the native export. A complete images.zip or a provenance-verified
subset with unchanged cam0/<timestamp>.jpg members is accepted. This tool
records the local archive identity; upstream archive provenance remains a
separate record. Geometry, filtering, point order, and cameras are unchanged.
A time-only native cache (rendered without inputs.images) records no RGB or
image preprocessing; pass its --calibration and --estimator-config explicitly.
"""

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np

import vistream_image_preprocess as preprocess
import vistream_camera_frames as camera_frames


TIMESTAMP_TOLERANCE = Decimal("0.000001")
COLOR_LABEL = "Oxford official white-balanced RGB"
PREPROCESSING_INPUTS = ("images.calibration", "images.estimator_config")


def array_sha256(array, dtype):
    """Hash canonical C-order array bytes, without a NPY header."""
    return hashlib.sha256(memoryview(np.ascontiguousarray(array, dtype=dtype))).hexdigest()


def verified_path(record, directory, label):
    if not isinstance(record, dict) or not isinstance(record.get("path"), str):
        raise ValueError(label + " requires path and sha256")
    expected = record.get("sha256")
    if not isinstance(expected, str) or re.fullmatch(r"[a-fA-F0-9]{64}", expected) is None:
        raise ValueError(label + " has invalid SHA-256")
    path = (directory / Path(record["path"]).expanduser()).resolve()
    if preprocess.sha256_file(path) != expected.lower():
        raise ValueError("SHA-256 mismatch for " + label)
    return path


def load_source(manifest_path):
    """Validate every retained frame/pixel association against its native cache."""
    manifest_path = Path(manifest_path).expanduser().resolve()
    content = manifest_path.read_bytes()
    manifest = json.loads(content)
    if (manifest.get("schema_name"), manifest.get("schema_version")) != (
        "vistream.pointcloud-figure", 1
    ):
        raise ValueError("expected native vistream.pointcloud-figure v1")
    geometry = manifest.get("geometry", {})
    if geometry.get("coordinate_frame") != "G" or geometry.get("units") != "m":
        raise ValueError("native geometry must use metric VIStream G")
    cache_path = verified_path(manifest.get("cache"), manifest_path.parent, "cache")
    with np.load(cache_path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata_json"]))
        # A time-only cache has no native RGB to replace.
        arrays = {key: saved[key] for key in (
            "points", "rgb", "frame_indices", "pixel_rows", "pixel_columns",
            "timestamps_camera", "scales", "camera_poses", "camera_intrinsics",
            "camera_timestamps", "camera_prediction_indices",
        ) if key != "rgb" or key in saved.files}
    for key in ("geometry", "colors", "inputs", "environment"):
        if metadata.get(key) != manifest.get(key):
            raise ValueError("native/cache " + key + " mismatch")
    if metadata.get("source_sha256") != manifest.get("materializer_sha256"):
        raise ValueError("native/cache preprocessing source mismatch")
    helper_hash = preprocess.sha256_file(Path(preprocess.__file__))
    if metadata.get("source_sha256", {}).get("vistream_image_preprocess.py") != helper_hash:
        raise ValueError("preprocessing source differs from native export")
    expected_cv = manifest["environment"].get("opencv")
    # Without native RGB or a recorded OpenCV, there is no preprocessing to match.
    if ("rgb" in arrays or expected_cv is not None) and cv2.__version__ != expected_cv:
        raise ValueError("OpenCV version must match native export: " + str(expected_cv))

    count = geometry.get("points")
    points, rgb = arrays["points"], arrays.get("rgb")
    if (isinstance(count, bool) or not isinstance(count, int) or count <= 0
            or points.shape != (count, 3) or points.dtype.kind != "f"
            or points.dtype.itemsize != 4 or not np.isfinite(points).all()
            or (rgb is not None and (rgb.shape != (count, 3) or rgb.dtype != np.uint8))):
        raise ValueError("cache requires finite float32 XYZ and uint8 RGB matching point count")
    poses = camera_frames._validate_poses(arrays["camera_poses"])
    intrinsics, height, width = camera_frames._validate_intrinsics(
        arrays["camera_intrinsics"], geometry.get("depth_grid"), len(poses)
    )
    times = arrays["camera_timestamps"]
    prediction_ids = arrays["camera_prediction_indices"]
    if (times.shape != (len(poses),) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
            or prediction_ids.shape != times.shape
            or not np.issubdtype(prediction_ids.dtype, np.integer)
            or np.any(np.diff(prediction_ids) <= 0)):
        raise ValueError("cache camera timeline/indices must be finite and strictly increasing")
    depth_frames = geometry.get("depth_frames")
    if isinstance(depth_frames, bool) or not isinstance(depth_frames, int) or depth_frames <= 0:
        raise ValueError("invalid native Depth frame count")
    for key, upper in (("frame_indices", depth_frames), ("pixel_rows", height),
                       ("pixel_columns", width)):
        value = arrays[key]
        if (value.shape != (count,) or not np.issubdtype(value.dtype, np.integer)
                or np.any(value < 0) or np.any(value >= upper)):
            raise ValueError("cached " + key + " outside native frame/pixel grid")
    for key in ("timestamps_camera", "scales"):
        value = arrays[key]
        if value.shape != (count,) or not np.isfinite(value).all():
            raise ValueError("cached " + key + " must be finite and match point count")
    if np.any(arrays["scales"] <= 0):
        raise ValueError("cached scales must be positive")
    camera_ids = np.searchsorted(times, arrays["timestamps_camera"])
    if np.any(camera_ids == len(times)) or not np.array_equal(
        times[camera_ids], arrays["timestamps_camera"]
    ):
        raise ValueError("every point timestamp must exactly match its cached camera")

    # Sort index references once, preserving the point storage/order itself.
    order = np.argsort(arrays["frame_indices"], kind="stable")
    boundaries = np.flatnonzero(np.diff(arrays["frame_indices"][order])) + 1
    groups = np.split(order, boundaries)
    used_cameras = set()
    for ids in groups:
        camera = int(camera_ids[ids[0]])
        if (not np.all(camera_ids[ids] == camera)
                or not np.all(arrays["scales"][ids] == arrays["scales"][ids[0]])):
            raise ValueError("points in one Depth frame disagree on timestamp/scale")
        if camera in used_cameras:
            raise ValueError("multiple Depth frames map to one camera timestamp")
        used_cameras.add(camera)
        pixels = arrays["pixel_rows"][ids].astype(np.int64) * width + arrays["pixel_columns"][ids]
        if len(np.unique(pixels)) != len(ids):
            raise ValueError("duplicate retained pixels in one Depth frame")
    return manifest_path, manifest, cache_path, arrays, groups, camera_ids, hashlib.sha256(content).hexdigest()


def preprocessing_plan(manifest_path, manifest, arrays, supplied=None):
    """Reuse the native preprocessing, or the supplied one for a time-only cache."""
    if "rgb" in arrays:
        if supplied:
            raise ValueError("native cache records its preprocessing; omit --calibration/--estimator-config")
        paths = {key: verified_path(manifest["inputs"].get(key), manifest_path.parent, key)
                 for key in PREPROCESSING_INPUTS}
    elif set(supplied or {}) != set(PREPROCESSING_INPUTS):
        raise ValueError("time-only cache records no preprocessing; supply --calibration and --estimator-config")
    else:
        paths = {key: Path(supplied[key]) for key in PREPROCESSING_INPUTS}
    plan = preprocess.make_image_preprocess_plan(paths["images.calibration"], paths["images.estimator_config"])
    grid = list(plan.output_roi[2:][::-1])
    if grid != manifest["geometry"]["depth_grid"]:
        raise ValueError("preprocessing does not reproduce native Depth grid")
    if "rgb" in arrays and list(plan.output_roi[2:]) != manifest["colors"].get("preprocessed_grid"):
        raise ValueError("preprocessing grid differs from native RGB grid")
    if "rgb" in arrays and not np.array_equal(
            plan.output_intrinsics, manifest["colors"].get("preprocessed_intrinsics")):
        raise ValueError("preprocessing intrinsics differ from native RGB preprocessing")
    fx, fy, cx, cy = plan.output_intrinsics
    expected_k = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    if not np.allclose(arrays["camera_intrinsics"], expected_k, rtol=0, atol=1e-4):
        raise ValueError("preprocessing intrinsics differ from cached model intrinsics")
    return plan, paths


def associate_images(archive, timestamps):
    """Use decimal filename times; reject all ambiguous matches within 1 us."""
    entries = []
    for member in archive.infolist():
        match = re.fullmatch(r"cam0/([0-9]+(?:\.[0-9]+)?)\.jpg", member.filename)
        if match is None or member.is_dir():
            continue
        try:
            stamp = Decimal(match.group(1))
        except InvalidOperation as error:
            raise ValueError("invalid image timestamp") from error
        entries.append((stamp, member))
    entries.sort(key=lambda item: item[0])
    # Only a few thousand frames are needed; bisect keeps full archives cheap.
    from bisect import bisect_left, bisect_right
    source_times = [stamp for stamp, _ in entries]
    matches, selected = [], set()
    for timestamp in timestamps:
        target = Decimal.from_float(float(timestamp))
        lo = bisect_left(source_times, target - TIMESTAMP_TOLERANCE)
        hi = bisect_right(source_times, target + TIMESTAMP_TOLERANCE)
        if lo == hi:
            raise ValueError("missing cam0 JPEG within 1 us of " + str(timestamp))
        if hi - lo != 1:
            raise ValueError("ambiguous cam0 JPEG timestamp near " + str(timestamp))
        stamp, member = entries[lo]
        if member.filename in selected:
            raise ValueError("one JPEG cannot serve multiple cached frames")
        selected.add(member.filename)
        matches.append((member, str(stamp), float(stamp - target)))
    return matches


def run(args):
    output = Path(args.output_dir).expanduser().resolve()
    targets = [output / name for name in ("colors.npy", "frame-associations.json", "rgb-override.json")]
    if any(path.exists() for path in targets):
        raise ValueError("recoloring outputs already exist; choose a new output directory")
    print("Verifying native cache and pixel associations...", flush=True)
    manifest_path, manifest, cache_path, arrays, groups, camera_ids, manifest_hash = load_source(args.manifest)
    supplied = {key: Path(path).expanduser().resolve() for key, path in zip(PREPROCESSING_INPUTS, (
        getattr(args, "calibration", None), getattr(args, "estimator_config", None))) if path is not None}
    # Bind supplied preprocessing before use; native inputs are verified against the manifest.
    preprocess_hashes = {key: preprocess.sha256_file(path) for key, path in supplied.items()}
    plan, preprocess_paths = preprocessing_plan(manifest_path, manifest, arrays, supplied)
    if not supplied:
        preprocess_hashes = {key: manifest["inputs"][key]["sha256"] for key in preprocess_paths}
    archive_path = Path(args.images_zip).expanduser().resolve()
    archive_hash = preprocess.sha256_file(archive_path)
    stamps = [float(arrays["timestamps_camera"][ids[0]]) for ids in groups]
    colors = np.empty((len(arrays["points"]), 3), dtype=np.uint8)
    associations = []
    with zipfile.ZipFile(archive_path) as archive:
        matches = associate_images(archive, stamps)
        for index, (ids, match) in enumerate(zip(groups, matches)):
            member, image_time, delta = match
            jpeg = archive.read(member)  # ZipFile verifies the member CRC.
            image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("cannot decode JPEG " + member.filename)
            processed = preprocess.apply_image_preprocess_plan(plan, image)
            if processed.shape != tuple(manifest["geometry"]["depth_grid"]) + (3,):
                raise ValueError("processed JPEG has wrong native pixel grid")
            rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            colors[ids] = rgb[arrays["pixel_rows"][ids], arrays["pixel_columns"][ids]]
            camera = int(camera_ids[ids[0]])
            associations.append({
                "frame_index": int(arrays["frame_indices"][ids[0]]),
                "camera_index": camera,
                "prediction_index": int(arrays["camera_prediction_indices"][camera]),
                "timestamp_camera": stamps[index], "archive_member": member.filename,
                "image_timestamp_decimal": image_time, "timestamp_delta_s": delta,
                "jpeg_sha256": hashlib.sha256(jpeg).hexdigest(), "zip_crc32": member.CRC,
                "points": len(ids),
            })
            if (index + 1) % 100 == 0 or index + 1 == len(groups):
                print("Recolored {}/{} frames".format(index + 1, len(groups)), flush=True)
    # Bind output to unchanged inputs even if another process touches a source.
    if preprocess.sha256_file(manifest_path) != manifest_hash or preprocess.sha256_file(archive_path) != archive_hash:
        raise ValueError("manifest/archive changed during recoloring")
    verified_path(manifest["cache"], manifest_path.parent, "cache")
    for key, path in preprocess_paths.items():
        if not supplied:
            verified_path(manifest["inputs"][key], manifest_path.parent, key)
        elif preprocess.sha256_file(path) != preprocess_hashes[key]:
            raise ValueError("preprocessing input changed during recoloring: " + key)
    output.mkdir(parents=True, exist_ok=True)
    with targets[0].open("xb") as stream:
        np.save(stream, colors, allow_pickle=False)
    with targets[1].open("x", encoding="utf-8") as stream:
        json.dump(associations, stream, indent=2)
        stream.write("\n")
    result = {
        "schema_name": "vistream.pointcloud-rgb-override", "schema_version": 1,
        "source_manifest_sha256": manifest_hash,
        "source_xyz_sha256": array_sha256(arrays["points"], "<f4"),
        "source_rgb_sha256": array_sha256(arrays["rgb"], "u1") if "rgb" in arrays else None,
        "points": len(colors), "rgb": {"path": targets[0].name, "sha256": preprocess.sha256_file(targets[0])},
        "color_label": COLOR_LABEL,
        "provenance": {
            "source_manifest": str(manifest_path),
            "source_cache": {"path": str(cache_path), "sha256": manifest["cache"]["sha256"]},
            "archive": {"path": str(archive_path), "sha256": archive_hash,
                        "identity_scope": "local ZIP; may be an unchanged-JPEG subset of the official archive"},
            "preprocessing": {
                "inputs": {key: {"path": str(path), "sha256": preprocess_hashes[key]}
                           for key, path in preprocess_paths.items()},
                "helper_sha256": preprocess.sha256_file(Path(preprocess.__file__)), "opencv": cv2.__version__,
                "depth_grid": manifest["geometry"]["depth_grid"],
                "intrinsics": plan.output_intrinsics.tolist(),
            },
            "frame_associations": {"path": targets[1].name, "sha256": preprocess.sha256_file(targets[1]),
                                   "frames": len(groups), "points": len(colors), "timestamp_tolerance_s": 1e-6},
            "support": "Exact cached point order and pixels; no geometry, camera, filter, or voxel changes",
            "exporter_sha256": preprocess.sha256_file(Path(__file__)),
        },
    }
    with targets[2].open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(str(targets[2]), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path,
                        help="Kalibr camera chain; only for a time-only cache")
    parser.add_argument("--estimator-config", type=Path,
                        help="estimator configuration; only for a time-only cache")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
        parser.exit(2, "error: {}\n".format(error))


if __name__ == "__main__":
    main()
