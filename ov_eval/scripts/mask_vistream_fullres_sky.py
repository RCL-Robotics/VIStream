#!/usr/bin/env python3
"""Export a reversible semantic sky-interior mask without changing point geometry."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
from scipy.ndimage import binary_erosion, label


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sky_interior(scores, threshold=0.99, boundary_buffer=2):
    """Retain uncertain/disconnected sky and a buffer around scene boundaries."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or not scores.size:
        raise ValueError("sky scores must be a nonempty image grid")
    if not 0 < threshold <= 1:
        raise ValueError("sky threshold must be in (0,1]")
    if (
        isinstance(boundary_buffer, bool)
        or int(boundary_buffer) != boundary_buffer
        or boundary_buffer < 0
    ):
        raise ValueError("boundary buffer must be a nonnegative integer")
    candidates = np.isfinite(scores) & (scores >= threshold)
    components, _ = label(candidates)  # Four-connected components.
    top_ids = np.unique(components[0])
    top_ids = top_ids[top_ids != 0]
    connected = np.isin(components, top_ids)
    if boundary_buffer:
        connected = binary_erosion(
            connected,
            structure=np.ones((2 * boundary_buffer + 1,) * 2, bool),
            border_value=1,
        )
    return connected


def normalize_sky_scores(resized_raw, normalizer):
    """Preserve unknown pixels before upstream normalization replaces infinities."""
    raw = np.asarray(resized_raw)
    finite = np.isfinite(raw)
    scores = np.asarray(normalizer(raw), dtype=np.float32).copy()
    if scores.shape != raw.shape:
        raise ValueError("normalized sky scores changed the image grid")
    scores[~finite] = np.nan
    return scores


def point_keep_mask(remove_grid, pixel_indices):
    grid, pixels = np.asarray(remove_grid), np.asarray(pixel_indices)
    if grid.dtype != np.bool_ or grid.ndim != 2:
        raise ValueError("pixel removal mask must be a bool image grid")
    if pixels.ndim != 1 or not np.issubdtype(pixels.dtype, np.integer):
        raise ValueError("pixel indices must be a one-dimensional integer array")
    if len(pixels) and (
        pixels[0] < 0
        or pixels[-1] >= grid.size
        or np.any(np.diff(pixels.astype(np.int64)) <= 0)
    ):
        raise ValueError(
            "pixel indices must be unique, increasing, and inside the native grid"
        )
    return ~grid.ravel()[pixels]


def bin_counts(values, keep, edges):
    return np.stack(
        (
            np.histogram(values, bins=edges)[0],
            np.histogram(values[keep], bins=edges)[0],
        ),
        axis=1,
    )


def describe_bins(counts, edges):
    return [
        {
            "minimum": str(lo),
            "maximum": str(hi),
            "points": int(n),
            "kept": int(k),
            "retained_fraction": float(k / n) if n else None,
        }
        for lo, hi, (n, k) in zip(edges[:-1], edges[1:], counts)
    ]


def asset(path, base):
    path = Path(path).resolve()
    try:
        name = str(path.relative_to(base))
    except ValueError:
        name = str(path)
    return {"path": name, "sha256": sha256(path), "bytes": path.stat().st_size}


def run(args):
    import cv2
    import onnxruntime as ort

    sky_interior(np.zeros((1, 1)), args.threshold, args.boundary_buffer)
    started = time.time()
    source_path = Path(args.manifest).resolve()
    source = json.loads(source_path.read_text())
    base = source_path.parent
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    targets = [
        output / name
        for name in (
            "keep.npy",
            "remove-sky.npy",
            "manifest.json",
            "frame-statistics.json",
        )
    ]
    if any(path.exists() for path in targets):
        raise ValueError("sky outputs already exist; choose a fresh output directory")
    frame_path = base / source["frames"]["path"]
    if sha256(frame_path) != source["frames"]["sha256"]:
        raise ValueError("full-resolution frame table hash differs")
    frames = json.loads(frame_path.read_text())
    h, w = source["geometry"]["depth_grid"]
    count = source["points"]
    arrays = {}
    for name in ("xyz", "rgb", "pixel_indices"):
        record = source["arrays"][name]
        path = base / record["path"]
        if sha256(path) != record["sha256"]:
            raise ValueError("full-resolution array hash differs: " + name)
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        arrays["xyz"].shape != (count, 3)
        or arrays["rgb"].shape != (count, 3)
        or arrays["pixel_indices"].shape != (count,)
    ):
        raise ValueError("full-resolution point array dimensions differ")
    prepared_path = Path(args.rgb_grid).resolve()
    prepared = np.load(prepared_path, mmap_mode="r", allow_pickle=False)
    if prepared.dtype != np.uint8 or prepared.shape != (len(frames), h, w, 3):
        raise ValueError("prepared RGB grid differs from native frames and dimensions")
    preprocessing_path = Path(args.preprocessing).resolve()
    preprocessing = json.loads(preprocessing_path.read_text())
    if preprocessing.get("schema_name") != "vistream.fullres-rgb-grid":
        raise ValueError("expected full-resolution RGB preparation provenance")
    if sha256(prepared_path) != preprocessing["rgb_grid"]["sha256"]:
        raise ValueError("prepared RGB grid hash differs")
    if sha256(source_path) != preprocessing["sources"]["fullres_manifest"]["sha256"]:
        raise ValueError("RGB preparation belongs to a different full-resolution cloud")
    associations = preprocessing["validation"]["frame_associations"]
    if len(associations) != len(frames) or any(
        a["grid_index"] != i
        or a["frame_index"] != f["frame_index"]
        or a["timestamp_camera"] != f["timestamp_camera"]
        for i, (a, f) in enumerate(zip(associations, frames))
    ):
        raise ValueError("prepared RGB frame associations differ")
    model_path, helper_path = (
        Path(args.model).resolve(),
        Path(args.sky_helper).resolve(),
    )
    spec = importlib.util.spec_from_file_location(
        "horizonstream_sky_helper", helper_path
    )
    sky = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sky)
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.workers, 1
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    keep = np.lib.format.open_memmap(targets[0], mode="w+", dtype=bool, shape=(count,))
    masks = np.lib.format.open_memmap(
        targets[1], mode="w+", dtype=bool, shape=(len(frames), h, w)
    )
    depth_edges = np.array([0, 5, 10, 20, 40, 60, np.inf])
    height_edges = np.array([-np.inf, 0, 2, 5, 10, 20, np.inf])
    depth_counts = np.zeros((len(depth_edges) - 1, 2), np.int64)
    height_counts = np.zeros((len(height_edges) - 1, 2), np.int64)
    records, cursor, previous_frame = [], 0, -1
    for index, frame in enumerate(frames):
        frame_id, start, number = frame["frame_index"], frame["start"], frame["count"]
        if start != cursor or number <= 0 or frame_id <= previous_frame:
            raise ValueError(
                "frame records must partition points in ascending frame order"
            )
        cursor += number
        previous_frame = frame_id
        pixels, image = arrays["pixel_indices"][start:cursor], prepared[index]
        if not np.array_equal(
            image.reshape(-1, 3)[pixels], arrays["rgb"][start:cursor]
        ):
            raise ValueError("prepared RGB differs from full-resolution point RGB")
        # The recorded OpenCV image mapping is already applied. This resize
        # is solely the official sky model's own input preprocessing.
        raw = sky.run_skyseg(
            session, [320, 320], cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        )
        scores = normalize_sky_scores(
            cv2.resize(raw, (w, h)), sky._normalize_skyseg_output
        )
        remove = sky_interior(scores, args.threshold, args.boundary_buffer)
        retained = point_keep_mask(remove, pixels)
        masks[index], keep[start:cursor] = remove, retained
        xyz = np.asarray(arrays["xyz"][start:cursor], np.float64)
        pose = np.asarray(frame["T_G_C"], np.float64)
        camera_z = (xyz - pose[:3, 3]) @ pose[:3, 2]
        dc, hc = bin_counts(camera_z, retained, depth_edges), bin_counts(
            xyz[:, 2], retained, height_edges
        )
        depth_counts += dc
        height_counts += hc
        records.append(
            {
                "frame_index": frame_id,
                "mask_index": index,
                "start": start,
                "points": number,
                "kept": int(retained.sum()),
                "retained_fraction": float(retained.mean()),
                "removed_native_pixels": int(remove.sum()),
                "depth_bins": describe_bins(dc, depth_edges),
                "height_bins": describe_bins(hc, height_edges),
            }
        )
        if index % 50 == 0 or index == len(frames) - 1:
            print(
                f"Sky masks {index + 1}/{len(frames)}; frame {frame_id} keeps {retained.mean():.2%}",
                flush=True,
            )
    if cursor != count:
        raise ValueError("frame partition does not cover every point")
    keep.flush()
    masks.flush()
    (output / "frame-statistics.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )
    kept = sum(record["kept"] for record in records)
    identity = {
        "fullres_manifest": asset(source_path, base),
        "fullres_frames": asset(frame_path, base),
        "prepared_rgb": asset(prepared_path, base),
        "preprocessing": asset(preprocessing_path, base),
        "model": asset(model_path, base),
        "sky_helper": asset(helper_path, base),
        "generator": asset(Path(__file__), base),
    }
    parameters = {
        "sky_score_min": args.threshold,
        "connected_components": 4,
        "remove_components": "connected to the image top row",
        "boundary_buffer_pixels": args.boundary_buffer,
        "erosion_square_pixels": 2 * args.boundary_buffer + 1,
        "erosion_border_value": 1,
        "color_threshold": None,
        "depth_threshold": None,
        "radius_filter": False,
        "confidence_percentile_filter": False,
        "workers": args.workers,
    }
    result = {
        "schema_name": "vistream.fullres-sky-display-mask",
        "schema_version": 1,
        "identity": identity,
        "parameters": parameters,
        "mask_semantics": {
            "keep.npy": "True retains the same full-resolution point index",
            "remove-sky.npy": "True removes the native pixel at frame table mask_index",
        },
        "source_points": count,
        "retained_points": kept,
        "retained_fraction": kept / count,
        "source_depth_frames": len(frames),
        "retained_depth_frames": sum(record["kept"] > 0 for record in records),
        "minimum_frame_retained_fraction": min(
            record["retained_fraction"] for record in records
        ),
        "minimum_points_per_frame": min(record["kept"] for record in records),
        "fixed_scale": source["fixed_scale"],
        "xyz_unchanged": True,
        "rgb_unchanged": True,
        "frame_pixel_mapping_verified": True,
        "prepared_rgb_exact_all_point_matches": count,
        "depth_bin_basis": "Camera z from displayed float32 XYZ and unchanged T_G_C",
        "depth_bins": describe_bins(depth_counts, depth_edges),
        "height_bins": describe_bins(height_counts, height_edges),
        "outputs": {
            p.name: asset(p, output) for p in targets if p.name != "manifest.json"
        },
        "environment": {
            "opencv_sky_resize": cv2.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "provider": "CPUExecutionProvider",
        },
        "elapsed_s": time.time() - started,
        "limitations": [
            "Sky scores are not calibrated probabilities.",
            "Disconnected sky and boundary pixels remain by design.",
            "Non-sky floating geometry, moving objects, and pose/depth errors may remain.",
            "Display filtering makes no surface-accuracy or estimator-quality claim.",
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "source_points",
                    "retained_points",
                    "retained_fraction",
                    "retained_depth_frames",
                    "elapsed_s",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "manifest",
        "rgb-grid",
        "preprocessing",
        "model",
        "sky-helper",
        "output-dir",
    ):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--threshold", type=float, default=0.99)
    parser.add_argument("--boundary-buffer", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    run(args)


if __name__ == "__main__":
    main()
