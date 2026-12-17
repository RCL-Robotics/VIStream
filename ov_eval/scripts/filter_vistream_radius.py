#!/usr/bin/env python3
"""Apply HorizonStream's global radius rule to a saved full-resolution cloud.

The tree includes every input-mask survivor, including each query point itself.
Point coordinates, colors, and ordering remain unchanged. The output is a Boolean
mask in the original full-resolution index space. A temporary float64 memmap and
bounded query chunks avoid materializing selected XYZ and result index copies.
A fixed-scale cloud converts radius_model by its one scale; a per-frame-scale
cloud has no such scale and takes an explicit metric radius_m with its basis.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import tempfile
import time

import numpy as np
import scipy
from scipy.spatial import cKDTree
import yaml


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def asset(path, base):
    path = Path(path).resolve()
    try:
        name = str(path.relative_to(base))
    except ValueError:
        name = str(path)
    return {"path": name, "sha256": sha256(path), "bytes": path.stat().st_size}


def checked_asset(record, base):
    path = (base / record["path"]).resolve()
    if sha256(path) != record["sha256"]:
        raise ValueError("asset identity mismatch: " + record["path"])
    return path


def radius_keep(tree, queries, radius, min_points, workers=1,
                   algorithm="kth_exact_boundary", boundary_tolerance=None):
    """Return the exact radius-count decision, with an optional kth-neighbor fast path.

    The upstream decision counts points at distance <= radius, including self.
    Exact kth-neighbor search has the same decision away from numerical boundary
    cases. Queries near the boundary use upstream query_ball_point directly.
    A tolerance only selects that fallback; it never expands the accepted radius.
    """
    queries = np.asarray(queries)
    if algorithm not in ("radius_count", "kth_exact_boundary"):
        raise ValueError("unsupported radius algorithm")
    if radius <= 0 or min_points <= 1 or tree.n < min_points:
        return np.ones(len(queries), dtype=bool), 0
    if algorithm == "radius_count":
        counts = tree.query_ball_point(
            queries, r=radius, eps=0, return_length=True, workers=workers
        )
        return np.asarray(counts) >= min_points, len(queries)
    distances = tree.query(
        queries, k=[min_points], eps=0, workers=workers
    )[0][:, 0]
    keep = distances <= radius
    if boundary_tolerance is None:
        magnitude = max(1.0, abs(radius), float(np.abs(tree.mins).max()),
                        float(np.abs(tree.maxes).max()))
        boundary_tolerance = 128 * np.finfo(np.float64).eps * magnitude
    boundary = np.abs(distances - radius) <= boundary_tolerance
    if np.any(boundary):
        counts = tree.query_ball_point(
            queries[boundary], r=radius, eps=0, return_length=True, workers=workers
        )
        keep[boundary] = np.asarray(counts) >= min_points
    return keep, int(np.count_nonzero(boundary))


def apply_radius(xyz, input_keep, output_keep, scratch_dir, radius, min_points,
                 enabled=True, chunk_points=250000, workers=8,
                 algorithm="kth_exact_boundary", progress=None):
    """Build one global tree and fill a full-index output mask using bounded chunks."""
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("XYZ must have shape (N,3)")
    count = len(xyz)
    for name, mask in (("input", input_keep), ("output", output_keep)):
        if mask is not None and (mask.dtype != np.bool_ or mask.shape != (count,)):
            raise ValueError(name + " mask must be bool[N]")
    if output_keep is None:
        raise ValueError("an output mask is required")
    if type(chunk_points) is not int or chunk_points <= 0:
        raise ValueError("chunk_points must be a positive integer")
    if type(workers) is not int or workers == 0 or workers < -1:
        raise ValueError("workers must be positive or -1")
    if type(min_points) is not int:
        raise ValueError("min_points must be an integer")
    if not np.isfinite(radius):
        raise ValueError("radius must be finite")
    if algorithm not in ("radius_count", "kth_exact_boundary"):
        raise ValueError("unsupported radius algorithm")
    selected_count = count if input_keep is None else int(np.count_nonzero(input_keep))
    stats = {"source_points": count, "input_points": selected_count,
             "radius_m": radius, "min_points_including_self": min_points,
             "algorithm": algorithm, "query_ball_point_queries": 0,
             "scratch_coordinate_bytes": 0}
    if not enabled or radius <= 0 or min_points <= 1 or selected_count < min_points:
        for start in range(0, count, chunk_points):
            end = min(start + chunk_points, count)
            output_keep[start:end] = True if input_keep is None else input_keep[start:end]
        stats.update(kept_points=selected_count, removed_points=0,
                     upstream_short_circuit=True, tree_build_s=0.0, query_s=0.0,
                     compact_coordinates_s=0.0)
        return stats
    with tempfile.TemporaryDirectory(prefix="radius-tree-", dir=scratch_dir) as temp:
        started = time.monotonic()
        compact = np.lib.format.open_memmap(
            Path(temp) / "coordinates.npy", mode="w+", dtype=np.float64,
            shape=(selected_count, 3)
        )
        cursor = 0
        for start in range(0, count, chunk_points):
            end = min(start + chunk_points, count)
            source = xyz[start:end]
            if input_keep is not None:
                source = source[input_keep[start:end]]
            if not np.isfinite(source).all():
                raise ValueError("selected XYZ contains nonfinite coordinates")
            compact[cursor:cursor + len(source)] = source
            cursor += len(source)
        if cursor != selected_count:
            raise ValueError("input mask changed during coordinate preparation")
        compact.flush()
        stats["compact_coordinates_s"] = time.monotonic() - started
        stats["scratch_coordinate_bytes"] = int(compact.nbytes)
        if progress:
            progress("Building global radius tree for {:,} selected points".format(cursor))
        started = time.monotonic()
        tree = cKDTree(compact, copy_data=False)
        if not np.shares_memory(tree.data, compact):
            raise RuntimeError("cKDTree unexpectedly copied the float64 coordinate memmap")
        stats["tree_build_s"] = time.monotonic() - started
        magnitude = max(1.0, abs(radius), float(np.abs(tree.mins).max()),
                        float(np.abs(tree.maxes).max()))
        tolerance = 128 * np.finfo(np.float64).eps * magnitude
        stats["boundary_fallback_tolerance_m"] = tolerance
        cursor, kept_count = 0, 0
        started = time.monotonic()
        for start in range(0, count, chunk_points):
            end = min(start + chunk_points, count)
            selection = None if input_keep is None else input_keep[start:end]
            number = end - start if selection is None else int(np.count_nonzero(selection))
            if number:
                keep, queried = radius_keep(
                    tree, compact[cursor:cursor + number], radius, min_points,
                    workers, algorithm, tolerance
                )
                kept_count += int(np.count_nonzero(keep))
                stats["query_ball_point_queries"] += queried
                if selection is None:
                    output_keep[start:end] = keep
                else:
                    mapped = np.zeros(end - start, dtype=bool)
                    mapped[selection] = keep
                    output_keep[start:end] = mapped
            else:
                output_keep[start:end] = False
            cursor += number
            if progress and (start // chunk_points % 40 == 0 or end == count):
                progress("Radius queried {:,} / {:,} selected points; {:,} kept".format(
                    cursor, selected_count, kept_count))
        stats.update(query_s=time.monotonic() - started, kept_points=kept_count,
                     removed_points=selected_count - kept_count,
                     upstream_short_circuit=False)
        del tree
        compact._mmap.close()
        del compact
    return stats


def resolve_radius(cfg, source):
    """Return the metric radius, its recorded scale parameters, and scale note."""
    if source["fixed_scale"] is None:
        display = source.get("display_scale")
        if not isinstance(display, dict) or display.get("mode") != "per_frame":
            raise ValueError("a source without fixed_scale must declare a per-frame display scale")
        if "fixed_scale" in cfg or "radius_model" in cfg:
            raise ValueError("per-frame sources take radius_m and radius_basis, not fixed_scale or radius_model")
        radius = cfg.get("radius_m")
        # YAML 1.1 loads yes/on as True, which float() would turn into a 1 m radius.
        if not isinstance(radius, (int, float)) or isinstance(radius, bool):
            raise ValueError("per-frame sources require a numeric radius_m")
        radius = float(radius)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius_m must be finite and positive")
        basis = cfg.get("radius_basis")
        if not isinstance(basis, str) or not basis.strip():
            raise ValueError("radius_basis must state how radius_m was chosen")
        return radius, {"radius_m": radius, "fixed_scale": None, "radius_basis": basis}, (
            "radius_m is configured in displayed metric coordinates and used unchanged; "
            "each frame keeps its own native_scale, so no single model-unit radius corresponds")
    if "display_scale" in source:
        raise ValueError("a fixed-scale source cannot declare a per-frame display scale")
    if "radius_m" in cfg or "radius_basis" in cfg:
        raise ValueError("fixed-scale sources take fixed_scale and radius_model, not radius_m or radius_basis")
    scale = float(cfg["fixed_scale"])
    if not np.isfinite(scale) or scale <= 0 or scale != source["fixed_scale"]:
        raise ValueError("fixed_scale must equal the full-resolution source scale")
    radius_model = float(cfg["radius_model"])
    if not np.isfinite(radius_model):
        raise ValueError("radius_model must be finite")
    radius = radius_model * scale
    return radius, {"radius_model": radius_model, "fixed_scale": scale, "radius_m": radius}, (
        "radius_m = radius_model * source fixed_scale")


def run(config_path, base_dir):
    started = time.monotonic()
    config_path, base_dir = Path(config_path).resolve(), Path(base_dir).resolve()
    cfg = yaml.safe_load(config_path.read_text())
    if cfg.get("schema_version") != 1:
        raise ValueError("expected schema_version 1")
    source_path = checked_asset(cfg["manifest"], base_dir)
    source = json.loads(source_path.read_text())
    if source.get("schema_name") != "vistream.fullres-pointcloud":
        raise ValueError("expected full-resolution point-cloud manifest")
    radius, scale_parameters, scale_adaptation = resolve_radius(cfg, source)
    # The upstream file only records which HorizonStream rule the local algorithm mirrors; it is optional.
    upstream_path = checked_asset(cfg["upstream_source"], base_dir) if cfg.get("upstream_source") else None
    xyz_path = checked_asset(source["arrays"]["xyz"], source_path.parent)
    frames_path = checked_asset(source["frames"], source_path.parent)
    xyz = np.load(xyz_path, mmap_mode="r", allow_pickle=False)
    if xyz.dtype != np.float32 or xyz.shape != (source["points"], 3):
        raise ValueError("expected original float32 XYZ array")
    input_keep, input_path = None, None
    if cfg.get("input_keep_mask"):
        input_path = checked_asset(cfg["input_keep_mask"], base_dir)
        input_keep = np.load(input_path, mmap_mode="r", allow_pickle=False)
        if input_keep.dtype != np.bool_ or input_keep.shape != (len(xyz),):
            raise ValueError("input mask must be bool[N]")
    output = (base_dir / cfg["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    partial_path, keep_path = output / "keep.partial.npy", output / "keep.npy"
    frame_output, manifest_output = output / "frame-statistics.json", output / "manifest.json"
    if any(p.exists() for p in (partial_path, keep_path, frame_output, manifest_output)):
        raise ValueError("radius outputs already exist; choose a fresh output directory")
    frames = json.loads(frames_path.read_text())
    cursor, previous_frame = 0, -1
    for frame in frames:
        if (frame["start"] != cursor or frame["count"] <= 0
                or frame["frame_index"] <= previous_frame):
            raise ValueError("frames must partition the source in ascending frame order")
        cursor += frame["count"]
        previous_frame = frame["frame_index"]
    if cursor != len(xyz) or len(frames) != source["depth_frames"]:
        raise ValueError("frame table differs from source point count")
    keep = np.lib.format.open_memmap(partial_path, mode="w+", dtype=bool, shape=(len(xyz),))
    stats = apply_radius(
        xyz, input_keep, keep, output, radius, cfg["min_points"],
        cfg.get("enabled", True), cfg.get("chunk_points", 250000),
        cfg.get("workers", 8), cfg.get("algorithm", "kth_exact_boundary"),
        lambda message: print(message, flush=True)
    )
    records = []
    for frame in frames:
        start, end = frame["start"], frame["start"] + frame["count"]
        before = end - start if input_keep is None else int(np.count_nonzero(input_keep[start:end]))
        after = int(np.count_nonzero(keep[start:end]))
        records.append({"frame_index": frame["frame_index"],
                        "timestamp_camera": frame["timestamp_camera"],
                        "source_points": end - start, "input_points": before,
                        "kept_points": after, "removed_points": before - after,
                        "retained_fraction_of_input": after / before if before else None})
    # Bind the result to unchanged source and upstream identities after the run.
    for record, base in ((cfg["manifest"], base_dir),
                         (cfg.get("upstream_source"), base_dir),
                         (source["arrays"]["xyz"], source_path.parent),
                         (source["frames"], source_path.parent)):
        if record is not None:
            checked_asset(record, base)
    if input_path is not None:
        checked_asset(cfg["input_keep_mask"], base_dir)
    keep.flush()
    keep._mmap.close()
    del keep
    partial_path.rename(keep_path)
    frame_output.write_text(json.dumps(records, indent=2) + "\n")
    record = {
        "schema_name": "vistream.hs-radius-mask", "schema_version": 1,
        "sources": {"fullres_manifest": asset(source_path, base_dir),
                    "xyz": asset(xyz_path, base_dir),
                    "upstream_save_points": asset(upstream_path, base_dir) if upstream_path else None},
        "input_keep_mask": asset(input_path, base_dir) if input_path else None,
        "parameters": dict(scale_parameters, min_points=cfg["min_points"],
                           enabled=cfg.get("enabled", True),
                           workers=cfg.get("workers", 8),
                           chunk_points=cfg.get("chunk_points", 250000),
                           algorithm=cfg.get("algorithm", "kth_exact_boundary")),
        "semantics": {
            "population": "all input-mask survivors from every full-resolution frame",
            "distance": "Euclidean, radius inclusive; the query point counts itself",
            "keep_rule": "global radius-neighbor count >= min_points",
            "upstream_short_circuit": "retain input if disabled, radius <= 0, min_points <= 1, or input count < min_points",
            "scale_adaptation": scale_adaptation,
            "coordinate_changes": False, "point_sampling": False,
            "output_index_space": "original full-resolution point order",
            "source_mask_composition": "radius decisions intersect the input mask",
        },
        "statistics": stats,
        "keep_mask": asset(keep_path, output),
        "frame_statistics": asset(frame_output, output),
        "provenance": {"config": asset(config_path, base_dir),
                       "generator": asset(__file__, base_dir),
                       "elapsed_s": time.monotonic() - started,
                       "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                       "environment": {"numpy": np.__version__, "scipy": scipy.__version__}},
    }
    manifest_output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"manifest": str(manifest_output), "statistics": stats}, indent=2), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--base-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.base_dir)


if __name__ == "__main__":
    main()
