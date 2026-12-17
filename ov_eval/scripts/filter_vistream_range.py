#!/usr/bin/env python3
"""Apply ScaRF-SLAM's range rule to a saved full-resolution cloud.

Each frame's metric camera-z Depth comes from its exported points and T_G_C.
Frames are taken in time order, so each threshold uses the frame and its
predecessors (vistream_range_filter.BatchRange); the batch median pools every
exported point of those frames. The output is a Boolean keep mask in the
export's index space. With --input-keep it is that mask AND the range rule, so
it chains with the other display filters, for example before the radius filter.
With --pool-keep the batch median pools only the points that mask keeps (the
survivors of earlier statistic steps, such as sky and confidence) and the mask
is part of the output; without it every exported point is pooled, as before.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import vistream_range_filter as range_filter


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def range_keep(xyz, frames, definition, pool=None):
    """Keep mask and per-frame threshold records of the range rule; with a pool
    mask the batch median uses, and the output keeps, pooled points only."""
    keep = np.zeros(len(xyz), bool)
    rule = range_filter.BatchRange(definition)
    records = []
    for frame in sorted(frames, key=lambda f: f["timestamp_camera"]):
        pose = np.asarray(frame["T_G_C"], dtype=np.float64)
        rows = slice(frame["start"], frame["start"] + frame["count"])
        points = np.asarray(xyz[rows], dtype=np.float64)
        depth = ((points - pose[:3, 3]) @ pose[:3, :3])[:, 2]
        pooled = np.isfinite(depth) & (depth > 0)
        if pool is not None:
            pooled &= pool[rows]
        entry = rule.threshold(pose[:3, 3], depth[pooled])
        kept = depth <= entry["threshold_m"]
        if pool is not None:
            kept &= pool[rows]
        keep[rows] = kept
        records.append(
            dict(
                frame_index=frame["frame_index"],
                timestamp_camera=frame["timestamp_camera"],
                points=frame["count"],
                kept_points=int(kept.sum()),
                **entry,
            )
        )
    return keep, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True,
                        help="full-resolution export directory (manifest.json, frames.json, xyz.npy)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-keep", type=Path, help="earlier display mask to combine with")
    parser.add_argument("--pool-keep", type=Path,
                        help="mask of the points the batch median pools (earlier statistic steps)")
    for key, value in range_filter.DEFAULT_DEFINITION.items():
        if key != "type":
            parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    definition = dict(range_filter.DEFAULT_DEFINITION)
    definition.update(
        (key, getattr(args, key)) for key in definition if key != "type"
    )
    range_filter.validate_definition(definition)
    started = time.monotonic()
    manifest = json.loads((args.export / "manifest.json").read_text())
    frames = json.loads((args.export / "frames.json").read_text())
    xyz = np.load(args.export / "xyz.npy", mmap_mode="r")
    if xyz.shape != tuple(manifest["arrays"]["xyz"]["shape"]):
        raise ValueError("xyz.npy does not match the export manifest")
    pool = None
    if args.pool_keep is not None:
        pool = np.asarray(np.load(args.pool_keep, mmap_mode="r"))
        if pool.shape != (len(xyz),) or pool.dtype != bool:
            raise ValueError("--pool-keep must be a Boolean mask over the export")
    keep, records = range_keep(xyz, frames, definition, pool)
    if args.input_keep is not None:
        earlier = np.load(args.input_keep, mmap_mode="r")
        if earlier.shape != keep.shape or earlier.dtype != bool:
            raise ValueError("--input-keep must be a Boolean mask over the export")
        keep &= np.asarray(earlier)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.save(args.output_dir / "keep.npy", keep)
    with (args.output_dir / "thresholds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    result = dict(
        definition=definition,
        export_manifest_sha256=sha256(args.export / "manifest.json"),
        xyz_sha256=manifest["arrays"]["xyz"]["sha256"],
        input_keep=None if args.input_keep is None else dict(
            path=str(args.input_keep), sha256=sha256(args.input_keep),
            kept_points=int(np.load(args.input_keep, mmap_mode="r").sum()),
        ),
        pool_keep=None if args.pool_keep is None else dict(
            path=str(args.pool_keep), sha256=sha256(args.pool_keep), kept_points=int(pool.sum()),
        ),
        range_kept_points=int(sum(r["kept_points"] for r in records)),
        kept_points=int(keep.sum()),
        points=len(keep),
        keep_sha256=sha256(args.output_dir / "keep.npy"),
        thresholds_sha256=sha256(args.output_dir / "thresholds.csv"),
        filter_module_sha256=sha256(Path(range_filter.__file__)),
        script_sha256=sha256(Path(__file__)),
        elapsed_s=time.monotonic() - started,
    )
    (args.output_dir / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("points", "range_kept_points", "kept_points")}))


if __name__ == "__main__":
    main()
