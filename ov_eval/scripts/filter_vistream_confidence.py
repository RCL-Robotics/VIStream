#!/usr/bin/env python3
"""Apply ScaRF-SLAM's confidence rule to a saved full-resolution cloud.

ScaRF filters sky, then range, then confidence: the percentile is taken over the
pixels that survive sky and range. --pool-keep gives those earlier masks (for
example the guarded sky mask and a range mask); they define the percentile pool
and are part of the output. --input-keep masks without a statistic (for example
multi-view consistency) are ANDed into the output only, so they do not change
the pool. Frames are taken in time order; each threshold uses the frame and its
predecessors (vistream_confidence_filter.BatchConfidence). The output is a
Boolean keep mask in the export's index space, ready for the radius filter.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import vistream_confidence_filter as confidence_filter


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def combined(paths, size):
    keep = np.ones(size, bool)
    for path in paths:
        mask = np.load(path, mmap_mode="r")
        if mask.shape != (size,) or mask.dtype != bool:
            raise ValueError("%s must be a Boolean mask over the export" % path)
        keep &= np.asarray(mask)
    return keep


def confidence_keep(confidence, frames, pool, definition):
    """Keep mask (pool and above the batch threshold) and per-frame records."""
    keep = np.zeros(len(confidence), bool)
    rule = confidence_filter.BatchConfidence(definition)
    records = []
    for frame in sorted(frames, key=lambda f: f["timestamp_camera"]):
        rows = slice(frame["start"], frame["start"] + frame["count"])
        values = np.asarray(confidence[rows], dtype=np.float64)
        pooled = pool[rows]
        entry = rule.threshold(values[pooled])
        kept = pooled & (values > entry["confidence_threshold"])
        keep[rows] = kept
        records.append(dict(frame_index=frame["frame_index"], timestamp_camera=frame["timestamp_camera"],
                            points=frame["count"], pool_points=int(pooled.sum()), kept_points=int(kept.sum()),
                            **entry))
    return keep, records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", type=Path, required=True,
                        help="full-resolution export directory (manifest.json, frames.json, confidence.npy)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pool-keep", type=Path, action="append", default=[],
                        help="earlier statistic-defining mask (sky, range); repeatable")
    parser.add_argument("--input-keep", type=Path, action="append", default=[],
                        help="mask ANDed into the output only (consistency); repeatable")
    for key, value in confidence_filter.DEFAULT_DEFINITION.items():
        if key != "type":
            parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    definition = dict(confidence_filter.DEFAULT_DEFINITION)
    definition.update((key, getattr(args, key)) for key in definition if key != "type")
    confidence_filter.validate_definition(definition)
    started = time.monotonic()
    manifest = json.loads((args.export / "manifest.json").read_text())
    frames = json.loads((args.export / "frames.json").read_text())
    record = manifest["arrays"]["confidence"]
    confidence = np.load(args.export / record["path"], mmap_mode="r")
    if confidence.shape != tuple(record["shape"]):
        raise ValueError("confidence array does not match the export manifest")
    pool = combined(args.pool_keep, len(confidence))
    keep, records = confidence_keep(confidence, frames, pool, definition)
    rule_kept = int(keep.sum())
    keep &= combined(args.input_keep, len(confidence))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.save(args.output_dir / "keep.npy", keep)
    with (args.output_dir / "thresholds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    masks = lambda paths: [dict(path=str(p), sha256=sha256(p)) for p in paths]  # noqa: E731
    result = dict(
        definition=definition,
        order="pool masks (sky, range) -> confidence percentile over the pool -> input masks",
        export_manifest_sha256=sha256(args.export / "manifest.json"),
        confidence_sha256=record["sha256"],
        pool_keep=masks(args.pool_keep),
        input_keep=masks(args.input_keep),
        points=len(keep),
        pool_points=int(pool.sum()),
        pool_and_confidence_points=rule_kept,
        kept_points=int(keep.sum()),
        keep_sha256=sha256(args.output_dir / "keep.npy"),
        thresholds_sha256=sha256(args.output_dir / "thresholds.csv"),
        filter_module_sha256=sha256(Path(confidence_filter.__file__)),
        script_sha256=sha256(Path(__file__)),
        elapsed_s=time.monotonic() - started,
    )
    (args.output_dir / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("points", "pool_points", "pool_and_confidence_points", "kept_points")}))


if __name__ == "__main__":
    main()
