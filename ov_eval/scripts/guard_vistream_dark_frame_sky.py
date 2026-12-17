#!/usr/bin/env python3
"""Exempt dark frames from the conservative sky mask of a full-resolution export.

HorizonStream's sky model can label most of a dark indoor frame as sky
connected to the image top, although it shows ceilings, beams and walls. This
keeps the accepted sky mask in every frame whose official RGB grid has a mean
value of at least --dark-mean and drops it only in darker frames. The output is
the guarded sky mask: the sky keep mask outside exempt frames and every point
inside them. Nothing in the inputs is modified.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fullres", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dark-mean", type=float, default=40.0)
    args = parser.parse_args()
    sky_dir = args.fullres / "sky-mask"
    inputs = {
        "manifest.json": args.fullres / "manifest.json",
        "sky keep.npy": sky_dir / "keep.npy",
        "sky frame-statistics.json": sky_dir / "frame-statistics.json",
        "sky rgb-grid.npy": sky_dir / "rgb-grid.npy",
    }
    frames = json.loads(inputs["sky frame-statistics.json"].read_text())
    sky_keep = np.load(inputs["sky keep.npy"])
    rgb = np.load(inputs["sky rgb-grid.npy"], mmap_mode="r")
    if sky_keep.dtype != bool:
        raise ValueError("the sky keep mask is not boolean")

    exempt = np.zeros_like(sky_keep)
    records = []
    for frame in frames:
        mean = float(np.asarray(rgb[frame["mask_index"]], dtype=np.float64).mean())
        start, count = frame["start"], frame["points"]
        dark = mean < args.dark_mean
        if dark:
            exempt[start:start + count] = True
        records.append(
            {
                "frame_index": frame["frame_index"],
                "mean_rgb": mean,
                "sky_exempt": dark,
                "points": count,
                "sky_retained_fraction": frame["retained_fraction"],
                "kept_with_sky": int(sky_keep[start:start + count].sum()),
                "kept_with_guarded_sky": int(count if dark else sky_keep[start:start + count].sum()),
            }
        )
    if int(sum(r["points"] for r in records)) != len(sky_keep):
        raise ValueError("frame ranges do not cover the export")
    guarded = sky_keep | exempt
    if not np.array_equal(guarded[~exempt], sky_keep[~exempt]):
        raise ValueError("guard changed points outside exempt frames")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    out = args.output_dir / "keep-with-guarded-sky.npy"
    np.save(out, guarded)
    (args.output_dir / "frames.json").write_text(json.dumps(records, indent=1) + "\n")
    summary = {
        "rule": "skip the sky keep mask in frames whose official RGB grid mean is below dark_mean",
        "dark_mean": args.dark_mean,
        "frames": len(records),
        "exempt_frames": int(sum(r["sky_exempt"] for r in records)),
        "exempt_frames_with_sky_removal": int(sum(r["sky_exempt"] and r["sky_retained_fraction"] < 1.0 for r in records)),
        "points": int(len(guarded)),
        "kept_with_sky": int(sky_keep.sum()),
        "kept_with_guarded_sky": int(guarded.sum()),
        "added_points": int(guarded.sum() - sky_keep.sum()),
        "outside_exempt_frames_identical": True,
        "inputs_sha256": {name: sha256(path) for name, path in inputs.items()},
        "output_sha256": sha256(out),
        "script_sha256": sha256(Path(__file__)),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "inputs_sha256"}, indent=1))


if __name__ == "__main__":
    main()
