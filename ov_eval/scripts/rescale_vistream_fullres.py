#!/usr/bin/env python3
"""Apply a per-frame scale correction to a saved full-resolution cloud.

The correction is a sigma.npz from vistream_submap_scale.py (or the evaluator's
corrections/<name>/ cache) for the same run: every exported point of Depth frame
k moves about its camera centre, p' = C_k + sigma_k (p - C_k), which is the
frame's metric Depth multiplied by sigma_k. The output is a new export
directory with the corrected xyz.npy, frames.json (native_scale times sigma,
plus the sigma) and manifest.json. RGB, confidence and pixel indices are
unchanged and referenced from the source export, so point order and every keep
mask of the source (sky, confidence, range) still apply to the output.
"""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(directory, record):
    path = Path(directory) / record["path"]
    if sha256(path) != record["sha256"]:
        raise ValueError("asset identity mismatch: " + record["path"])
    return path


def rescale(export_dir, correction, output_dir):
    started = time.monotonic()
    export_dir, output_dir = Path(export_dir).resolve(), Path(output_dir).resolve()
    manifest = json.loads((export_dir / "manifest.json").read_text())
    if manifest.get("schema_name") != "vistream.fullres-pointcloud":
        raise ValueError("expected full-resolution point-cloud manifest")
    frames = json.loads(checked(export_dir, manifest["frames"]).read_text())
    xyz = np.load(checked(export_dir, manifest["arrays"]["xyz"]), mmap_mode="r", allow_pickle=False)
    if xyz.dtype != np.float32 or xyz.shape != (manifest["points"], 3):
        raise ValueError("expected float32 XYZ[N, 3]")
    saved = np.load(correction)
    sigma = dict(zip(saved["frame_index"].tolist(), saved["sigma"].tolist()))
    runtime = dict(zip(saved["frame_index"].tolist(), saved["runtime_scale"].tolist()))
    output_dir.mkdir(parents=True, exist_ok=False)
    out = np.lib.format.open_memmap(output_dir / "xyz.npy", mode="w+", dtype=np.float32, shape=xyz.shape)
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    covered = 0
    new_frames = []
    for frame in frames:
        index = frame["frame_index"]
        if index not in sigma:
            raise ValueError("No correction for Depth frame %d" % index)
        if not np.isclose(runtime[index], frame["native_scale"], rtol=1e-9, atol=0):
            raise ValueError("Correction belongs to another run (frame %d scale)" % index)
        rows = slice(frame["start"], frame["start"] + frame["count"])
        centre = np.asarray(frame["T_G_C"], dtype=np.float64)[:3, 3]
        points = (centre + sigma[index] * (np.asarray(xyz[rows], dtype=np.float64) - centre)).astype(np.float32)
        out[rows] = points
        covered += frame["count"]
        if len(points):
            lower, upper = np.minimum(lower, points.min(0)), np.maximum(upper, points.max(0))
        new_frames.append(dict(frame, native_scale=frame["native_scale"] * sigma[index],
                               runtime_scale=frame["native_scale"], scale_correction=sigma[index]))
    if covered != len(xyz):
        raise ValueError("frames do not cover the exported points")
    out.flush()
    del out
    (output_dir / "frames.json").write_text(json.dumps(new_frames))
    relative = Path(os.path.relpath(export_dir, output_dir))
    result = copy.deepcopy(manifest)
    for name, record in result["arrays"].items():
        if name != "xyz":
            record["path"] = (relative / record["path"]).as_posix()
    result["arrays"]["xyz"].update(path="xyz.npy", sha256=sha256(output_dir / "xyz.npy"),
                                   bytes=(output_dir / "xyz.npy").stat().st_size)
    result["frames"] = dict(path="frames.json", sha256=sha256(output_dir / "frames.json"),
                            bytes=(output_dir / "frames.json").stat().st_size)
    result["bounds_xyz"] = [lower.tolist(), upper.tolist()]
    scales = np.array([f["native_scale"] for f in new_frames])
    corrections = np.array([f["scale_correction"] for f in new_frames])
    result["display_scale"] = dict(
        manifest["display_scale"], min=float(scales.min()), median=float(np.median(scales)),
        max=float(scales.max()),
        correction=dict(
            definition="frame_field = runtime scale times sigma; points moved about the camera centre",
            sigma=dict(path=str(Path(correction).resolve()), sha256=sha256(correction)),
            min=float(corrections.min()), median=float(np.median(corrections)), max=float(corrections.max()),
        ),
    )
    result["provenance"] = dict(
        source_manifest=dict(path=str(export_dir / "manifest.json"), sha256=sha256(export_dir / "manifest.json")),
        script=dict(path=Path(__file__).name, sha256=sha256(__file__)),
        elapsed_s=time.monotonic() - started,
    )
    result.pop("validation", None)
    (output_dir / "manifest.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", type=Path, required=True, help="Source full-resolution export directory")
    parser.add_argument("--correction", type=Path, required=True, help="sigma.npz of the same run")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = rescale(args.export, args.correction, args.output_dir)
    print(json.dumps(dict(points=result["points"], display_scale=result["display_scale"]), indent=1))


if __name__ == "__main__":
    main()
