#!/usr/bin/env python3
"""Explicitly materialize a point cloud from one canonical VIStream run."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_vistream_reconstruction import (  # noqa: E402
    MaterializationConfig,
    PointcloudPreparation,
    materialize_artifact,
)


def write_binary_ply_atomic(path: Path, points_m: np.ndarray) -> None:
    points = np.asarray(points_m, dtype=np.float32).reshape(-1, 3)
    if len(points) == 0 or not np.isfinite(points).all():
        raise ValueError("cannot export an empty or non-finite point cloud")
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            header = (
                "ply\n"
                "format binary_little_endian 1.0\n"
                "comment generated lazily from depth, T_G_C, and model_to_metric\n"
                "comment coordinates: VIStream global G, units: meters\n"
                "element vertex {}\n"
                "property float x\n"
                "property float y\n"
                "property float z\n"
                "end_header\n"
            ).format(len(points))
            stream.write(header.encode("ascii"))
            stream.write(points.astype("<f4", copy=False).tobytes())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, str(path))
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def write_npy_atomic(path: Path, points_m: np.ndarray) -> None:
    points = np.asarray(points_m, dtype=np.float32).reshape(-1, 3)
    if len(points) == 0 or not np.isfinite(points).all():
        raise ValueError("cannot export an empty or non-finite point cloud")
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".npy", dir=str(path.parent)
    )
    os.close(descriptor)
    try:
        np.save(temporary_name, points, allow_pickle=False)
        os.replace(temporary_name, str(path))
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def _triplet(values: Optional[Sequence[float]]) -> Optional[Tuple[float, float, float]]:
    return (
        None
        if values is None
        else (float(values[0]), float(values[1]), float(values[2]))
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="canonical *.vistream.h5 output"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="explicit .ply or .npy export"
    )
    parser.add_argument("--scale-mode", choices=("final", "per-frame"), default="final")
    parser.add_argument("--pixel-stride", type=int, default=1)
    parser.add_argument("--confidence-min", type=float)
    parser.add_argument("--depth-min-model", type=float, default=1.0e-8)
    parser.add_argument("--depth-max-m", type=float)
    parser.add_argument("--voxel-size", type=float)
    parser.add_argument("--max-points", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--crop-min", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--crop-max", nargs=3, type=float, metavar=("X", "Y", "Z"))
    return parser


def run(arguments: argparse.Namespace) -> int:
    preparation = PointcloudPreparation(
        voxel_size_m=arguments.voxel_size,
        max_points=arguments.max_points,
        seed=arguments.seed,
        crop_min_m=_triplet(arguments.crop_min),
        crop_max_m=_triplet(arguments.crop_max),
    )
    materialized = materialize_artifact(
        arguments.run.expanduser().resolve(),
        MaterializationConfig(
            scale_mode=arguments.scale_mode,
            pixel_stride=arguments.pixel_stride,
            confidence_min=arguments.confidence_min,
            depth_min_model=arguments.depth_min_model,
            depth_max_m=arguments.depth_max_m,
        ),
        preparation,
    )
    points = materialized.points_m
    suffix = arguments.output.suffix.lower()
    if suffix == ".ply":
        write_binary_ply_atomic(arguments.output, points)
    elif suffix == ".npy":
        write_npy_atomic(arguments.output, points)
    else:
        raise ValueError("output extension must be .ply or .npy")
    return len(points)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = make_parser()
    arguments = parser.parse_args(argv)
    try:
        count = run(arguments)
        print("Wrote {} metric points to {}".format(count, arguments.output))
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
