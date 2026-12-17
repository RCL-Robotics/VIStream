#!/usr/bin/env python3
"""Evaluate UMA-VI accumulated start-to-end drift from its two GT segments.

This is a NumPy implementation of the metric defined by the GPLv3 UMA-VI
evaluation tools (dzunigan/uma_vi_tools).  Unlike a conventional ATE score,
the sequence is aligned independently to the short ground-truth segments at
the beginning and end, then the two alignments are compared.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np


OFFICIAL_ASSOCIATION_TOLERANCE_SECONDS = 0.02


@dataclass(frozen=True)
class Trajectory:
    timestamps: np.ndarray
    positions: np.ndarray


@dataclass(frozen=True)
class Similarity:
    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def apply(self, points: np.ndarray) -> np.ndarray:
        return self.scale * (self.rotation @ points.T).T + self.translation

    def inverse(self) -> "Similarity":
        inverse_scale = 1.0 / self.scale
        inverse_rotation = self.rotation.T
        inverse_translation = -inverse_scale * inverse_rotation @ self.translation
        return Similarity(inverse_scale, inverse_rotation, inverse_translation)

    def compose(self, inner: "Similarity") -> "Similarity":
        return Similarity(
            self.scale * inner.scale,
            self.rotation @ inner.rotation,
            self.scale * self.rotation @ inner.translation + self.translation,
        )


def load_trajectory(path: Path) -> Trajectory:
    delimiter = "," if path.suffix.lower() == ".csv" else None
    try:
        if delimiter is None:
            text = path.read_text(encoding="utf-8")
            marker = "# Est Traj"
            if marker in text:
                # OpenVINS appends the runtime trajectory after a diagnostic
                # header containing non-numeric key/value lines.  Evaluate only
                # the canonical trajectory section, not the initializer dumps.
                text = text.split(marker, 1)[1]
            values = np.loadtxt(io.StringIO(text), comments="#", dtype=np.float64)
        else:
            text = "\n".join(line.rstrip().rstrip(",") for line in path.read_text(encoding="utf-8").splitlines())
            values = np.loadtxt(io.StringIO(text), delimiter=delimiter, comments="#", dtype=np.float64)
    except (OSError, ValueError) as exc:
        raise ValueError("could not parse trajectory {}: {}".format(path, exc)) from exc
    values = np.atleast_2d(values)
    if values.shape[0] < 2 or values.shape[1] < 4:
        raise ValueError("trajectory {} must have at least two rows and timestamp+xyz columns".format(path))
    timestamps = values[:, 0].copy()
    if delimiter == ",":
        timestamps *= 1e-9
    positions = values[:, 1:4].copy()
    if not np.all(np.isfinite(timestamps)) or not np.all(np.isfinite(positions)):
        raise ValueError("trajectory {} contains non-finite values".format(path))
    if not np.all(np.diff(timestamps) > 0.0):
        raise ValueError("trajectory {} timestamps are not strictly increasing".format(path))
    return Trajectory(timestamps, positions)


def split_reference(reference: Trajectory) -> Tuple[Trajectory, Trajectory, float]:
    differences = np.diff(reference.timestamps)
    split = int(np.argmax(differences)) + 1
    if split < 3 or len(reference.timestamps) - split < 3:
        raise ValueError("ground truth must contain at least three poses in both endpoint segments")
    gap = float(differences[split - 1])
    return (
        Trajectory(reference.timestamps[:split], reference.positions[:split]),
        Trajectory(reference.timestamps[split:], reference.positions[split:]),
        gap,
    )


def associate(reference_times: np.ndarray, estimate_times: np.ndarray, tolerance: float) -> Tuple[np.ndarray, np.ndarray]:
    if tolerance <= 0.0 or not math.isfinite(tolerance):
        raise ValueError("association tolerance must be finite and positive")
    candidates = []
    for reference_index, timestamp in enumerate(reference_times):
        first = int(np.searchsorted(estimate_times, timestamp - tolerance, side="right"))
        last = int(np.searchsorted(estimate_times, timestamp + tolerance, side="left"))
        for estimate_index in range(first, last):
            difference = abs(float(timestamp - estimate_times[estimate_index]))
            candidates.append((difference, float(timestamp), float(estimate_times[estimate_index]), reference_index, estimate_index))
    used_reference = set()
    used_estimate = set()
    matches = []
    for _, _, _, reference_index, estimate_index in sorted(candidates):
        if reference_index in used_reference or estimate_index in used_estimate:
            continue
        used_reference.add(reference_index)
        used_estimate.add(estimate_index)
        matches.append((reference_index, estimate_index))
    matches.sort()
    if not matches:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    reference_indices, estimate_indices = zip(*matches)
    return np.asarray(reference_indices, dtype=np.int64), np.asarray(estimate_indices, dtype=np.int64)


def fit_umeyama(source: np.ndarray, target: np.ndarray, with_scale: bool) -> Similarity:
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or source.shape[0] < 3:
        raise ValueError("Umeyama alignment requires matching Nx3 arrays with N >= 3")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_variance = float(np.sum(source_centered * source_centered) / source.shape[0])
    if source_variance <= np.finfo(np.float64).eps:
        raise ValueError("estimate endpoint segment has insufficient positional variance")
    covariance = target_centered.T @ source_centered / source.shape[0]
    left, singular_values, right_transpose = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(left) * np.linalg.det(right_transpose) < 0.0:
        correction[2, 2] = -1.0
    rotation = left @ correction @ right_transpose
    scale = float(np.sum(singular_values * np.diag(correction)) / source_variance) if with_scale else 1.0
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("Umeyama alignment produced a non-positive scale")
    translation = target_mean - scale * rotation @ source_mean
    return Similarity(scale, rotation, translation)


def rotation_angle_degrees(rotation: np.ndarray) -> float:
    cosine = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def evaluate(
    reference: Trajectory,
    estimate: Trajectory,
    mode: str,
    tolerance: float = OFFICIAL_ASSOCIATION_TOLERANCE_SECONDS,
    trajectory_time_offset: float = 0.0,
) -> dict:
    if not math.isfinite(trajectory_time_offset):
        raise ValueError("trajectory time offset must be finite")
    estimate_times = estimate.timestamps + trajectory_time_offset
    if not np.all(np.isfinite(estimate_times)):
        raise ValueError("trajectory time offset produces non-finite timestamps")
    start, end, gap = split_reference(reference)
    start_gt, start_estimate = associate(start.timestamps, estimate_times, tolerance)
    end_gt, end_estimate = associate(end.timestamps, estimate_times, tolerance)
    if len(start_gt) < 3 or len(end_gt) < 3:
        raise ValueError(
            "insufficient endpoint associations: start={}, end={} "
            "(need >=3 each; tolerance={}s; trajectory_time_offset={:+.9f}s)".format(
                len(start_gt), len(end_gt), tolerance, trajectory_time_offset
            )
        )
    with_scale = mode == "sim3"
    start_alignment = fit_umeyama(estimate.positions[start_estimate], start.positions[start_gt], with_scale)
    end_alignment = fit_umeyama(estimate.positions[end_estimate], end.positions[end_gt], with_scale)
    drift = end_alignment.compose(start_alignment.inverse())
    errors = np.linalg.norm(start_alignment.apply(estimate.positions) - end_alignment.apply(estimate.positions), axis=1)
    result = {
        "metric": "uma_vi_endpoint_drift_v1",
        "alignment": mode,
        "association_tolerance_seconds": tolerance,
        "trajectory_time_offset_seconds": trajectory_time_offset,
        "ground_truth_gap_seconds": gap,
        "start_association_count": int(len(start_gt)),
        "end_association_count": int(len(end_gt)),
        "estimate_pose_count": int(len(estimate.timestamps)),
        "start_scale_gt_per_estimate": start_alignment.scale,
        "end_scale_gt_per_estimate": end_alignment.scale,
        "scale_drift_end_over_start": end_alignment.scale / start_alignment.scale,
        "translational_drift_m": float(np.linalg.norm(drift.translation)),
        "rotational_drift_deg": rotation_angle_degrees(drift.rotation),
        "alignment_error_m": {
            "rmse": float(np.sqrt(np.mean(errors * errors))),
            "mean": float(np.mean(errors)),
            "median": float(np.median(errors)),
            "std": float(np.std(errors)),
            "min": float(np.min(errors)),
            "max": float(np.max(errors)),
        },
    }
    return result


def format_report(result: dict) -> str:
    error = result["alignment_error_m"]
    return "\n".join(
        (
            "UMA-VI endpoint-drift evaluation ({})".format(result["alignment"]),
            "  endpoint associations: start={} end={}".format(
                result["start_association_count"], result["end_association_count"]
            ),
            "  association tolerance / trajectory time offset: {:.6f} / {:+.6f} s".format(
                result["association_tolerance_seconds"], result["trajectory_time_offset_seconds"]
            ),
            "  GT endpoint gap: {:.6f} s".format(result["ground_truth_gap_seconds"]),
            "  start/end scale: {:.8f} / {:.8f} GT m per estimate unit".format(
                result["start_scale_gt_per_estimate"], result["end_scale_gt_per_estimate"]
            ),
            "  scale drift (end/start): {:.8f}".format(result["scale_drift_end_over_start"]),
            "  translational drift: {:.6f} m".format(result["translational_drift_m"]),
            "  rotational drift: {:.6f} deg".format(result["rotational_drift_deg"]),
            "  alignment error RMSE/mean/median/std: {:.6f} / {:.6f} / {:.6f} / {:.6f} m".format(
                error["rmse"], error["mean"], error["median"], error["std"]
            ),
            "  alignment error min/max: {:.6f} / {:.6f} m".format(error["min"], error["max"]),
        )
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth", type=Path, help="UMA-VI imu0_trajectory.csv")
    parser.add_argument("estimate", type=Path, help="TUM .txt or EuRoC-style .csv trajectory")
    parser.add_argument("--alignment", choices=("se3", "sim3"), default="se3")
    parser.add_argument(
        "--max-difference",
        type=float,
        default=OFFICIAL_ASSOCIATION_TOLERANCE_SECONDS,
        help="timestamp association tolerance in seconds (default: official UMA-VI 0.02)",
    )
    parser.add_argument(
        "--trajectory-time-offset",
        "--time-offset",
        dest="trajectory_time_offset",
        type=float,
        default=0.0,
        help="seconds added to estimate timestamps before association (default: 0)",
    )
    parser.add_argument("--output-json", type=Path, help="write machine-readable metrics")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = make_parser().parse_args(argv)
    reference = load_trajectory(arguments.ground_truth)
    estimate = load_trajectory(arguments.estimate)
    result = evaluate(
        reference,
        estimate,
        arguments.alignment,
        arguments.max_difference,
        arguments.trajectory_time_offset,
    )
    result["ground_truth"] = str(arguments.ground_truth.resolve())
    result["estimate"] = str(arguments.estimate.resolve())
    print(format_report(result))
    if arguments.output_json is not None:
        arguments.output_json.parent.mkdir(parents=True, exist_ok=True)
        arguments.output_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("  JSON: {}".format(arguments.output_json))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        sys.exit(2)
