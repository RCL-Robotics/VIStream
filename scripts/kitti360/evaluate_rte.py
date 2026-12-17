#!/usr/bin/env python3
"""Relative translation and rotation errors of a KITTI-360 trajectory, the KITTI-360 metric of the paper.

The errors follow the KITTI odometry devkit (evaluate_odometry.cpp): segments of 100, 200, ..., 800 m along the ground
truth, starting at every 10th ground-truth pose. For each segment, E = inv(dEst) dGT is the error of the relative pose
between its first and last pose; t_err = |t(E)| / L and r_err = angle(E) / L. The result is the mean over all segments:
t_rel in % and r_rel in deg per 100 m. A run fails if t_rel > 10 % or no segment can be evaluated.

Ground truth is read from the KITTI-360 release (data_poses/<sequence>/), restricted to the frames of the released images
(image_00/data_rect; drive 0002 starts at frame 4391). Frame index -> time comes from image_00/timestamps.txt.
  --frame imu: poses.txt, GPS/IMU body -> world (VIStream estimates the IMU pose; the default)
  --frame cam: cam0_to_world.txt, rectified camera 0 -> world (methods that estimate the camera pose)
The estimate is a TUM file (t x y z qx qy qz qw). Its pose at each ground-truth time is interpolated (linear position,
quaternion slerp) when the bracketing estimate poses are at most --max-gap s apart; other ground-truth poses are left out.
--align se3 (the default, metric methods) uses the estimate as it is; --align sim3 first scales the estimate translations
by the Umeyama scale fitted on all associated positions. A global rigid transform does not change relative errors.

Example:
    scripts/kitti360/evaluate_rte.py --root /data/KITTI-360 --drive 0003 --estimate "$RUN_DIR/evaluation/tracking.tum"
"""

import argparse
import datetime
import json
import math
from pathlib import Path

import numpy as np

SEGMENT_LENGTHS_M = (100, 200, 300, 400, 500, 600, 700, 800)
START_STEP = 10
FAILURE_T_REL_PCT = 10.0


def timestamp_ns(line):
    """'2013-05-28 08:46:02.802198661' (UTC) -> integer nanoseconds."""
    day, clock = line.strip().split(" ")
    seconds, fraction = clock.split(".")
    moment = datetime.datetime.fromisoformat("{} {}".format(day, seconds)).replace(tzinfo=datetime.timezone.utc)
    return int(moment.timestamp()) * 10**9 + int((fraction + "000000000")[:9])


def quaternion_to_rotation(q):
    """Quaternion x y z w -> rotation matrix."""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def slerp(q0, q1, fraction):
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + fraction * (q1 - q0)
        return q / np.linalg.norm(q)
    angle = math.acos(dot)
    return (math.sin((1 - fraction) * angle) * q0 + math.sin(fraction * angle) * q1) / math.sin(angle)


def load_ground_truth(root, drive, frame):
    """[(time s, frame index, 4x4 pose)] within the released image span, and the span (first, last frame)."""
    sequence = "2013_05_28_drive_{}_sync".format(drive)
    images = root / "data_2d_raw" / sequence / "image_00"
    times = [timestamp_ns(line) for line in open(images / "timestamps.txt") if line.strip()]
    indices = sorted(int(path.stem) for path in (images / "data_rect").glob("*.png"))
    first, last = indices[0], indices[-1]
    pose_file = root / "data_poses" / sequence / ("cam0_to_world.txt" if frame == "cam" else "poses.txt")
    rows = []
    for line in open(pose_file):
        values = line.split()
        if not values:
            continue
        index = int(values[0])
        if index < first or index > last or index >= len(times):
            continue
        matrix = np.array(values[1:], float)
        pose = np.eye(4)
        pose[:3, :] = matrix.reshape(4, 4)[:3] if matrix.size == 16 else matrix.reshape(3, 4)
        rows.append((times[index] / 1e9, index, pose))
    rows.sort(key=lambda row: row[0])
    return rows, (first, last)


def load_estimate(path):
    """TUM rows sorted by time, without non-finite rows and repeated times."""
    rows = np.loadtxt(path, comments="#", ndmin=2)
    rows = rows[np.isfinite(rows).all(1)]
    rows = rows[np.argsort(rows[:, 0])]
    return rows[np.r_[True, np.diff(rows[:, 0]) > 0]]


def associate(ground_truth, estimate, max_gap_s):
    """[(time, frame index, ground-truth pose, estimate pose)] for the ground-truth poses the estimate covers."""
    times = estimate[:, 0]
    pairs = []
    for time, index, gt_pose in ground_truth:
        j = np.searchsorted(times, time)
        if j < len(times) and abs(times[j] - time) < 1e-3:
            position, quaternion = estimate[j, 1:4], estimate[j, 4:8]
        elif j > 0 and abs(times[j - 1] - time) < 1e-3:
            position, quaternion = estimate[j - 1, 1:4], estimate[j - 1, 4:8]
        elif 0 < j < len(times) and times[j] - times[j - 1] <= max_gap_s:
            fraction = (time - times[j - 1]) / (times[j] - times[j - 1])
            position = (1 - fraction) * estimate[j - 1, 1:4] + fraction * estimate[j, 1:4]
            quaternion = slerp(estimate[j - 1, 4:8], estimate[j, 4:8], fraction)
        else:
            continue
        pose = np.eye(4)
        pose[:3, :3] = quaternion_to_rotation(np.asarray(quaternion, float))
        pose[:3, 3] = position
        pairs.append((time, index, gt_pose, pose))
    return pairs


def umeyama_scale(source, target):
    """Scale s of target ~ s R source + t."""
    source_centered = source - source.mean(0)
    target_centered = target - target.mean(0)
    u, singular, vt = np.linalg.svd(target_centered.T @ source_centered / len(source))
    signs = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    return float((singular * np.diag(signs)).sum() / source_centered.var(0).sum())


def segment_errors(gt_poses, estimate_poses):
    """[(first index, r_err rad/m, t_err m/m, length)] of the devkit segments."""
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gt_poses[:, :3, 3], axis=0), axis=1))]
    errors = []
    for first in range(0, len(gt_poses), START_STEP):
        for length in SEGMENT_LENGTHS_M:
            last = np.searchsorted(distance, distance[first] + length, side="right")
            if last >= len(gt_poses):
                continue
            gt_delta = np.linalg.inv(gt_poses[first]) @ gt_poses[last]
            estimate_delta = np.linalg.inv(estimate_poses[first]) @ estimate_poses[last]
            error = np.linalg.inv(estimate_delta) @ gt_delta
            angle = math.acos(max(-1.0, min(1.0, (np.trace(error[:3, :3]) - 1) / 2)))
            errors.append((first, angle / length, float(np.linalg.norm(error[:3, 3])) / length, length))
    return errors


def evaluate(root, drive, estimate_path, frame="imu", align="se3", max_gap_s=3.0):
    ground_truth, span = load_ground_truth(root, drive, frame)
    estimate = load_estimate(estimate_path)
    pairs = associate(ground_truth, estimate, max_gap_s)
    raw = np.loadtxt(estimate_path, comments="#", ndmin=2)
    result = {
        "drive": drive, "estimate": str(estimate_path), "frame": frame, "align": align, "max_gap_s": max_gap_s,
        "image_span_frames": list(span), "gt_poses_in_span": len(ground_truth), "associated": len(pairs),
        "coverage": round(len(pairs) / max(len(ground_truth), 1), 4), "nonfinite_rows": int((~np.isfinite(raw).all(1)).sum()),
        "gt_path_m": None, "scale": None, "segments": 0, "t_rel_pct": None, "r_rel_deg_per_100m": None,
    }
    gt_start, gt_end = ground_truth[0][0], ground_truth[-1][0]
    overlap = min(estimate[-1, 0], gt_end) - max(estimate[0, 0], gt_start)
    result["span_coverage"] = round(max(0.0, overlap) / (gt_end - gt_start), 4)
    if len(pairs) < 2:
        result["outcome"] = "failed (no evaluable trajectory)"
        return result
    gt_poses = np.array([pair[2] for pair in pairs])
    estimate_poses = np.array([pair[3] for pair in pairs])
    result["gt_path_m"] = round(float(np.linalg.norm(np.diff(gt_poses[:, :3, 3], axis=0), axis=1).sum()), 1)
    if align == "sim3":
        scale = umeyama_scale(estimate_poses[:, :3, 3], gt_poses[:, :3, 3])
        estimate_poses = estimate_poses.copy()
        estimate_poses[:, :3, 3] *= scale
        result["scale"] = round(scale, 6)
    errors = segment_errors(gt_poses, estimate_poses)
    result["segments"] = len(errors)
    if not errors:
        result["outcome"] = "failed (no evaluable segment)"
        return result
    errors = np.array(errors)
    result["t_rel_pct"] = round(float(errors[:, 2].mean() * 100), 4)
    result["r_rel_deg_per_100m"] = round(float(math.degrees(errors[:, 1].mean()) * 100), 4)
    result["per_length"] = {
        int(length): {
            "t_rel_pct": round(float(errors[errors[:, 3] == length, 2].mean() * 100), 4),
            "r_rel_deg_per_100m": round(float(math.degrees(errors[errors[:, 3] == length, 1].mean()) * 100), 4),
            "segments": int((errors[:, 3] == length).sum()),
        }
        for length in SEGMENT_LENGTHS_M if (errors[:, 3] == length).any()
    }
    failed = result["t_rel_pct"] > FAILURE_T_REL_PCT
    result["outcome"] = "failed (t_rel > 10 %)" if failed else "success"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="KITTI-360 root with data_2d_raw/ and data_poses/")
    parser.add_argument("--drive", required=True, help="drive number, e.g. 0003")
    parser.add_argument("--estimate", type=Path, required=True, help="TUM trajectory, e.g. <run>/evaluation/tracking.tum")
    parser.add_argument("--frame", choices=("imu", "cam"), default="imu")
    parser.add_argument("--align", choices=("se3", "sim3"), default="se3")
    parser.add_argument("--max-gap", type=float, default=3.0, help="largest estimate gap bridged by interpolation, s")
    parser.add_argument("--output", type=Path, help="JSON result")
    arguments = parser.parse_args()
    result = evaluate(arguments.root, arguments.drive, arguments.estimate, arguments.frame, arguments.align,
                      arguments.max_gap)
    if arguments.output:
        arguments.output.write_text(json.dumps(result, indent=1))
    print(json.dumps({key: value for key, value in result.items() if key != "per_length"}))


if __name__ == "__main__":
    main()
