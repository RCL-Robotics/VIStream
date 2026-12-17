#!/usr/bin/python3
"""KITTI-360 poses.txt → TUM-format GT for ov_eval.

KITTI-360 poses.txt format:
  frame_id  R(3x3 row-major)  t(3x1)        # 13 numbers per line (T_world_from_imupose)
  Frames are sparse (only frames where vehicle moved > threshold).

OXTS timestamps.txt provides 100 Hz timestamps. Image timestamps.txt provides
the ~10 Hz timestamps that the frame_id in poses.txt refers to (frame_id 0 ↔
image_00/data_rect/0000000000.png).

TUM format (one row per pose, t and q):
  timestamp_sec  tx ty tz  qx qy qz qw

Body frame: KITTI-360 docs and the R-matrix check both say poses.txt is in
the "GPS/IMU" frame = FRD (x=fwd, y=right, z=down). Our IMU bag is published
in the same FRD frame (FLU→FRD sign flip in kitti360_to_bag.py), so the GT
and the VIO estimate share a body convention and ATE rotation will be
meaningful directly with posyaw alignment.
"""

import argparse
import datetime as dt
import os
import sys

import numpy as np


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix → (qx, qy, qz, qw). No external deps."""
    # Shepperd's method, branch on largest trace term
    m = R
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif (m[0, 0] > m[1, 1]) and (m[0, 0] > m[2, 2]):
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    return np.array([qx, qy, qz, qw])


def load_image_timestamps(path: str) -> list:
    """ISO-ish timestamps with 9-digit subseconds; truncate to µs and return UNIX seconds."""
    out = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        date_part, time_part = line.split(" ")
        sec_part, frac_part = time_part.split(".")
        frac_us = frac_part[:6].ljust(6, "0")
        t = dt.datetime.fromisoformat(f"{date_part} {sec_part}.{frac_us}")
        out.append((t - dt.datetime(1970, 1, 1)).total_seconds())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seq", default="2013_05_28_drive_0003_sync")
    parser.add_argument("--root", required=True,
                        help="KITTI-360 root with data_poses/ and data_2d_raw/")
    parser.add_argument("--out", default=None,
                        help="output TUM file (default: ov_data/kitti360/dataset-<seqXX>.txt)")
    args = parser.parse_args()

    poses_path = os.path.join(args.root, "data_poses", args.seq, "poses.txt")
    img_ts_path = os.path.join(args.root, "data_2d_raw", args.seq, "image_00", "timestamps.txt")
    if not os.path.isfile(poses_path):
        sys.exit(f"poses.txt not found: {poses_path}")
    if not os.path.isfile(img_ts_path):
        sys.exit(f"image timestamps.txt not found: {img_ts_path}")

    img_ts = load_image_timestamps(img_ts_path)

    # poses.txt frame_id indexes into image frames (= 0..N-1).
    poses = []
    skipped = 0
    for line in open(poses_path):
        tok = line.strip().split()
        if len(tok) < 13:
            continue
        frame_id = int(tok[0])
        if frame_id < 0 or frame_id >= len(img_ts):
            skipped += 1
            continue
        # 12 numbers = 3x4 [R | t] row-major: R[0,0], R[0,1], R[0,2], t[0],
        # R[1,0], R[1,1], R[1,2], t[1], R[2,0], R[2,1], R[2,2], t[2]
        vals = np.array([float(x) for x in tok[1:13]]).reshape(3, 4)
        R = vals[:, :3]
        t = vals[:, 3]
        ts = img_ts[frame_id]
        q = rot_to_quat(R)
        poses.append((ts, t, q))

    if skipped:
        print(f"[WARN] skipped {skipped} poses whose frame_id was out of image-timestamp range",
              file=sys.stderr)

    # default output path = ov_data/kitti360/dataset-<seqNN>.txt
    if args.out is None:
        seq_no = args.seq.split("_drive_")[1].split("_")[0]
        # scripts/kitti360/<this file> → repository root
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
        ov_data_root = os.path.join(repo_root, "ov_data", "kitti360")
        os.makedirs(ov_data_root, exist_ok=True)
        args.out = os.path.join(ov_data_root, f"dataset-{seq_no}.txt")

    with open(args.out, "w") as f:
        f.write("# timestamp(s) tx ty tz qx qy qz qw\n")
        for ts, t, q in poses:
            f.write(f"{ts:.9f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                    f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")

    print(f"wrote {len(poses)} poses → {args.out}")
    if poses:
        first_t, _, _ = poses[0]
        last_t, _, _ = poses[-1]
        print(f"  time span: {last_t - first_t:.1f}s")


if __name__ == "__main__":
    main()
