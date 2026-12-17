#!/usr/bin/python3
"""KITTI-360 → rosbag converter.

Reads:
  data_2d_raw/<seq>/image_00/data_rect/*.png         (perspective rectified left cam, ~10 Hz)
  data_2d_raw/<seq>/image_00/timestamps.txt
  data_poses/<seq>_extract/oxts/data/*.txt           (raw 100 Hz OXTS samples)
  data_poses/<seq>_extract/oxts/timestamps.txt

Writes:
  <out_bag>  with topics
    /kitti360/cam0/image_raw  sensor_msgs/Image       ~10 Hz, mono8, or bgr8 with --rgb
    /kitti360/imu0            sensor_msgs/Imu        ~100 Hz

Important conventions used by this converter:

  KITTI-360 mixes two body frames within its own data:
    * `poses.txt` and `calib_cam_to_pose.txt` → FRD body (x=fwd, y=right, z=down)
    * `oxts/data/*.txt` accel/gyro field labels (af, al, au, wf, wl, wu) are
      projections onto FLU axes (x=fwd, y=left,  z=up)

  We publish the IMU **in the FRD pose frame of poses.txt** so that:
    - it matches the GT pose body frame (no 180° rotation RMSE artifact)
    - cam→IMU extrinsic in kalibr yaml is calib_cam_to_pose (times inv(R_rect_00) for data_rect)

  IMU fields: the vehicle-body fields ax, ay, az / wx, wy, wz, not af, al, au / wf, wl, wu.
  The f/l/u fields are expressed in a frame levelled to the earth surface (KITTI dataformat.txt), so they do
  not follow the vehicle's pitch and roll. Against GT motion on drives 0003 and 0007, the body fields with
  a fixed mounting rotation fit better (accel residual RMS 0.17/0.15/0.12 against 0.34/0.32/0.13 m/s^2;
  gyro correlation 0.98/0.98/1.00 against 0.95/0.94/1.00), and the estimator diverged on the f/l/u bags.
  Conversion: a_pose = R_POSE_MEAS * diag(1, -1, -1) * (ax, ay, az), and the same for (wx, wy, wz), where
  diag(1, -1, -1) maps FLU to FRD and R_POSE_MEAS is the OXTS-to-pose mounting rotation fitted to GT on
  0003 and 0007 and averaged (pitch 2.58 deg, roll 0.21 deg, yaw 0.18 deg). --imu-fields level restores
  the f/l/u conversion without rotation.
"""

import argparse
import datetime as dt
import os
import sys

import cv2
import numpy as np
import rosbag
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, Imu

# OXTS body (FRD) to poses.txt pose frame, fitted to GT on drives 0003 and 0007 (see module docstring).
R_POSE_MEAS = np.array([[0.99898359, -0.00298220, 0.04497664],
                        [0.00314782, 0.99998852, -0.00361195],
                        [-0.04496535, 0.00374985, 0.99898151]])
FLU_TO_FRD = np.diag([1.0, -1.0, -1.0])


# KITTI raw dataformat.txt field indices for OXTS .txt files
OXTS_FIELDS = {
    "lat":   0, "lon":   1, "alt":   2,
    "roll":  3, "pitch": 4, "yaw":   5,
    "vn":    6, "ve":    7, "vf":    8, "vl":  9, "vu": 10,
    "ax":   11, "ay":   12, "az":   13,
    "af":   14, "al":   15, "au":   16,
    "wx":   17, "wy":   18, "wz":   19,
    "wf":   20, "wl":   21, "wu":   22,
}


def parse_ts_line(line: str) -> dt.datetime:
    """KITTI timestamps look like '2013-05-28 09:57:31.563693723' (9 digits → ns)."""
    line = line.strip()
    # datetime.fromisoformat doesn't accept 9-digit subsecond on Py3.8.
    # Strip below microsecond precision.
    date_part, time_part = line.split(" ")
    sec_part, frac_part = time_part.split(".")
    frac_us = frac_part[:6].ljust(6, "0")
    return dt.datetime.fromisoformat(f"{date_part} {sec_part}.{frac_us}")


def load_timestamps(path: str) -> list:
    with open(path) as f:
        return [parse_ts_line(line) for line in f if line.strip()]


def dt_to_rostime(t: dt.datetime) -> rospy.Time:
    epoch = dt.datetime(1970, 1, 1)
    delta = t - epoch
    return rospy.Time(secs=int(delta.total_seconds()),
                      nsecs=delta.microseconds * 1000)


def write_imu_msgs(bag: rosbag.Bag, oxts_dir: str, frame_id: str,
                   topic: str, max_packets: int = -1, fields: str = "body") -> int:
    ts_path = os.path.join(oxts_dir, "timestamps.txt")
    data_dir = os.path.join(oxts_dir, "data")
    times = load_timestamps(ts_path)
    files = sorted(os.listdir(data_dir))
    if len(times) != len(files):
        print(f"[WARN] OXTS: {len(times)} timestamps vs {len(files)} data files; "
              f"using min={min(len(times), len(files))}", file=sys.stderr)
    n_iter = min(len(times), len(files))
    if max_packets > 0:
        n_iter = min(n_iter, max_packets)

    n_written = 0
    last_pct = -1
    for i in range(n_iter):
        with open(os.path.join(data_dir, files[i])) as f:
            tokens = f.read().split()
        if len(tokens) < 23:
            continue
        vals = [float(x) for x in tokens[:23]]
        if fields == "body":
            acc = R_POSE_MEAS @ FLU_TO_FRD @ np.array([vals[OXTS_FIELDS[k]] for k in ("ax", "ay", "az")])
            gyr = R_POSE_MEAS @ FLU_TO_FRD @ np.array([vals[OXTS_FIELDS[k]] for k in ("wx", "wy", "wz")])
        else:  # levelled f/l/u fields, FLU -> FRD only
            acc = FLU_TO_FRD @ np.array([vals[OXTS_FIELDS[k]] for k in ("af", "al", "au")])
            gyr = FLU_TO_FRD @ np.array([vals[OXTS_FIELDS[k]] for k in ("wf", "wl", "wu")])

        msg = Imu()
        msg.header.stamp = dt_to_rostime(times[i])
        msg.header.frame_id = frame_id
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = acc
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = gyr
        # We don't trust OXTS internal orientation for this conversion;
        # leave orientation_covariance[0] = -1 to signal "not set"
        msg.orientation_covariance[0] = -1.0
        bag.write(topic, msg, msg.header.stamp)
        n_written += 1

        pct = int(100 * (i + 1) / n_iter)
        if pct != last_pct and pct % 10 == 0:
            print(f"  IMU {pct}%  ({n_written}/{n_iter})")
            last_pct = pct
    return n_written


def write_image_msgs(bag: rosbag.Bag, image_dir: str, frame_id: str,
                     topic: str, max_frames: int = -1, rgb: bool = False) -> int:
    ts_path = os.path.join(image_dir, "timestamps.txt")
    data_dir = os.path.join(image_dir, "data_rect")
    times = load_timestamps(ts_path)
    # The file name is the frame index into timestamps.txt; pair by index so a
    # missing PNG cannot shift every later timestamp.
    files = sorted([f for f in os.listdir(data_dir) if f.endswith(".png")])
    files = [f for f in files if int(f[:-4]) < len(times)]
    if len(times) != len(files):
        print(f"[WARN] images: {len(times)} timestamps vs {len(files)} pngs", file=sys.stderr)
    n_iter = len(files)
    if max_frames > 0:
        n_iter = min(n_iter, max_frames)

    bridge = CvBridge()
    n_written = 0
    last_pct = -1
    for i in range(n_iter):
        flag = cv2.IMREAD_COLOR if rgb else cv2.IMREAD_GRAYSCALE
        img = cv2.imread(os.path.join(data_dir, files[i]), flag)
        if img is None:
            print(f"[WARN] failed to read {files[i]}", file=sys.stderr)
            continue
        msg = bridge.cv2_to_imgmsg(img, encoding="bgr8" if rgb else "mono8")
        msg.header.stamp = dt_to_rostime(times[int(files[i][:-4])])
        msg.header.frame_id = frame_id
        bag.write(topic, msg, msg.header.stamp)
        n_written += 1

        pct = int(100 * (i + 1) / n_iter)
        if pct != last_pct and pct % 10 == 0:
            print(f"  cam {pct}%  ({n_written}/{n_iter})")
            last_pct = pct
    return n_written


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seq", default="2013_05_28_drive_0003_sync",
                        help="sequence name; matching extract dir uses '_extract' suffix")
    parser.add_argument("--root", required=True,
                        help="KITTI-360 root directory (containing data_2d_raw/, data_poses/)")
    parser.add_argument("--out", default=None,
                        help="output bag path (default: <root>/bags/<seq>.bag)")
    parser.add_argument("--cam-topic", default="/kitti360/cam0/image_raw")
    parser.add_argument("--imu-topic", default="/kitti360/imu0")
    parser.add_argument("--cam-frame", default="cam0")
    parser.add_argument("--imu-frame", default="imu0")
    parser.add_argument("--max-frames", type=int, default=-1,
                        help="cap camera frames (and proportionally IMU); useful for smoke test")
    parser.add_argument("--imu-fields", choices=("body", "level"), default="body",
                        help="OXTS fields: body ax..wz with the mounting rotation (default) or levelled af..wu")
    parser.add_argument("--rgb", action="store_true",
                        help="publish colour images as bgr8 (default: mono8)")
    args = parser.parse_args()

    image_dir = os.path.join(args.root, "data_2d_raw", args.seq, "image_00")
    extract_seq = args.seq.replace("_sync", "_extract")
    oxts_dir = os.path.join(args.root, "data_poses", extract_seq, "oxts")
    if not os.path.isdir(image_dir):
        sys.exit(f"image dir not found: {image_dir}")
    if not os.path.isdir(oxts_dir):
        sys.exit(f"oxts dir not found: {oxts_dir}")

    out_path = args.out or os.path.join(args.root, "bags", f"{args.seq}.bag")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"writing {out_path}")
    print(f"  cam   : {image_dir}")
    print(f"  imu   : {oxts_dir}")

    max_imu = -1
    if args.max_frames > 0:
        # Each cam frame at 10 Hz ↔ 10 IMU samples at 100 Hz, +a margin.
        max_imu = args.max_frames * 12

    with rosbag.Bag(out_path, "w") as bag:
        print("IMU pass:")
        n_imu = write_imu_msgs(bag, oxts_dir, args.imu_frame, args.imu_topic, max_imu,
                               args.imu_fields)
        print("camera pass:")
        n_cam = write_image_msgs(bag, image_dir, args.cam_frame, args.cam_topic, args.max_frames,
                                 args.rgb)

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"\ndone. wrote {n_imu} IMU + {n_cam} cam msgs → {out_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
