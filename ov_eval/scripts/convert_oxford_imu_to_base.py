#!/usr/bin/env python3
"""Convert Oxford Spires OpenVINS IMU poses to GT base-frame poses.

OpenVINS logs ``T_world_imu`` while the Oxford Spires TUM ground truth uses
the platform base frame. Non-pose lines are copied unchanged so the segmented
OpenVINS estimate remains compatible with ``eval_odom.sh``.
"""

import argparse
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

Matrix4 = List[List[float]]

# Dataset calibration convention: P_target = T_target_source * P_source.
T_CAM0_LIDAR: Matrix4 = [
    [0.009769443369467168, 0.9999460020163569, 0.0035427429705001123, 0.00035060884033447846],
    [0.007671197638838445, 0.003467861351881818, -0.9999645627043141, -0.079574053851818],
    [-0.9999228523756403, 0.009796274248324188, -0.007636904334543504, -0.053826061545697405],
    [0.0, 0.0, 0.0, 1.0],
]
T_CAM0_IMU: Matrix4 = [
    [-0.999962580373083831, -0.006850187891528380, 0.005283254627205095, -0.000854460098091899],
    [-0.005310930069498352, 0.004028223061081415, -0.999977783473596782, 0.005115741648037186],
    [0.006828753576021343, -0.999968423673878615, -0.004064453195332884, -0.068987478511731773],
    [0.0, 0.0, 0.0, 1.0],
]
T_BASE_LIDAR: Matrix4 = [
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.124],
    [0.0, 0.0, 0.0, 1.0],
]


def matmul44(left: Matrix4, right: Matrix4) -> Matrix4:
    return [
        [sum(left[row][index] * right[index][column] for index in range(4)) for column in range(4)]
        for row in range(4)
    ]


def inverse_se3(transform: Matrix4) -> Matrix4:
    rotation_transpose = [[transform[column][row] for column in range(3)] for row in range(3)]
    translation = [transform[row][3] for row in range(3)]
    inverse_translation = [
        -sum(rotation_transpose[row][column] * translation[column] for column in range(3)) for row in range(3)
    ]
    inverse = [[0.0] * 4 for _ in range(4)]
    for row in range(3):
        for column in range(3):
            inverse[row][column] = rotation_transpose[row][column]
        inverse[row][3] = inverse_translation[row]
    inverse[3][3] = 1.0
    return inverse


T_LIDAR_IMU = matmul44(inverse_se3(T_CAM0_LIDAR), T_CAM0_IMU)
T_BASE_IMU = matmul44(T_BASE_LIDAR, T_LIDAR_IMU)
# Right multiplication: T_world_base = T_world_imu * T_imu_base.
T_IMU_BASE = inverse_se3(T_BASE_IMU)


def quaternion_to_rotation(qx: float, qy: float, qz: float, qw: float) -> List[List[float]]:
    norm_squared = qx * qx + qy * qy + qz * qz + qw * qw
    if norm_squared < 1e-12:
        raise ValueError("pose quaternion has near-zero norm")
    scale = 2.0 / norm_squared
    return [
        [1.0 - scale * (qy * qy + qz * qz), scale * (qx * qy - qz * qw), scale * (qx * qz + qy * qw)],
        [scale * (qx * qy + qz * qw), 1.0 - scale * (qx * qx + qz * qz), scale * (qy * qz - qx * qw)],
        [scale * (qx * qz - qy * qw), scale * (qy * qz + qx * qw), 1.0 - scale * (qx * qx + qy * qy)],
    ]


def rotation_to_quaternion(rotation: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    trace = rotation[0][0] + rotation[1][1] + rotation[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = (
            (rotation[2][1] - rotation[1][2]) / scale,
            (rotation[0][2] - rotation[2][0]) / scale,
            (rotation[1][0] - rotation[0][1]) / scale,
            0.25 * scale,
        )
    elif rotation[0][0] > rotation[1][1] and rotation[0][0] > rotation[2][2]:
        scale = math.sqrt(1.0 + rotation[0][0] - rotation[1][1] - rotation[2][2]) * 2.0
        quaternion = (
            0.25 * scale,
            (rotation[0][1] + rotation[1][0]) / scale,
            (rotation[0][2] + rotation[2][0]) / scale,
            (rotation[2][1] - rotation[1][2]) / scale,
        )
    elif rotation[1][1] > rotation[2][2]:
        scale = math.sqrt(1.0 + rotation[1][1] - rotation[0][0] - rotation[2][2]) * 2.0
        quaternion = (
            (rotation[0][1] + rotation[1][0]) / scale,
            0.25 * scale,
            (rotation[1][2] + rotation[2][1]) / scale,
            (rotation[0][2] - rotation[2][0]) / scale,
        )
    else:
        scale = math.sqrt(1.0 + rotation[2][2] - rotation[0][0] - rotation[1][1]) * 2.0
        quaternion = (
            (rotation[0][2] + rotation[2][0]) / scale,
            (rotation[1][2] + rotation[2][1]) / scale,
            0.25 * scale,
            (rotation[1][0] - rotation[0][1]) / scale,
        )
    norm = math.sqrt(sum(value * value for value in quaternion))
    return (
        quaternion[0] / norm,
        quaternion[1] / norm,
        quaternion[2] / norm,
        quaternion[3] / norm,
    )


def pose_to_transform(values: Sequence[float]) -> Matrix4:
    tx, ty, tz, qx, qy, qz, qw = values
    rotation = quaternion_to_rotation(qx, qy, qz, qw)
    transform = [[0.0] * 4 for _ in range(4)]
    for row in range(3):
        for column in range(3):
            transform[row][column] = rotation[row][column]
        transform[row][3] = (tx, ty, tz)[row]
    transform[3][3] = 1.0
    return transform


def transform_to_pose(transform: Matrix4) -> Tuple[float, float, float, float, float, float, float]:
    rotation = [[transform[row][column] for column in range(3)] for row in range(3)]
    qx, qy, qz, qw = rotation_to_quaternion(rotation)
    return transform[0][3], transform[1][3], transform[2][3], qx, qy, qz, qw


def parse_pose(parts: Sequence[str]) -> Optional[Tuple[float, ...]]:
    if len(parts) < 8:
        return None
    try:
        timestamp = float(parts[0])
        values = tuple(float(value) for value in parts[1:8])
    except ValueError:
        return None
    if timestamp < 1e6 or not all(math.isfinite(value) for value in (timestamp,) + values):
        return None
    return values


def convert(input_path: Path, output_path: Path) -> int:
    converted_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("r", encoding="utf-8") as source, output_path.open("w", encoding="utf-8") as destination:
        for line in source:
            parts = line.rstrip("\n").split()
            pose = parse_pose(parts)
            if pose is None:
                destination.write(line)
                continue
            world_imu = pose_to_transform(pose)
            world_base = matmul44(world_imu, T_IMU_BASE)
            converted_pose = transform_to_pose(world_base)
            fields = [parts[0]] + [f"{value:.18f}" for value in converted_pose] + list(parts[8:])
            destination.write(" ".join(fields) + "\n")
            converted_count += 1
    return converted_count


def maximum_identity_error(transform: Matrix4) -> float:
    return max(abs(transform[row][column] - (1.0 if row == column else 0.0)) for row in range(4) for column in range(4))


def self_check() -> None:
    inverse_error = maximum_identity_error(matmul44(T_BASE_IMU, T_IMU_BASE))
    pose = (1.0, -2.0, 3.0, 0.1, -0.2, 0.3, 0.9)
    transform = pose_to_transform(pose)
    roundtrip = pose_to_transform(transform_to_pose(transform))
    roundtrip_error = max(
        abs(roundtrip[row][column] - transform[row][column]) for row in range(4) for column in range(4)
    )
    if inverse_error > 1e-9 or roundtrip_error > 1e-9:
        raise RuntimeError(f"calibration self-check failed: inverse={inverse_error:g}, roundtrip={roundtrip_error:g}")
    print(f"Oxford IMU/base transform self-check passed (max error {max(inverse_error, roundtrip_error):.3e})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="segmented OpenVINS estimate")
    parser.add_argument("output", nargs="?", type=Path, help="base-frame estimate")
    parser.add_argument("--self-check", action="store_true", help="validate transforms without converting a file")
    arguments = parser.parse_args()

    if arguments.self_check:
        self_check()
        return
    if arguments.input is None or arguments.output is None:
        parser.error("input and output are required unless --self-check is used")
    if not arguments.input.is_file():
        parser.error(f"input file does not exist: {arguments.input}")
    converted_count = convert(arguments.input, arguments.output)
    print(f"Converted {converted_count} pose lines: {arguments.input} -> {arguments.output}")


if __name__ == "__main__":
    main()
