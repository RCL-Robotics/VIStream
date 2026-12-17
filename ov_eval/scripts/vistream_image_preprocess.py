#!/usr/bin/env python3
"""Camera image preprocessing shared by the display tools.

Rebuilds the estimator's model-input image preprocessing (undistort, square-pixel resize
and model resize of makeFF3DPreprocessPlan) from the camera calibration and the estimator
config, so the original camera images can color points on the model pixel grid. Also holds
the binary PLY writer and the file hash used by the display manifests.
"""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np


@dataclass
class ImagePreprocessPlan:
    input_size: Tuple[int, int]
    square_size: Tuple[int, int]
    resized_size: Tuple[int, int]
    output_roi: Tuple[int, int, int, int]
    map_x: np.ndarray
    map_y: np.ndarray
    output_intrinsics: np.ndarray
    image_topic: str


def strip_opencv_yaml_header(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("%YAML"))


def load_yaml(path: Path):
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required to load the camera calibration and estimator config") from error
    return yaml.safe_load(strip_opencv_yaml_header(path.read_text(encoding="utf-8")))


def cpp_round_positive(value: float) -> int:
    return int(math.floor(value + 0.5))


def make_image_preprocess_plan(calibration_path: Path, config_path: Path) -> ImagePreprocessPlan:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV Python bindings are required for original camera colors") from error
    calibration = load_yaml(calibration_path)["cam0"]
    config = load_yaml(config_path)
    intrinsics = np.asarray(calibration["intrinsics"], dtype=np.float64)
    distortion = np.asarray(calibration["distortion_coeffs"], dtype=np.float64)
    input_width, input_height = (int(value) for value in calibration["resolution"])
    distortion_model = str(calibration["distortion_model"])
    target_width = int(config["ff3d_target_size"])
    fov_scale = float(config["init_ff3d_fisheye_fov_scale"])
    camera_matrix = np.asarray(
        [[intrinsics[0], 0.0, intrinsics[2]], [0.0, intrinsics[1], intrinsics[3]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    input_size = (input_width, input_height)
    if distortion_model == "equidistant":
        new_camera_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            camera_matrix,
            distortion.reshape((4, 1)),
            input_size,
            np.eye(3),
            balance=1.0,
            new_size=input_size,
            fov_scale=fov_scale,
        )
    elif distortion_model == "radtan":
        new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, distortion, input_size, 0.0, input_size)
    else:
        raise ValueError("unsupported camera distortion model: {}".format(distortion_model))
    new_camera_matrix = np.asarray(new_camera_matrix, dtype=np.float64)
    new_camera_matrix[0, 2] = input_width / 2.0
    new_camera_matrix[1, 2] = input_height / 2.0
    new_camera_matrix[0, 0] *= 1.05
    new_camera_matrix[1, 1] *= 1.05
    if distortion_model == "equidistant":
        map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
            camera_matrix, distortion.reshape((4, 1)), np.eye(3), new_camera_matrix, input_size, cv2.CV_32FC1
        )
    else:
        map_x, map_y = cv2.initUndistortRectifyMap(
            camera_matrix, distortion, np.eye(3), new_camera_matrix, input_size, cv2.CV_32FC1
        )
    unified_focal = math.sqrt(float(new_camera_matrix[0, 0] * new_camera_matrix[1, 1]))
    square_width = cpp_round_positive(input_width * unified_focal / float(new_camera_matrix[0, 0]))
    square_height = cpp_round_positive(input_height * unified_focal / float(new_camera_matrix[1, 1]))
    resized_height = cpp_round_positive(square_height * (float(target_width) / square_width) / 14.0) * 14
    output_intrinsics = np.asarray(
        [new_camera_matrix[0, 0], new_camera_matrix[1, 1], new_camera_matrix[0, 2], new_camera_matrix[1, 2]],
        dtype=np.float64,
    )
    square_scale = np.asarray([square_width / input_width, square_height / input_height], dtype=np.float64)
    output_intrinsics[[0, 2]] *= square_scale[0]
    output_intrinsics[[1, 3]] *= square_scale[1]
    target_scale = np.asarray([target_width / square_width, resized_height / square_height], dtype=np.float64)
    output_intrinsics[[0, 2]] *= target_scale[0]
    output_intrinsics[[1, 3]] *= target_scale[1]
    return ImagePreprocessPlan(
        input_size=input_size,
        square_size=(square_width, square_height),
        resized_size=(target_width, resized_height),
        output_roi=(0, 0, target_width, resized_height),
        map_x=map_x,
        map_y=map_y,
        output_intrinsics=output_intrinsics,
        image_topic=str(calibration["rostopic"]),
    )


def apply_image_preprocess_plan(plan: ImagePreprocessPlan, image_bgr: np.ndarray) -> np.ndarray:
    import cv2

    if (image_bgr.shape[1], image_bgr.shape[0]) != plan.input_size:
        raise ValueError("source camera image does not match calibration resolution")
    rectified = cv2.remap(image_bgr, plan.map_x, plan.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    square = cv2.resize(rectified, plan.square_size, interpolation=cv2.INTER_LINEAR)
    resized = cv2.resize(square, plan.resized_size, interpolation=cv2.INTER_AREA)
    output_x, output_y, output_width, output_height = plan.output_roi
    return resized[output_y : output_y + output_height, output_x : output_x + output_width].copy()


def load_original_camera_colors(
    source_bag: Path,
    plan: ImagePreprocessPlan,
    clouds: Sequence[object],
) -> Tuple[np.ndarray, Dict[str, object]]:
    """RGB of the camera image at each sample's model pixels (rows ``pixel_rows``, columns ``pixel_columns``).

    Each sample has ``timestamp``, ``pixel_rows`` and ``pixel_columns``; the image with the same stamp is
    read from ``source_bag``, preprocessed with ``plan`` and sampled. Returns the stacked colors and metadata."""
    try:
        import cv2
        import rosbag
        from cv_bridge import CvBridge
    except ImportError as error:
        raise RuntimeError("ROS image and OpenCV bindings are required for original camera colors") from error
    desired = {int(round(cloud.timestamp * 1e6)): cloud for cloud in clouds}
    colors_by_timestamp: Dict[int, np.ndarray] = {}
    encodings = set()
    bridge = CvBridge()
    with rosbag.Bag(str(source_bag), "r") as bag:
        for _, message, _ in bag.read_messages(topics=[plan.image_topic]):
            key = int(round(message.header.stamp.to_sec() * 1e6))
            if key not in desired or key in colors_by_timestamp:
                continue
            if getattr(message, "_type", "") == "sensor_msgs/CompressedImage":
                image_bgr = bridge.compressed_imgmsg_to_cv2(message, desired_encoding="bgr8")
                encodings.add(str(message.format))
            else:
                image_bgr = bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
                encodings.add(str(message.encoding))
            processed_bgr = apply_image_preprocess_plan(plan, image_bgr)
            cloud = desired[key]
            if processed_bgr.shape[:2] != (plan.output_roi[3], plan.output_roi[2]):
                raise ValueError("reconstructed camera preprocessing has the wrong output grid")
            colors_by_timestamp[key] = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)[
                cloud.pixel_rows, cloud.pixel_columns
            ]
            if len(colors_by_timestamp) == len(desired):
                break
    missing = sorted(set(desired) - set(colors_by_timestamp))
    if missing:
        raise ValueError("source bag is missing {} synchronized camera image(s)".format(len(missing)))
    colors = np.concatenate([colors_by_timestamp[int(round(cloud.timestamp * 1e6))] for cloud in clouds])
    metadata = {
        "source": "synchronized original camera image",
        "image_topic": plan.image_topic,
        "source_encodings": sorted(encodings),
        "preprocessed_grid": [plan.output_roi[2], plan.output_roi[3]],
        "preprocessed_intrinsics": plan.output_intrinsics.tolist(),
    }
    return colors.astype(np.uint8, copy=False), metadata


def write_binary_ply(path: Path, points: np.ndarray, colors: np.ndarray, times: np.ndarray, comments: Sequence[str]) -> None:
    vertices = np.empty(
        (len(points),),
        dtype=np.dtype(
            [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("time_s", "<f4")]
        ),
    )
    vertices["x"] = points[:, 0]
    vertices["y"] = points[:, 1]
    vertices["z"] = points[:, 2]
    vertices["red"] = colors[:, 0]
    vertices["green"] = colors[:, 1]
    vertices["blue"] = colors[:, 2]
    vertices["time_s"] = times
    header_lines = ["ply", "format binary_little_endian 1.0"]
    header_lines.extend("comment {}".format(comment) for comment in comments)
    header_lines.extend(
        [
            "element vertex {}".format(len(vertices)),
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "property float time_s",
            "end_header",
            "",
        ]
    )
    with path.open("wb") as stream:
        stream.write("\n".join(header_lines).encode("ascii"))
        vertices.tofile(stream)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
