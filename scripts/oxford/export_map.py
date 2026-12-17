#!/usr/bin/env python3
"""Export the VIStream map of an Oxford Spires run as the paper evaluates it.

The map is built from the run's Depth (run.vistream.h5) with the rules of the paper's reconstruction tables:

1. Every Depth frame is back-projected with its camera pose and its per-frame Depth scale (scale mode "depth" of
   ov_eval/scripts/evaluate_vistream_reconstruction.py; --scale-mode per-frame gives the ablation without per-frame
   Depth scales). Points with camera depth beyond 40 m are dropped.
2. If more than 20 M points remain, each point is kept with probability 20 M / count (seed 20260930).
3. Sky is removed with the colour filter of HorizonStream's point export (horizonstream/io/save_points.py,
   _sky_color_filter, default parameters). Each point takes the colour of the white-balanced cam0 image of its
   frame (raw/images.zip of the release): the image is rectified to the pinhole camera of the paper's runs, halved
   in size, and sampled where the point's model-pixel ray meets it. Points of a frame without an image within 10 ms
   keep no colour and are kept.
4. The map is moved into the frame of the session's ground-truth trajectory with the SE(3) Umeyama alignment of the
   run's tracking estimate to the ground truth (poses paired by nearest time within 20 ms).

Output: OUTPUT.npy (N x 3 float64 points in the ground-truth trajectory frame) and OUTPUT.json (counts, alignment).
Evaluate it with scripts/oxford/evaluate_map.py.

Example:
    scripts/oxford/export_map.py --run "$RUN_DIR/run.vistream.h5" --estimate "$RUN_DIR/evaluation/tracking.tum" \\
        --ground-truth "$SESSION/processed/trajectory/gt-tum.txt" --images-zip "$SESSION/raw/images.zip" \\
        --calibration "$OXFORD_SPIRES/calibration/cam0.yaml" --output maps/keble-college-02
Bodleian Library 02 (May 2024) uses calibration/calibration-sequences-2024-06-29/cam0.yaml of the release, the other
sessions calibration/cam0.yaml.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import zipfile
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ov_eval" / "scripts"))
import evaluate_vistream_reconstruction as reconstruction  # noqa: E402

CAMERA_SIZE = (1440, 1080)
COLOUR_SIZE = (720, 540)
FRAME_MATCH_S = 0.01
ALIGNMENT_MAX_DT_S = 0.02
# Rectified pinhole camera of the colour images of the paper's runs, per cam0 calibration file of the release (SHA-256):
# cv2.fisheye.estimateNewCameraMatrixForUndistortRectify with balance 0 and fov_scale 1 under OpenCV 4.2. Later OpenCV
# versions return a slightly different matrix; with these values the rectified images are identical to the paper's.
RECTIFIED_CAMERA = {
    "2e9c3dbb83617ed3816a28d99d976b397652f3c730bce89dc50d7cf153c6fd6e": [  # calibration/cam0.yaml
        [532.4084034312385, 0.0, 701.3365232014635], [0.0, 532.6719114558147, 571.8101214512982], [0.0, 0.0, 1.0]],
    "19f5fa720cb8e44a1a472cd4963db46bf871095ca7f018af0d4ffc908cbc94ce": [  # calibration-sequences-2024-06-29/cam0.yaml
        [532.541738801959, 0.0, 701.5506633869899], [0.0, 531.6085268087609, 570.7466162122327], [0.0, 0.0, 1.0]],
}


def read_tum_positions(path):
    rows = np.array([line.split() for line in open(path) if line.strip() and not line.startswith("#")], dtype=np.float64)
    return rows[:, 0], rows[:, 1:4]


def align_se3(estimate_path, ground_truth_path):
    """Rotation R and translation t with ground truth ~ R estimate + t, and the alignment record."""
    estimate_times, estimate_positions = read_tum_positions(estimate_path)
    gt_times, gt_positions = read_tum_positions(ground_truth_path)
    nearest = np.clip(np.searchsorted(gt_times, estimate_times), 1, len(gt_times) - 1)
    earlier = np.abs(gt_times[nearest - 1] - estimate_times) < np.abs(gt_times[nearest] - estimate_times)
    nearest = np.where(earlier, nearest - 1, nearest)
    paired = np.abs(gt_times[nearest] - estimate_times) < ALIGNMENT_MAX_DT_S
    source, target = estimate_positions[paired], gt_positions[nearest[paired]]
    source_mean, target_mean = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((target - target_mean).T @ (source - source_mean))
    signs = np.eye(3)
    signs[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ signs @ vt
    translation = target_mean - rotation @ source_mean
    rmse = float(np.sqrt(np.mean(np.sum((source @ rotation.T + translation - target) ** 2, axis=1))))
    return rotation, translation, {"pairs": int(paired.sum()), "ate_rmse_m": rmse,
                                   "R": rotation.tolist(), "t": translation.tolist()}


def load_calibration(path):
    """cam0 matrix, equidistant distortion and the rectified camera of the paper's colour images."""
    import yaml
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    calibration = yaml.safe_load(raw.decode())
    camera = np.array(calibration["camera_matrix"]["data"], float).reshape(3, 3)
    distortion = np.array(calibration["distortion_coefficients"]["data"], float).reshape(4, 1)
    if calibration["distortion_model"] != "equidistant":
        raise ValueError("expected the equidistant cam0 calibration of Oxford Spires")
    if digest in RECTIFIED_CAMERA:
        rectified = np.array(RECTIFIED_CAMERA[digest], float)
    else:
        print("warning: unknown calibration file; the rectified camera is recomputed with this OpenCV", file=sys.stderr)
        rectified = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            camera, distortion, CAMERA_SIZE, np.eye(3), balance=0.0, new_size=CAMERA_SIZE, fov_scale=1.0)
    maps = cv2.fisheye.initUndistortRectifyMap(camera, distortion, np.eye(3), rectified, CAMERA_SIZE, cv2.CV_32FC1)
    return rectified, maps, digest


class ColourImages:
    """White-balanced cam0 images of images.zip, rectified and halved like the paper's colour images."""

    def __init__(self, images_zip, calibration):
        self.archive = zipfile.ZipFile(str(images_zip))
        rectified, self.maps, self.calibration_sha256 = load_calibration(calibration)
        self.camera = rectified / 2.0
        self.camera[2, 2] = 1.0
        names = sorted(name for name in self.archive.namelist() if name.startswith("cam0/") and name.endswith(".jpg"))
        self.names = names
        self.times = np.array([float(name[len("cam0/"):-len(".jpg")]) for name in names])

    def image(self, time):
        """RGB image (540 x 720) of the frame within FRAME_MATCH_S of time, or None."""
        index = int(np.argmin(np.abs(self.times - time)))
        if abs(self.times[index] - time) > FRAME_MATCH_S:
            return None
        data = np.frombuffer(self.archive.read(self.names[index]), np.uint8)
        rectified = cv2.remap(cv2.imdecode(data, cv2.IMREAD_COLOR), self.maps[0], self.maps[1],
                              interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        rgb = Image.fromarray(cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB))
        return np.asarray(rgb.resize(COLOUR_SIZE, Image.BILINEAR))

    def colours(self, image, model_camera, u, v):
        """Colour where the rays of model pixels (u, v) meet the rectified image."""
        rays = np.linalg.inv(model_camera) @ np.stack([u, v, np.ones_like(u)]).astype(float)
        x = self.camera[0, 0] * rays[0] / rays[2] + self.camera[0, 2]
        y = self.camera[1, 1] * rays[1] / rays[2] + self.camera[1, 2]
        width, height = COLOUR_SIZE
        return image[np.clip(np.round(y).astype(int), 0, height - 1), np.clip(np.round(x).astype(int), 0, width - 1)]


def load_sky_filter(horizonstream):
    path = Path(horizonstream) / "horizonstream" / "io" / "save_points.py"
    spec = importlib.util.spec_from_file_location("horizonstream_save_points", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._sky_color_filter


def kept_pixels(depth, confidence, scale, config):
    """Pixels of the points of reconstruction.backproject_depth_frame (pixel stride 1), in its order."""
    height, width = depth.shape
    rows, cols = np.mgrid[0:height, 0:width]
    valid = np.isfinite(depth) & (depth > config.depth_min_model)
    if confidence is not None:
        valid &= np.isfinite(confidence)
    u, v, z = cols[valid], rows[valid], depth[valid]
    keep = scale * z < config.depth_max_m
    return u[keep], v[keep]


def export(arguments):
    rotation, translation, alignment = align_se3(arguments.estimate, arguments.ground_truth)
    images = ColourImages(arguments.images_zip, arguments.calibration)
    sky_filter = load_sky_filter(arguments.horizonstream)
    config = reconstruction.MaterializationConfig(depth_max_m=arguments.depth_max_m)
    with h5py.File(str(arguments.run), "r") as run:
        rec, tracking = run["reconstruction"], run["tracking"]
        depth = rec["depth_model"]
        count = depth.shape[0]
        times = np.asarray(rec["timestamp_camera"], float)
        intrinsics = np.asarray(rec["intrinsics"], float)
        poses = np.asarray(rec["T_G_C"], float)
        accepted = np.asarray(rec["accepted"], bool) if "accepted" in rec else np.ones(count, bool)
        confidence = rec.get("confidence")
        pose_scales = reconstruction.select_model_to_metric_scales(
            times, np.asarray(tracking["timestamp_camera"]), np.asarray(tracking["model_to_metric"]),
            np.asarray(tracking["model_to_metric_valid"]), "per-frame")
        if arguments.scale_mode == "depth":
            scales = reconstruction.select_depth_scales(
                times, pose_scales, np.asarray(rec["pose_depth_scale"]), np.asarray(rec["pose_depth_scale_valid"]))
        else:
            scales = pose_scales
        frames = np.flatnonzero(accepted)

        def frame_data(index):
            z = np.asarray(depth[index], float)
            c = None if confidence is None else np.asarray(confidence[index], float)
            return z, c

        total = 0
        for index in frames:
            z, c = frame_data(index)
            total += len(kept_pixels(z, c, float(scales[index]), config)[0])
        probability = min(1.0, arguments.max_points / max(total, 1))
        random = np.random.default_rng(arguments.seed)
        point_parts, colour_parts, frames_without_image = [], [], 0
        for index in frames:
            z, c = frame_data(index)
            points = reconstruction.backproject_depth_frame(z, intrinsics[index], poses[index], float(scales[index]),
                                                            confidence=c, config=config)
            u, v = kept_pixels(z, c, float(scales[index]), config)
            if len(u) != len(points):
                raise RuntimeError("pixel order differs from the back-projection in frame {}".format(index))
            if probability < 1.0:
                sample = random.random(len(points)) < probability
                points, u, v = points[sample], u[sample], v[sample]
            image = images.image(times[index]) if len(points) else None
            if len(points) and image is None:
                frames_without_image += 1
                colour = np.full((len(points), 3), -1, np.int16)
            elif len(points):
                colour = images.colours(image, intrinsics[index], u, v).astype(np.int16)
            else:
                colour = np.zeros((0, 3), np.int16)
            point_parts.append(points @ rotation.T + translation)
            colour_parts.append(colour)
    points = np.concatenate(point_parts)
    colours = np.concatenate(colour_parts)
    coloured = colours[:, 0] >= 0
    # The filter is applied to point indices so that its keep mask can be read back.
    kept_indices, _ = sky_filter(np.arange(coloured.sum())[:, None].repeat(3, 1),
                                 colors=colours[coloured].astype(np.uint8), enabled=True)
    keep_coloured = np.zeros(coloured.sum(), bool)
    keep_coloured[kept_indices[:, 0].astype(int)] = True
    keep = np.ones(len(points), bool)
    keep[coloured] = keep_coloured
    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(output) + ".npy", points[keep])
    record = {
        "run": str(arguments.run), "scale_mode": arguments.scale_mode, "depth_max_m": arguments.depth_max_m,
        "max_points": arguments.max_points, "seed": arguments.seed, "frames": int(count),
        "frames_used": int(len(frames)), "points_within_depth_max": int(total), "keep_probability": probability,
        "points_sampled": int(len(points)), "points_coloured": int(coloured.sum()),
        "points_removed_as_sky": int(coloured.sum() - keep_coloured.sum()), "points": int(keep.sum()),
        "frames_without_image": frames_without_image, "calibration_sha256": images.calibration_sha256,
        "alignment_to_ground_truth": alignment,
    }
    Path(str(output) + ".json").write_text(json.dumps(record, indent=1))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run.vistream.h5")
    parser.add_argument("--estimate", type=Path, required=True, help="tracking estimate, <run>/evaluation/tracking.tum")
    parser.add_argument("--ground-truth", type=Path, required=True, help="<session>/processed/trajectory/gt-tum.txt")
    parser.add_argument("--images-zip", type=Path, required=True, help="<session>/raw/images.zip")
    parser.add_argument("--calibration", type=Path, required=True, help="cam0 calibration file of the release")
    parser.add_argument("--horizonstream", type=Path, default=os.environ.get("HORIZONSTREAM_SOURCE_PATH"),
                        help="HorizonStream source tree (default: $HORIZONSTREAM_SOURCE_PATH)")
    parser.add_argument("--output", required=True, help="output prefix; writes OUTPUT.npy and OUTPUT.json")
    parser.add_argument("--scale-mode", choices=("depth", "per-frame"), default="depth")
    parser.add_argument("--depth-max-m", type=float, default=40.0)
    parser.add_argument("--max-points", type=int, default=20_000_000)
    parser.add_argument("--seed", type=int, default=20260930)
    arguments = parser.parse_args()
    if arguments.horizonstream is None:
        parser.error("--horizonstream or HORIZONSTREAM_SOURCE_PATH is required")
    print(json.dumps(export(arguments)), flush=True)


if __name__ == "__main__":
    main()
