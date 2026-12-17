#!/usr/bin/env python3
"""Score an Oxford Spires map against the terrestrial laser scan, as in the paper's reconstruction tables.

The steps follow the reconstruction benchmark of the Oxford Spires dataset (oxford_spires_dataset,
scripts/reconstruction_benchmark), with the ground truth of the session cropped to 15 m around its trajectory for
completeness:

1. The map (scripts/oxford/export_map.py, ground-truth trajectory frame) is moved into the frame of the site's ground-truth
   cloud with the session's transform in scripts/oxford/sites.json, cropped to the bounding box of the ground-truth cloud
   and downsampled on a 1 cm voxel grid (Open3D).
2. Points in space the scanner did not observe are removed with removeUnknownPoints and the site's OctoMap gt_cloud.bt.
3. Up to 2 M map points and then up to 2 M ground-truth points are drawn at random (numpy default_rng(20260930), in that
   order). Ground-truth points are drawn from those within 15 m horizontally of the session's ground-truth trajectory.
4. Nearest-neighbour distances: exact below 1.2 m, beyond it to the nearest centroid of a 5 cm voxel grid. Accuracy and
   precision use map points against the whole ground-truth cloud; completeness and recall use the cropped ground truth
   against the map. F1 is reported at 0.03, 0.05, 0.1, 0.2, 0.5 and 1 m.

Requires numpy, scipy, Open3D and oxspires_tools of the Oxford Spires dataset tools (for removeUnknownPoints).

Example:
    scripts/oxford/evaluate_map.py --map maps/keble-college-02.npy --session 2024-03-12-keble-college-02 \\
        --gt-cloud gt/keble-college/gt_cloud_merged.pcd --gt-octomap gt/keble-college/gt_cloud.bt \\
        --ground-truth "$SESSION/processed/trajectory/gt-tum.txt" --output maps/keble-college-02.metrics.json
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

SITES_FILE = Path(__file__).resolve().with_name("sites.json")
VOXEL_M = 0.01
SAMPLE_POINTS = 2_000_000
SAMPLE_SEED = 20260930
EXACT_BOUND_M = 1.2
COARSE_VOXEL_M = 0.05
CROP_RADIUS_M = 15.0
THRESHOLDS_M = (0.03, 0.05, 0.1, 0.2, 0.5, 1.0)
CHUNK = 20_000_000


def session_transform(session):
    """4x4 transform from the session's ground-truth trajectory frame to its site's ground-truth cloud frame."""
    sites = json.loads(SITES_FILE.read_text())["sites"]
    for site, entry in sites.items():
        if session in entry["sessions"]:
            return site, np.asarray(entry["T_cloud_trajectory"], float)
    raise SystemExit("session {} is not in {}".format(session, SITES_FILE))


def coarse_tree(points):
    """KD-tree of the centroids of the COARSE_VOXEL_M voxels of points (voxel keys packed into one integer)."""
    low = np.floor(points.min(0) / COARSE_VOXEL_M).astype(np.int64)
    high = np.floor(points.max(0) / COARSE_VOXEL_M).astype(np.int64)
    bits = [int(span).bit_length() for span in (high - low)]
    keys = np.empty(len(points), np.int64)
    if sum(bits) > 62:
        raise ValueError("cloud too large for packed voxel keys")
    for start in range(0, len(points), CHUNK):
        voxel = np.floor(points[start:start + CHUNK] / COARSE_VOXEL_M).astype(np.int64) - low
        keys[start:start + CHUNK] = (voxel[:, 0] << (bits[1] + bits[2])) | (voxel[:, 1] << bits[2]) | voxel[:, 2]
    unique, inverse = np.unique(keys, return_inverse=True)
    del keys
    inverse = inverse.reshape(-1)
    centroids = np.empty((len(unique), 3))
    for axis in range(3):
        centroids[:, axis] = np.bincount(inverse, weights=points[:, axis], minlength=len(unique))
    centroids /= np.bincount(inverse, minlength=len(unique))[:, None]
    return KDTree(centroids)


def nearest_distances(query, tree, coarse, workers):
    distances = tree.query(query, distance_upper_bound=EXACT_BOUND_M, workers=workers)[0]
    far = ~np.isfinite(distances)
    if far.any():
        distances[far] = coarse.query(query[far], workers=workers)[0]
    return distances


def crop_to_trajectory(gt, trajectory_path, transform, workers):
    """Indices of ground-truth points within CROP_RADIUS_M horizontally of the trajectory (in the cloud frame)."""
    rows = np.loadtxt(trajectory_path, comments="#", ndmin=2)
    positions = rows[:, 1:4] @ transform[:3, :3].T + transform[:3, 3]
    tree = KDTree(positions[:, :2])
    keep = np.empty(len(gt), bool)
    for start in range(0, len(gt), CHUNK):
        xy = np.ascontiguousarray(gt[start:start + CHUNK, :2])
        keep[start:start + CHUNK] = tree.query(xy, distance_upper_bound=CROP_RADIUS_M + 1.0, workers=workers)[0] <= CROP_RADIUS_M
    return np.flatnonzero(keep)


def metrics(accuracy_distances, completeness_distances):
    result = {"accuracy_m": float(np.mean(accuracy_distances)), "completeness_m": float(np.mean(completeness_distances)),
              "thresholds": []}
    for threshold in THRESHOLDS_M:
        precision = float(np.sum(accuracy_distances < threshold) / len(accuracy_distances))
        recall = float(np.sum(completeness_distances < threshold) / len(completeness_distances))
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        result["thresholds"].append({"threshold_m": threshold, "precision": precision, "recall": recall, "f1": f1})
    return result


def prepare_map(map_path, transform, gt_low, gt_high, octomap):
    """Map points in the cloud frame, cropped to the ground-truth box, 1 cm voxels, unobserved space removed."""
    import open3d as o3d
    from oxspires_tools.cpp import removeUnknownPoints

    points = np.load(map_path).astype(np.float64)
    points = points[np.isfinite(points).all(1)]
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points @ transform[:3, :3].T + transform[:3, 3]))
    counts = {"map_points": len(cloud.points)}
    cloud = cloud.crop(o3d.geometry.AxisAlignedBoundingBox(gt_low, gt_high))
    counts["in_ground_truth_box"] = len(cloud.points)
    cloud = cloud.voxel_down_sample(VOXEL_M)
    counts["after_voxel_grid"] = len(cloud.points)
    with tempfile.TemporaryDirectory() as directory:
        downsampled, filtered = Path(directory) / "downsampled.pcd", Path(directory) / "filtered.pcd"
        o3d.io.write_point_cloud(str(downsampled), cloud)
        removeUnknownPoints(str(downsampled), str(octomap), str(filtered))
        points = np.asarray(o3d.io.read_point_cloud(str(filtered)).points)
    counts["after_unknown_space_removal"] = len(points)
    return points, counts


def evaluate(arguments):
    import open3d as o3d

    started = time.time()
    site, transform = session_transform(arguments.session)
    gt = np.asarray(o3d.io.read_point_cloud(str(arguments.gt_cloud)).points)
    if len(gt) == 0:
        raise SystemExit("no points read from {}".format(arguments.gt_cloud))
    estimate, counts = prepare_map(arguments.map, transform, gt.min(0), gt.max(0), arguments.gt_octomap)
    crop = crop_to_trajectory(gt, arguments.ground_truth, transform, arguments.workers)
    random = np.random.default_rng(SAMPLE_SEED)
    estimate_sample = estimate if len(estimate) <= SAMPLE_POINTS else \
        estimate[random.choice(len(estimate), SAMPLE_POINTS, replace=False)]
    gt_sample = gt[crop] if len(crop) <= SAMPLE_POINTS else gt[crop[random.choice(len(crop), SAMPLE_POINTS, replace=False)]]
    accuracy_distances = nearest_distances(estimate_sample, KDTree(gt), coarse_tree(gt), arguments.workers)
    completeness_distances = nearest_distances(gt_sample, KDTree(estimate), coarse_tree(estimate), arguments.workers)
    result = {
        "session": arguments.session, "site": site, "map": str(arguments.map), "gt_cloud": str(arguments.gt_cloud),
        "gt_octomap": str(arguments.gt_octomap), "gt_points": int(len(gt)), "gt_points_within_15m": int(len(crop)),
        **counts, "metrics": metrics(accuracy_distances, completeness_distances),
        "seconds": round(time.time() - started, 1),
    }
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(result, indent=1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path, required=True, help="map of scripts/oxford/export_map.py (.npy)")
    parser.add_argument("--session", required=True, help="session name, e.g. 2024-03-12-keble-college-02")
    parser.add_argument("--gt-cloud", type=Path, required=True, help="gt_cloud_merged.pcd of the session's site")
    parser.add_argument("--gt-octomap", type=Path, required=True, help="gt_cloud.bt of the session's site")
    parser.add_argument("--ground-truth", type=Path, required=True, help="<session>/processed/trajectory/gt-tum.txt")
    parser.add_argument("--output", type=Path, help="JSON result")
    parser.add_argument("--workers", type=int, default=-1, help="threads of the nearest-neighbour queries (-1: all)")
    arguments = parser.parse_args()
    result = evaluate(arguments)
    summary = {"accuracy_m": result["metrics"]["accuracy_m"], "completeness_m": result["metrics"]["completeness_m"]}
    summary.update({"f1@{:g}".format(entry["threshold_m"]): entry["f1"] for entry in result["metrics"]["thresholds"]})
    print(json.dumps({"session": result["session"], **{k: round(v, 4) for k, v in summary.items()}}), flush=True)


if __name__ == "__main__":
    main()
