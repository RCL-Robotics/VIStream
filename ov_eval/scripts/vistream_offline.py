#!/usr/bin/env python3
"""Offline refinement of a finished run's map: loop closure, one scale per Depth frame, multi-view fusion.

The run gives a metric map in real time: the Depth frames placed with the odometry poses, each with the estimator's
Depth scale. A place seen twice then appears twice, offset by the drift between the visits, and overlapping frames
disagree by a few centimetres. This module refines that result after the run, without ground truth and without
running the estimator again. Every step starts from what the run estimated and stays tied to it, and uses what the
run could not: revisits, and all pairs of overlapping frames at once. It works on a saved full-resolution export
(export_vistream_fullres_cloud.py or rescale_vistream_fullres.py):

1. loops     Poses. Revisit candidates from the poses (an older frame near the new one, looking the same way) and,
             when per-frame place-recognition descriptors are given, from appearance (the most similar older frames,
             wherever the drifted poses put them). A candidate is verified with SIFT matches and PnP RANSAC against
             one frame's Depth: the older frame's, else the newer frame's, and where the matched structure is far
             away or masked, the same two again with all Depth out to a far limit. Far Depth has a relative error of
             some 10 %, which scales the measured translation between the two cameras, so such an edge is trusted
             less along its own baseline. A pose graph over all Depth frames (GTSAM) then keeps the odometry's
             motion between consecutive frames and its gravity direction (roll and pitch are observable in
             visual-inertial odometry, so only yaw and position may move freely) and adds the loops as robust
             edges. A loop enters the graph only when other loops of the same revisit agree with it (LoopSupport),
             so a lone wrong match cannot bend the map. Loop edges that disagree with the solution are dropped and
             the graph is solved again; a dropped loop that agrees with a later solution comes back.
2. scale     One scale correction per Depth frame from the agreement of overlapping frames, with the poses of
             step 1 held fixed (vistream_depth_agreement.py): pixels of one frame are compared with the surface
             another frame saw at the same place, over temporal neighbours and revisits. Each correction is pulled
             towards the frame's input scale, and their mean over all frames is held at 1, so the frames' common
             level stays the estimator's.
3. fusion    One surface per place (vistream_depth_agreement.py): every pixel's point moves along its ray to the
             weighted mean of what the overlapping frames saw there, within a gate of its own depth. Pixels that no
             other frame supports, and pixels at depth edges, are dropped.

The result is a new export directory: every frame's points moved rigidly with its camera and scaled about the camera
centre (steps 1 and 2), fused pixels moved along their rays (step 3). Point order is unchanged, so every keep mask
of the source applies; offline/keep.npy is the source mask without the pixels fusion dropped. offline/ also holds
corrections.npz (old and new pose and the scale correction of every frame), loops.csv and summary.json.

Commands:
  run         --export E --rgb-grid G [--keep K] --output-dir D   all steps; --set scale=false or fusion=false
              [--descriptors F | --salad-backbone B --salad-weights S]   turns a step off, --set KEY=JSON sets any
              [--cameras C]                                              parameter; C: camera record to move too
  describe    --rgb-grid G --output F --salad-backbone B --salad-weights S
              SALAD (DINOv2) descriptor of every frame; any other unit descriptor per frame serves --descriptors too
  trajectory  --corrections C --input in.tum --output out.tum      moves a TUM trajectory with the same corrections
  cameras     --corrections C --input in.json --output out.json    moves the display flow's camera record

Needs OpenCV with SIFT, GTSAM and, for steps 2 and 3 and the SALAD descriptors, PyTorch (a GPU is used when there is
one); the optional LightGlue matcher needs the lightglue package.
"""

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
import time

import numpy as np

import vistream_depth_agreement as agreement
from vistream_corrections import TOLERANCE_S

DEFAULTS = dict(
    # loops
    features=2000,              # SIFT features per frame
    min_gap_s=30.0,             # a loop joins frames at least this far apart in time
    gate_distance_m=5.0,        # candidate: camera centres within this distance
    gate_angle_deg=45.0,        # and optical axes within this angle
    candidates=3,               # nearest older frames tried per frame
    ratio=0.75,                 # SIFT ratio test
    max_depth_m=25.0,           # Depth used for PnP
    far_depth_m=0.0,            # second try for a pair: all Depth (no keep mask) out to this range, e.g. 80; 0: off.
                                # Off by default: the far Depth's bias, shared by all loops of a revisit, can make
                                # loop closure worse where the odometry has barely drifted
    far_depth_sigma_rel=0.3,    # relative error of far Depth: the edge is this uncertain along its own baseline
    reprojection_px=2.0,
    min_inliers=40,
    max_correction_m=3.0,       # a loop may move the relative pose by at most this much,
    max_correction_rel=0.01,    # or by this share of the path between its frames when that is more
    max_correction_deg=10.0,
    # agreement between loops (LoopSupport)
    loop_support=2,             # a loop enters the graph once loops of this many other new frames agree with it; 0: at once
    support_window_s=10.0,      # loops that can agree: their old frames within this time, and their new frames too
    support_m=0.5,              # agreement: the cycle of two loops and the odometry between their ends closes within
    support_rel=0.02,           # this, plus this share of the odometry path between their old and their new frames,
    support_baseline_rel=0.05,  # plus this share of the two loops' baselines,
    support_deg=3.0,            # and within this angle
    # appearance retrieval, when per-frame descriptors are given
    appearance_candidates=3,    # most similar older frames tried per frame, beside the pose gate's; 0 disables
    appearance_spread_s=5.0,    # the candidates of one frame are at least this far apart in time
    appearance_min_similarity=0.0,       # cosine similarity of the two descriptors
    appearance_max_correction_rel=0.1,   # a loop found by appearance owes less to the drifted poses: it may move the
    appearance_max_correction_deg=30.0,  # relative pose by this share of the path (or max_correction_m) and this angle
    matcher="sift",             # or "lightglue": SuperPoint keypoints matched by LightGlue (lightglue package, GPU)
    lightglue_keypoints=1024,
    feature_cache=600,          # frames whose local features stay in memory
    # graph
    odometry_sigma_m=0.01,      # per edge, plus odometry_sigma_rel times the edge length
    odometry_sigma_rel=0.02,
    odometry_sigma_deg=0.1,
    gravity_sigma_deg=0.5,      # 0 disables the gravity direction factors
    loop_sigma_m=0.10,          # far Depth adds far_depth_sigma_rel times the baseline, along the baseline
    loop_sigma_deg=1.0,
    prune_m=0.5,                # loop edges with a larger residual after the solve are dropped,
    prune_deg=3.0,
    prune_rounds=3,
    restore_share=0.5,          # and a dropped one comes back below this share of those limits
    # scale: one correction per Depth frame from the agreement of overlapping frames (vistream_depth_agreement.py)
    scale=True,
    scale_prior_sigma=0.03,     # pull of each frame's log scale correction towards 0; their mean is held at 0
    scale_pixel_stride=2,       # the frames are compared on every second pixel,
    scale_samples=3000,         # with this many pixels of each frame looked up in its partners
    scale_confidence_percentile=25.0,   # pixels below this confidence percentile of their frame are not used,
    scale_max_depth_m=5.0,      # nor pixels beyond this depth,
    scale_edge_rel=0.04,        # nor pixels at a depth jump larger than this share of the depth
    scale_gaps=(1, 2, 3, 5, 8, 13, 21, 34, 55, 89),   # partners: frames this many Depth frames apart,
    scale_min_overlap=0.25,     # when each sees this share of the other's samples;
    scale_revisit_gap_s=20.0,   # and revisits, frames at least this much later
    scale_revisit_overlap=0.3,  # with this overlap:
    scale_revisits=6,           # per frame the best-overlapping ones,
    scale_revisit_spacing=10,   # at least this many Depth frames apart from each other
    scale_iterations=8,
    scale_gate_m=(0.25, 0.15, 0.10),    # a pixel meets the same surface when the depths differ by less than this
    scale_gate_rel=0.05,        # (tightened over the iterations), or this share of the depth when that is more
    scale_sigma_m=0.01,         # sigma of a point-to-plane residual, or
    scale_sigma_rel=0.02,       # this share of the depth when that is more
    scale_huber=1.5,            # in sigma
    scale_effective_residuals=200,      # a pair's residuals count as at most this many independent ones
    scale_damping=1e-3,
    # fusion: every pixel on the weighted mean of the overlapping frames' observations (vistream_depth_agreement.py)
    fusion=True,
    fusion_passes=1,            # averaging rounds; each pulls the copies of a surface closer together
    fusion_gate_m=0.06,         # another frame sees the same surface when its depth along the pixel's ray differs by
    fusion_gate_rel=0.04,       # less than this, or this share of the pixel's depth when that is more,
    fusion_normal_cos=0.5,      # and the two normals agree to this cosine
    fusion_min_views=2,         # a pixel stays when this many other frames see its surface
    fusion_max_depth_m=6.0,     # pixels beyond this depth are left as they are; 0: no limit
    fusion_edge_rel=0.04,       # a depth jump larger than this share of the depth is an edge; its pixels are dropped
    fusion_normal_step=2,       # normals and edges compare pixels this many pixels apart
    fusion_gaps=(1, 2, 3, 5, 8, 13, 21, 34, 55),   # partners: frames this many Depth frames apart,
    fusion_min_overlap=0.2,     # when each sees this share of the other's samples;
    fusion_revisit_gap_s=20.0,  # and revisits, frames at least this much later
    fusion_revisit_overlap=0.3,
    fusion_revisits=8,          # per frame the best-overlapping ones,
    fusion_revisit_spacing=10,  # at least this many Depth frames apart from each other
    fusion_overlap_stride=2,    # pixel stride of the images that measure overlap
    fusion_partner_chunk=16,    # frames compared with one frame at a time (memory)
    seed=20261118,
)
EZ = np.array([0.0, 0.0, 1.0])


# ---- export ----------------------------------------------------------------------------------------------------
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


class Export:
    """A full-resolution export: frames in time order with their points in the camera frame."""

    def __init__(self, directory, keep=None):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest.get("schema_name") != "vistream.fullres-pointcloud":
            raise ValueError("expected full-resolution point-cloud manifest")
        self.frames = json.loads((self.directory / self.manifest["frames"]["path"]).read_text())
        arrays = self.manifest["arrays"]
        self.xyz = np.load(self.directory / arrays["xyz"]["path"], mmap_mode="r", allow_pickle=False)
        self.pixels = np.load(self.directory / arrays["pixel_indices"]["path"], mmap_mode="r", allow_pickle=False)
        self.height, self.width = self.manifest["geometry"]["depth_grid"]
        self.keep = None
        if keep is not None:
            self.keep = np.load(keep, mmap_mode="r", allow_pickle=False)
            if self.keep.shape != (len(self.xyz),) or self.keep.dtype != bool:
                raise ValueError("keep mask does not match the export")
        self.T = np.array([f["T_G_C"] for f in self.frames], dtype=np.float64)
        self.K = np.array([f["intrinsics"] for f in self.frames], dtype=np.float64)
        self.time = np.array([f["timestamp_camera"] for f in self.frames], dtype=np.float64)
        if np.any(np.diff(self.time) <= 0):
            raise ValueError("export frames are not in time order")

    def __len__(self):
        return len(self.frames)

    def camera_points(self, k, max_depth, stride=1, masked=True):
        """Kept points (all of them with masked=False) of frame k in its camera frame, with their pixel indices."""
        frame = self.frames[k]
        rows = slice(frame["start"], frame["start"] + frame["count"])
        pixels = np.asarray(self.pixels[rows]).astype(np.int64)
        ok = np.ones(len(pixels), bool) if self.keep is None or not masked else np.array(self.keep[rows])
        if stride > 1:
            ok &= ((pixels // self.width) % stride == 0) & ((pixels % self.width) % stride == 0)
        points = (np.asarray(self.xyz[rows], dtype=np.float64)[ok] - self.T[k, :3, 3]) @ self.T[k, :3, :3]
        near = (points[:, 2] > 0.1) & (points[:, 2] <= max_depth)
        return points[near], pixels[ok][near]

    def depth_map(self, k, max_depth, masked=True):
        points, pixels = self.camera_points(k, max_depth, masked=masked)
        depth = np.zeros(self.height * self.width)
        depth[pixels] = points[:, 2]
        return depth.reshape(self.height, self.width)


# ---- geometry --------------------------------------------------------------------------------------------------
def rotation_angle_deg(rotation):
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))


def inverse(transform):
    out = np.eye(4)
    out[:3, :3] = transform[:3, :3].T
    out[:3, 3] = -transform[:3, :3].T @ transform[:3, 3]
    return out


def inverse_all(transforms):
    """inverse of each transform of (n, 4, 4)."""
    transforms = np.asarray(transforms, dtype=np.float64).reshape(-1, 4, 4)
    out = np.zeros_like(transforms)
    out[:, :3, :3] = np.swapaxes(transforms[:, :3, :3], 1, 2)
    out[:, :3, 3] = -np.einsum("nji,nj->ni", transforms[:, :3, :3], transforms[:, :3, 3])
    out[:, 3, 3] = 1.0
    return out


def angle_deg_all(rotations):
    """Rotation angle of each rotation of (n, 3, 3), in degrees."""
    return np.degrees(np.arccos(np.clip((np.trace(rotations, axis1=1, axis2=2) - 1) / 2, -1, 1)))


def path_length(T):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1))]


class Growing:
    """Rows appended to one array that doubles when full."""

    def __init__(self, shape=(), dtype=np.float64):
        self.data, self.count = np.zeros((64,) + tuple(shape), dtype), 0

    def append(self, row):
        if self.count == len(self.data):
            self.data = np.concatenate([self.data, np.zeros_like(self.data)])
        self.data[self.count] = row
        self.count += 1

    def __len__(self):
        return self.count

    @property
    def rows(self):
        return self.data[:self.count]


# ---- loops -----------------------------------------------------------------------------------------------------
def sift_features(grid, count):
    import cv2
    sift = cv2.SIFT_create(nfeatures=count)
    features = []
    for image in grid:
        keypoints, descriptors = sift.detectAndCompute(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY), None)
        points = np.array([k.pt for k in keypoints], dtype=np.float64).reshape(-1, 2)
        features.append((points, descriptors if descriptors is not None else np.zeros((0, 128), np.float32)))
    return features


def loop_candidates(T, times, p):
    """(old, new) frame pairs: for every frame the nearest older frames inside the pose gate."""
    from scipy.spatial import cKDTree
    centres, axes = T[:, :3, 3], T[:, :3, 2]
    tree = cKDTree(centres)
    cos_gate = np.cos(np.radians(p["gate_angle_deg"]))
    pairs = []
    for j, near in enumerate(tree.query_ball_point(centres, p["gate_distance_m"])):
        near = np.array([i for i in near if times[j] - times[i] >= p["min_gap_s"] and axes[i] @ axes[j] >= cos_gate],
                        dtype=int)
        if len(near):
            order = np.argsort(np.linalg.norm(centres[near] - centres[j], axis=1))[:p["candidates"]]
            pairs += [(int(i), j) for i in near[order]]
    return pairs


def appearance_candidates(descriptors, times, p):
    """(old, new, similarity): for every frame the older frames with the most similar descriptor, spread in time.

    descriptors holds one unit row per frame. The poses are not used, so a revisit is found however far the odometry
    has drifted, and a place that only looks alike is left to the geometric verification and the graph to refuse."""
    D = np.asarray(descriptors, dtype=np.float32)
    old = np.searchsorted(times, times - p["min_gap_s"], side="right")      # frames [0, old[j]) are old enough for j
    pairs = []
    for start in range(0, len(D), 256):
        stop = min(start + 256, len(D))
        block = D[start:stop] @ D[:old[stop - 1]].T
        for j in range(start, stop):
            similarity = block[j - start, :old[j]]
            for _ in range(p["appearance_candidates"] if old[j] else 0):
                i = int(similarity.argmax())
                if not similarity[i] >= p["appearance_min_similarity"]:
                    break
                pairs.append((i, j, float(similarity[i])))
                similarity[np.abs(times[:old[j]] - times[i]) < p["appearance_spread_s"]] = -np.inf
    return pairs


class FeatureCache:
    """Local features of the frames in use, at most `size` of them in memory (the oldest entry goes first)."""

    def __init__(self, size):
        self.size, self.cache = max(int(size), 2), {}

    def features(self, k):
        if k not in self.cache:
            if len(self.cache) >= self.size:
                self.cache.pop(next(iter(self.cache)))
            self.cache[k] = self.extract(k)
        return self.cache[k]


class SiftMatcher(FeatureCache):
    """Matched pixels of two frames by SIFT and the ratio test."""

    def __init__(self, grid, p):
        import cv2
        super().__init__(p["feature_cache"])
        self.grid, self.p, self.matcher = grid, p, cv2.BFMatcher(cv2.NORM_L2)

    def extract(self, k):
        return sift_features([self.grid[k]], self.p["features"])[0]

    def match(self, i, j):
        return sift_matches(self.features(i), self.features(j), self.matcher, self.p)


class LightGlueMatcher(FeatureCache):
    """Matched pixels of two frames by SuperPoint keypoints and the LightGlue matcher (Lindenberger et al. 2023).

    Needs the lightglue package and its weights; SuperPoint's licence allows research use only."""

    def __init__(self, grid, p, device=None):
        import torch
        from lightglue import LightGlue, SuperPoint
        super().__init__(p["feature_cache"])
        self.torch, self.grid = torch, grid
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor = SuperPoint(max_num_keypoints=p["lightglue_keypoints"]).eval().to(self.device)
        self.matcher = LightGlue(features="superpoint").eval().to(self.device)

    def extract(self, k):
        image = self.torch.from_numpy(np.array(self.grid[k])).permute(2, 0, 1).float() / 255
        with self.torch.no_grad():
            found = self.extractor.extract(image.to(self.device), resize=None)
        return {key: value.cpu() for key, value in found.items()}

    def match(self, i, j):
        a, b = ({key: value.to(self.device) for key, value in self.features(k).items()} for k in (i, j))
        with self.torch.no_grad():
            matches = self.matcher({"image0": a, "image1": b})["matches"][0]
        return (a["keypoints"][0][matches[:, 0]].double().cpu().numpy(),
                b["keypoints"][0][matches[:, 1]].double().cpu().numpy())


def sift_match_indices(desc_i, desc_j, matcher, p):
    """Rows of the two frames' SIFT descriptors that match and pass the ratio test."""
    if len(desc_i) < 2 or len(desc_j) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    matches = [m for m, n in (pair for pair in matcher.knnMatch(desc_i, desc_j, k=2) if len(pair) == 2)
               if m.distance < p["ratio"] * n.distance]
    return (np.array([m.queryIdx for m in matches], dtype=int), np.array([m.trainIdx for m in matches], dtype=int))


def sift_matches(feature_i, feature_j, matcher, p):
    """Pixels in frame i and in frame j of the SIFT matches that pass the ratio test."""
    (points_i, desc_i), (points_j, desc_j) = feature_i, feature_j
    rows_i, rows_j = sift_match_indices(desc_i, desc_j, matcher, p)
    if not len(rows_i):
        return np.zeros((0, 2)), np.zeros((0, 2))
    return points_i[rows_i], points_j[rows_j]


def relative_pose_pnp(uv_a, uv_b, depth_a, K_a, K_b, p):
    """T_b_a from pixels of frame a with Depth and their matches in frame b; also inlier count and median Depth.

    depth_a is frame a's Depth map, or the Depth of each pixel of uv_a (0 where it has none)."""
    import cv2
    if np.ndim(depth_a) == 2:
        height, width = depth_a.shape
        z = depth_a[np.clip(np.rint(uv_a[:, 1]).astype(int), 0, height - 1),
                    np.clip(np.rint(uv_a[:, 0]).astype(int), 0, width - 1)]
    else:
        z = np.asarray(depth_a, dtype=np.float64)
    ok = z > 0
    if ok.sum() < p["min_inliers"]:
        return None
    X = np.c_[(uv_a[ok, 0] - K_a[0, 2]) / K_a[0, 0], (uv_a[ok, 1] - K_a[1, 2]) / K_a[1, 1], np.ones(ok.sum())] * z[ok, None]
    found, rvec, tvec, inliers = cv2.solvePnPRansac(X, uv_b[ok], K_b, None, reprojectionError=p["reprojection_px"],
                                                    iterationsCount=200, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not found or inliers is None or len(inliers) < p["min_inliers"]:
        return None
    inliers = inliers.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(X[inliers], uv_b[ok][inliers], K_b, None, rvec, tvec)
    T_b_a = np.eye(4)
    T_b_a[:3, :3], T_b_a[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    return T_b_a, int(len(inliers)), float(np.median(z[ok][inliers]))


def verify_loop(i, j, export, uv_i, uv_j, depth, p, travelled_m=0.0, appearance=False):
    """Relative pose T_i_j (new camera j in old camera i) from matched pixels and PnP on one frame's Depth, or None.

    depth(k, far) returns frame k's Depth map. The older frame's Depth is tried first, then the newer frame's (a
    feature may lie where only one of the two frames has Depth), then both again with the far Depth. The result may
    differ from the odometry's relative pose by the correction limit; a pair found by appearance has the wider one."""
    if len(uv_i) < p["min_inliers"]:
        return None
    limit_rel, limit_deg = ((p["appearance_max_correction_rel"], p["appearance_max_correction_deg"]) if appearance
                            else (p["max_correction_rel"], p["max_correction_deg"]))
    limit_m = max(p["max_correction_m"], limit_rel * travelled_m)
    for far in ((False, True) if p["far_depth_m"] > 0 else (False,)):
        for source in ("old", "new"):
            if source == "old":
                found = relative_pose_pnp(uv_i, uv_j, depth(i, far), export.K[i], export.K[j], p)
            else:
                found = relative_pose_pnp(uv_j, uv_i, depth(j, far), export.K[j], export.K[i], p)
            if found is None:
                continue
            T_i_j = inverse(found[0]) if source == "old" else found[0]
            change = inverse(inverse(export.T[i]) @ export.T[j]) @ T_i_j
            change_m, change_deg = float(np.linalg.norm(change[:3, 3])), rotation_angle_deg(change[:3, :3])
            if change_m > limit_m or change_deg > limit_deg:
                continue
            return dict(i=i, j=j, T=T_i_j, inliers=found[1], kind="loop", change_m=change_m, change_deg=change_deg,
                        depth_source=source + ("-far" if far else ""), depth_m=found[2],
                        baseline_sigma_rel=p["far_depth_sigma_rel"] if far else 0.0)
    return None


def find_loops(export, grid, p, log=print, descriptors=None):
    """Verified loop edges and the number of candidate pairs. descriptors (one unit row per frame) adds the
    appearance candidates to those of the pose gate; an edge records where its pair came from in `origin`."""
    if p["matcher"] not in ("sift", "lightglue"):
        raise ValueError("matcher must be sift or lightglue")
    gated = set(loop_candidates(export.T, export.time, p))
    similar = {}
    if descriptors is not None and p["appearance_candidates"] > 0:
        similar = {(i, j): value for i, j, value in appearance_candidates(descriptors, export.time, p)}
    pairs = sorted(gated | set(similar), key=lambda pair: pair[::-1])     # by new frame: its old frames lie together
    used = {k for pair in pairs for k in pair}
    log("loops: %d candidate pairs over %d frames%s" % (len(pairs), len(used), "" if descriptors is None else
        " (%d from the pose gate, %d from appearance)" % (len(gated), len(similar))))
    if not pairs:
        return [], 0
    matcher = SiftMatcher(grid, p) if p["matcher"] == "sift" else LightGlueMatcher(grid, p)
    travelled, cache = path_length(export.T), {}

    def depth(k, far):
        if (k, far) not in cache:
            if len(cache) >= 64:
                cache.pop(next(iter(cache)))
            cache[k, far] = (export.depth_map(k, p["far_depth_m"], masked=False) if far
                             else export.depth_map(k, p["max_depth_m"]))
        return cache[k, far]

    loops = []
    for i, j in pairs:
        found = verify_loop(i, j, export, *matcher.match(i, j), depth, p, travelled[j] - travelled[i],
                            appearance=(i, j) in similar)
        if found:
            found.update(origin="both" if (i, j) in gated and (i, j) in similar else
                         "pose" if (i, j) in gated else "appearance", similarity=similar.get((i, j), np.nan))
            loops.append(found)
    loops.sort(key=lambda e: (e["i"], e["j"]))
    log("loops: %d verified (%s)%s" % (len(loops), ", ".join(
        "%d on %s Depth" % (sum(e["depth_source"] == name for e in loops), name)
        for name in ("old", "new", "old-far", "new-far")), "" if descriptors is None else
        "; %d found by appearance alone" % sum(e["origin"] == "appearance" for e in loops)))
    return loops, len(pairs)


# ---- place-recognition descriptors -----------------------------------------------------------------------------
def salad_model(backbone, weights, device=None):
    """SALAD on DINOv2 ViT-B/14 (vistream_place_recognition.py) as a function from pictures (n, H, W, 3) uint8 to unit
    descriptor rows; also the device it runs on. backbone and weights are dinov2_vitb14_pretrain.pth and
    dino_salad.ckpt."""
    import vistream_place_recognition
    return vistream_place_recognition.model(backbone, weights, device)


def describe(rgb_grid, backbone, weights, device=None, batch=8, log=print):
    """SALAD descriptor of every frame of an image grid, unit rows (see salad_model for the files)."""
    rows, device = salad_model(backbone, weights, device)
    grid = np.load(rgb_grid, mmap_mode="r", allow_pickle=False)
    descriptors = np.concatenate([rows(grid[start:start + batch]) for start in range(0, len(grid), batch)])
    log("descriptors: %d frames, %d values each, on %s" % (descriptors.shape + (device,)))
    return descriptors.astype(np.float16)


def load_descriptors(path, frames):
    descriptors = np.load(path, allow_pickle=False).astype(np.float32)
    if descriptors.ndim != 2 or len(descriptors) != frames:
        raise ValueError("descriptors do not match the export's frames")
    return descriptors / np.linalg.norm(descriptors, axis=1, keepdims=True)


# ---- pose graph ------------------------------------------------------------------------------------------------
def baseline_allowance(edge):
    """(unit baseline of a loop edge in its camera j, metres its translation may be off along it).

    PnP on Depth with a relative error scales the measured translation between the two cameras by that error, so
    the edge is wrong along its own baseline in proportion to the baseline's length and nowhere else."""
    t = edge["T"][:3, :3].T @ edge["T"][:3, 3]
    length = np.linalg.norm(t)
    return t / max(length, 1e-9), edge.get("baseline_sigma_rel", 0.0) * length


def loop_baselines(edges):
    """baseline_allowance of each loop edge, and the baseline's length: (n, 3), (n,), (n,)."""
    Z = np.array([edge["T"] for edge in edges], dtype=np.float64).reshape(-1, 4, 4)
    t = np.einsum("nji,nj->ni", Z[:, :3, :3], Z[:, :3, 3])
    length = np.linalg.norm(t, axis=1)
    relative = np.array([edge.get("baseline_sigma_rel", 0.0) for edge in edges], dtype=np.float64)
    return t / np.maximum(length, 1e-9)[:, None], relative * length, length


def loop_errors(T_i, T_j, Z, direction, allowance):
    """How far loop edges Z (n, 4, 4) are from the poses of their frames: the residual (m, deg), and the distance
    left once each edge's Depth error along its baseline (twice its allowance) is taken out (m)."""
    error = inverse_all(Z) @ inverse_all(T_i) @ T_j
    t = error[:, :3, 3]
    along = np.einsum("ni,ni->n", t, direction)
    across = np.linalg.norm(t - along[:, None] * direction, axis=1)
    return (np.linalg.norm(t, axis=1), angle_deg_all(error[:, :3, :3]),
            np.hypot(across, np.maximum(np.abs(along) - 2 * allowance, 0.0)))


def loop_edge_is_off(T, edge, p, share=1.0):
    """A loop edge disagrees with the solution, beyond what its Depth error explains along its baseline (beyond
    share times the pruning limits)."""
    direction, allowance = baseline_allowance(edge)
    _, degrees, distance = loop_errors(T[edge["i"]][None], T[edge["j"]][None], edge["T"][None], direction[None],
                                       np.array([allowance]))
    return bool(distance[0] > share * p["prune_m"] or degrees[0] > share * p["prune_deg"])


class LoopSupport:
    """Which verified loops agree with each other, so that only loops confirmed by others enter the pose graph.

    A revisit gives a loop for many consecutive frames. Two of its loops, a = (i, j) and b = (i', j'), close a cycle
    with the odometry between their old frames and between their new frames,

        E = Z_a^-1 · O(i -> i') · Z_b · O(j' -> j)    (O: odometry motion, Z: measured loop),

    which is the identity when both loops are right, because the odometry is accurate over a few seconds. They agree
    when E is within support_m, plus support_rel of the odometry path between i and i' and between j and j', plus
    support_baseline_rel of the two baselines, and within support_deg; the far-Depth error along a's baseline is
    taken out as the pose graph does. Only loops of different new frames whose old frames and new frames lie within
    support_window_s count. A loop is supported once loops of loop_support other new frames agree with it: a lone
    wrong match, which no neighbour confirms, never enters the graph. This is the temporal consistency check of VINS-Mono and ORB-SLAM
    in the form of a pairwise test (as in pairwise consistency maximization), limited to one revisit, where the
    odometry can be trusted.

    Loops are added in the order of their new frame, as a run finds them; an earlier loop is a in the test."""

    def __init__(self, p):
        self.p, self.edges = p, []
        self.agreeing = []                      # per loop: the other new frames whose loops agree with it
        self.new = Growing((), np.int64)        # new frame of each loop
        self.time, self.path = Growing((2,)), Growing((2,))     # (old, new) frames: camera time, odometry path
        self.pose = Growing((2, 4, 4))          # (old, new) frames: odometry pose
        self.Z, self.direction = Growing((4, 4)), Growing((3,))
        self.allowance, self.baseline = Growing(), Growing()

    def add(self, edge, times, paths, poses):
        """Add a verified loop edge with its two frames' camera times, odometry path lengths and odometry poses.
        Marks support (the number of other new frames with an agreeing loop) and supported on the edges; returns
        the edges that became supported, this one included."""
        p, count = self.p, len(self.edges)
        (direction,), (allowance,), (baseline,) = loop_baselines([edge])
        agree = np.zeros(0, np.int64)
        if p["loop_support"] > 0 and count:
            times = np.asarray(times, dtype=np.float64)
            first = int(np.searchsorted(self.time.rows[:, 1], times[1] - p["support_window_s"], side="left"))
            near = first + np.flatnonzero((np.abs(self.time.rows[first:, 0] - times[0]) <= p["support_window_s"])
                                          & (self.new.rows[first:] != edge["j"]))
            if len(near):
                old, new = self.pose.rows[near, 0], self.pose.rows[near, 1]
                cycle = (inverse_all(self.Z.rows[near]) @ (inverse_all(old) @ poses[0]) @ edge["T"]
                         @ (inverse(poses[1]) @ new))
                t = cycle[:, :3, 3]
                along = np.einsum("ni,ni->n", t, self.direction.rows[near])
                across = np.linalg.norm(t - along[:, None] * self.direction.rows[near], axis=1)
                distance = np.hypot(across, np.maximum(np.abs(along) - 2 * (self.allowance.rows[near] + allowance), 0))
                tolerance = (p["support_m"]
                             + p["support_rel"] * (np.abs(self.path.rows[near, 0] - paths[0])
                                                   + np.abs(self.path.rows[near, 1] - paths[1]))
                             + p["support_baseline_rel"] * (self.baseline.rows[near] + baseline))
                agree = near[(distance <= tolerance) & (angle_deg_all(cycle[:, :3, :3]) <= p["support_deg"])]
        newly = []
        for k in agree:
            other = self.edges[k]
            self.agreeing[k].add(edge["j"])
            other["support"] = len(self.agreeing[k])
            if not other["supported"] and other["support"] >= p["loop_support"]:
                other["supported"] = True
                newly.append(other)
        self.agreeing.append({int(frame) for frame in self.new.rows[agree]})
        edge["support"] = len(self.agreeing[-1])
        edge["supported"] = bool(edge["support"] >= p["loop_support"])
        if edge["supported"]:
            newly.append(edge)
        self.edges.append(edge)
        self.new.append(edge["j"])
        self.time.append(times)
        self.path.append(paths)
        self.pose.append(np.stack(poses))
        self.Z.append(edge["T"])
        self.direction.append(direction)
        self.allowance.append(allowance)
        self.baseline.append(baseline)
        return newly


def support_loops(edges, T, times, p):
    """Mark the support of every loop edge of a whole run (LoopSupport), in the order the run would find them;
    returns the number of supported loops."""
    support, path = LoopSupport(p), path_length(T)
    for edge in sorted((e for e in edges if e["kind"] == "loop"), key=lambda e: (e["j"], e["i"])):
        i, j = edge["i"], edge["j"]
        support.add(edge, (times[i], times[j]), (path[i], path[j]), (T[i], T[j]))
    return sum(edge["supported"] for edge in support.edges)


def loop_noise(edge, p):
    import gtsam
    direction, allowance = baseline_allowance(edge)
    covariance = np.diag(np.r_[[np.radians(p["loop_sigma_deg"]) ** 2] * 3, [p["loop_sigma_m"] ** 2] * 3])
    covariance[3:, 3:] += allowance ** 2 * np.outer(direction, direction)
    return gtsam.noiseModel.Gaussian.Covariance(covariance)


def prior_factor(k, T):
    import gtsam
    return gtsam.PriorFactorPose3(k, gtsam.Pose3(T), gtsam.noiseModel.Isotropic.Sigma(6, 1e-4))


def odometry_factor(a, b, T_a, T_b, p):
    """The odometry's motion from pose a to pose b."""
    import gtsam
    relative = inverse(T_a) @ T_b
    sigma = p["odometry_sigma_m"] + p["odometry_sigma_rel"] * np.linalg.norm(relative[:3, 3])
    return gtsam.BetweenFactorPose3(a, b, gtsam.Pose3(relative), gtsam.noiseModel.Diagonal.Sigmas(
        np.r_[[np.radians(p["odometry_sigma_deg"])] * 3, [sigma] * 3]))


def gravity_factor(k, T, p):
    """The world's vertical in camera k stays where the odometry has it."""
    import gtsam
    return gtsam.AttitudeFactorPose3(k, gtsam.Unit3(EZ), gtsam.noiseModel.Isotropic.Sigma(2, np.radians(p["gravity_sigma_deg"])),
                                     gtsam.Unit3(T[:3, :3].T @ EZ))


def edge_factor(edge, a, b, p):
    """A loop edge between poses a and b, with the robust kernel."""
    import gtsam
    return gtsam.BetweenFactorPose3(a, b, gtsam.Pose3(edge["T"]), gtsam.noiseModel.Robust.Create(
        gtsam.noiseModel.mEstimator.Huber.Create(1.0), loop_noise(edge, p)))


def judge_loops(T, loops, nodes, p):
    """Residuals of the supported loop edges against the solution T; drops the active ones that disagree and
    brings back dropped ones that agree within restore_share of the limits. Returns (dropped, restored) edges."""
    if not loops:
        return [], []
    direction, allowance, _ = loop_baselines(loops)
    a, b = nodes
    residual_m, residual_deg, distance = loop_errors(T[a], T[b], np.array([e["T"] for e in loops]), direction, allowance)
    off = (distance > p["prune_m"]) | (residual_deg > p["prune_deg"])
    close = (distance <= p["restore_share"] * p["prune_m"]) & (residual_deg <= p["restore_share"] * p["prune_deg"])
    dropped, restored = [], []
    for edge, m, deg, bad, good in zip(loops, residual_m, residual_deg, off, close):
        edge["residual_m"], edge["residual_deg"] = float(m), float(deg)
        if edge["active"] and bad:
            edge["active"], edge["pruned"] = False, True
            dropped.append(edge)
        elif not edge["active"] and edge.get("pruned") and good:
            edge["active"] = True
            restored.append(edge)
    return dropped, restored


def solve_graph(T_odometry, edges, p, initial=None, log=print):
    """Poses that keep the odometry's relative motion and gravity direction and satisfy the active loop edges.

    Only supported loop edges take part (an edge without the mark counts as supported)."""
    import gtsam
    n = len(T_odometry)
    initial = T_odometry if initial is None else initial
    usable = [edge for edge in edges if edge.get("supported", True)]
    for edge in usable:
        edge.setdefault("active", True)
    ends = (np.array([e["i"] for e in usable], dtype=int), np.array([e["j"] for e in usable], dtype=int))
    result = initial
    for round_index in range(p["prune_rounds"] + 1):
        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        for k in range(n):
            values.insert(k, gtsam.Pose3(result[k]))
        graph.add(prior_factor(0, T_odometry[0]))
        for k in range(n - 1):
            graph.add(odometry_factor(k, k + 1, T_odometry[k], T_odometry[k + 1], p))
        if p["gravity_sigma_deg"] > 0:
            for k in range(n):
                graph.add(gravity_factor(k, T_odometry[k], p))
        for edge in usable:
            if edge["active"]:
                graph.add(edge_factor(edge, edge["i"], edge["j"], p))
        solved = gtsam.LevenbergMarquardtOptimizer(graph, values, gtsam.LevenbergMarquardtParams()).optimize()
        result = poses_of(solved, n)
        dropped, restored = judge_loops(result, usable, ends, p)
        log("graph: round %d, %d active edges, %d dropped, %d restored" % (
            round_index, sum(e["active"] for e in usable), len(dropped), len(restored)))
        if not (dropped or restored):
            break
    return result


def in_graph(edge):
    """The edge took part in the last solve: supported by other loops and not dropped."""
    return bool(edge.get("supported", True) and edge.get("active", True))


def loop_counts(loops):
    """The counts a summary gives of verified loop edges."""
    used = [edge for edge in loops if in_graph(edge)]
    return dict(verified=len(loops), supported=sum(edge.get("supported", True) for edge in loops), active=len(used),
                far_depth=sum(edge["depth_source"].endswith("far") for edge in loops),
                by_appearance_alone=sum(edge["origin"] == "appearance" for edge in loops),
                active_by_appearance_alone=sum(edge["origin"] == "appearance" for edge in used))


def poses_of(values, count):
    """Pose3 values 0 .. count-1 of a GTSAM Values as (count, 4, 4)."""
    import gtsam
    rows = gtsam.utilities.extractPose3(values)[:count]
    out = np.zeros((count, 4, 4))
    out[:, :3, :3], out[:, :3, 3], out[:, 3, 3] = rows[:, :9].reshape(-1, 3, 3), rows[:, 9:], 1.0
    return out


# ---- solve -----------------------------------------------------------------------------------------------------
def solve(export_dir, rgb_grid, output_dir, keep=None, overrides=None, log=print, descriptors=None):
    """descriptors: file of per-frame place-recognition descriptors (describe), which adds appearance retrieval."""
    started = time.monotonic()
    p = dict(DEFAULTS, **(overrides or {}))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    export = Export(export_dir, keep)
    grid = np.load(rgb_grid, mmap_mode="r", allow_pickle=False)
    if grid.shape[:3] != (len(export), export.height, export.width):
        raise ValueError("image grid does not match the export's frames")
    loops, candidates = find_loops(export, grid, p, log,
                                   None if descriptors is None else load_descriptors(descriptors, len(export)))
    timing = dict(loops_s=time.monotonic() - started)
    edges = list(loops)
    if edges:
        log("loops: %d of %d supported by other loops" % (support_loops(edges, export.T, export.time, p), len(edges)))
    T = solve_graph(export.T, edges, p, log=log) if edges else export.T.copy()
    timing["graph_s"] = time.monotonic() - started - timing["loops_s"]
    sigma, scale_record = np.ones(len(export)), None
    if p["scale"]:
        mark = time.monotonic()
        sigma, scale_record = agreement.frame_scales(export, T, p, log)
        timing["scale_s"] = time.monotonic() - mark
    np.savez(output_dir / "corrections.npz",
             frame_index=np.array([f["frame_index"] for f in export.frames]), timestamp_camera=export.time,
             T_old=export.T, T_new=T, sigma=sigma)
    with (output_dir / "loops.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["kind", "frame_i", "frame_j", "time_i", "time_j", "inliers", "change_m", "change_deg",
                         "residual_m", "residual_deg", "active", "depth_source", "depth_m", "origin", "similarity",
                         "support"])
        for e in edges:
            writer.writerow([e["kind"], export.frames[e["i"]]["frame_index"], export.frames[e["j"]]["frame_index"],
                             "%.6f" % export.time[e["i"]], "%.6f" % export.time[e["j"]], e["inliers"],
                             "%.4f" % e["change_m"], "%.4f" % e["change_deg"], "%.4f" % e.get("residual_m", np.nan),
                             "%.4f" % e.get("residual_deg", np.nan), int(in_graph(e)), e.get("depth_source", ""),
                             "%.2f" % e.get("depth_m", np.nan), e.get("origin", ""),
                             "%.4f" % e.get("similarity", np.nan), e.get("support", "")])
    moved = np.linalg.norm(T[:, :3, 3] - export.T[:, :3, 3], axis=1)
    turned = np.array([rotation_angle_deg(a[:3, :3].T @ b[:3, :3]) for a, b in zip(export.T, T)])
    tilt = np.degrees(np.arccos(np.clip(np.einsum("ki,ki->k", export.T[:, 2, :3], T[:, 2, :3]), -1, 1)))
    summary = dict(
        export=str(export.directory), keep=None if keep is None else str(Path(keep).resolve()),
        parameters={k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()},
        descriptors=None if descriptors is None else str(Path(descriptors).resolve()),
        frames=len(export), path_m=float(path_length(export.T)[-1]), loop_candidates=candidates,
        loops=loop_counts(loops),
        pose_change=dict(position_m=dict(median=float(np.median(moved)), max=float(moved.max())),
                         rotation_deg=dict(median=float(np.median(turned)), max=float(turned.max())),
                         tilt_deg_max=float(tilt.max())),
        scale_correction=dict(min=float(sigma.min()), median=float(np.median(sigma)), max=float(sigma.max())),
        scale=scale_record,
        timing_s=dict(timing, total_s=time.monotonic() - started),
        script=dict(path=Path(__file__).name, sha256=sha256(__file__)),
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(json.dumps({k: summary[k] for k in ("loops", "pose_change", "scale_correction", "timing_s")}))
    return summary


# ---- apply -----------------------------------------------------------------------------------------------------
def derived_manifest(manifest, export_dir, output_dir, lower, upper):
    """The manifest of a new export in output_dir that has its own xyz.npy and frames.json and takes every other
    array from the source export; lower and upper are the new points' bounds."""
    relative = Path(os.path.relpath(export_dir, output_dir))
    result = copy.deepcopy(manifest)
    for name, record in result["arrays"].items():
        if name != "xyz":
            record["path"] = (relative / record["path"]).as_posix()
    result["arrays"]["xyz"].update(path="xyz.npy", sha256=sha256(output_dir / "xyz.npy"),
                                   bytes=(output_dir / "xyz.npy").stat().st_size)
    result["frames"] = dict(path="frames.json", sha256=sha256(output_dir / "frames.json"),
                            bytes=(output_dir / "frames.json").stat().st_size)
    result["bounds_xyz"] = [np.asarray(lower).tolist(), np.asarray(upper).tolist()]
    result.pop("validation", None)
    return result


def apply(export_dir, corrections, output_dir, fused=None):
    """Write a new export whose frames sit at the refined poses: p' = C_new + sigma R_new R_old^T (p - C_old). A
    frame takes the entry of its camera time, and that entry must have been solved from the frame's own pose.
    fused (vistream_depth_agreement.Fusion of the same frames at these poses and scales): its fused pixels go to
    their fused depth along their rays instead, and output_dir/offline/keep.npy marks the pixels that stay."""
    started = time.monotonic()
    export_dir, output_dir = Path(export_dir).resolve(), Path(output_dir).resolve()
    manifest = json.loads((export_dir / "manifest.json").read_text())
    if manifest.get("schema_name") != "vistream.fullres-pointcloud":
        raise ValueError("expected full-resolution point-cloud manifest")
    frames = json.loads((export_dir / manifest["frames"]["path"]).read_text())
    xyz = np.load(export_dir / manifest["arrays"]["xyz"]["path"], mmap_mode="r", allow_pickle=False)
    saved = np.load(corrections)
    stamps = saved["timestamp_camera"]
    if manifest.get("fixed_scale") is not None and np.any(saved["sigma"] != 1.0):
        raise ValueError("a fixed-scale export cannot take per-frame scale corrections")
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "manifest.json").exists():
        raise FileExistsError(str(output_dir / "manifest.json"))
    out = np.lib.format.open_memmap(output_dir / "xyz.npy", mode="w+", dtype=np.float32, shape=xyz.shape)
    pixels = np.load(export_dir / manifest["arrays"]["pixel_indices"]["path"], mmap_mode="r", allow_pickle=False)
    stays = None if fused is None else np.zeros(len(xyz), bool)
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    covered, new_frames = 0, []
    for number, frame in enumerate(frames):
        k = int(np.argmin(np.abs(stamps - frame["timestamp_camera"]))) if len(stamps) else 0
        if not len(stamps) or abs(stamps[k] - frame["timestamp_camera"]) > TOLERANCE_S:
            raise ValueError("No correction for Depth frame %d" % frame["frame_index"])
        old, new, sigma = saved["T_old"][k], saved["T_new"][k], float(saved["sigma"][k])
        if not np.allclose(old, np.asarray(frame["T_G_C"]), atol=1e-9):
            raise ValueError("Corrections belong to other poses (frame %d)" % frame["frame_index"])
        rows = slice(frame["start"], frame["start"] + frame["count"])
        rotation = sigma * new[:3, :3] @ old[:3, :3].T
        points = (new[:3, 3] + (np.asarray(xyz[rows], dtype=np.float64) - old[:3, 3]) @ rotation.T).astype(np.float32)
        if fused is not None:
            pixel = np.asarray(pixels[rows]).astype(np.int64)
            moved, camera_points, stays[rows] = fused.frame(number, pixel)
            points[moved] = (new[:3, 3] + camera_points @ new[:3, :3].T).astype(np.float32)
        out[rows] = points
        covered += frame["count"]
        if len(points):
            lower, upper = np.minimum(lower, points.min(0)), np.maximum(upper, points.max(0))
        new_frames.append(dict(frame, T_G_C=new.tolist(), T_G_C_odometry=frame.get("T_G_C_odometry", frame["T_G_C"]),
                               native_scale=frame["native_scale"] * sigma, offline_scale=sigma))
    if covered != len(xyz):
        raise ValueError("frames do not cover the exported points")
    out.flush()
    del out
    (output_dir / "frames.json").write_text(json.dumps(new_frames))
    result = derived_manifest(manifest, export_dir, output_dir, lower, upper)
    if isinstance(result.get("display_scale"), dict) and new_frames:
        scales = np.array([f["native_scale"] for f in new_frames])
        result["display_scale"].update(min=float(scales.min()), median=float(np.median(scales)), max=float(scales.max()))
    result["offline"] = dict(
        definition="frames moved rigidly to the refined poses and scaled about the camera centre by offline_scale"
                   + ("; fused pixels moved along their rays to the weighted mean of the overlapping frames' "
                      "observations of the same surface, keep marks the source mask's pixels that stay" if fused else ""),
        corrections=dict(path=str(Path(corrections).resolve()), sha256=sha256(corrections)))
    if fused is not None:
        (output_dir / "offline").mkdir(exist_ok=True)
        np.save(output_dir / "offline" / "keep.npy", stays)
        result["offline"]["keep"] = dict(path="offline/keep.npy", sha256=sha256(output_dir / "offline" / "keep.npy"),
                                         kept=int(np.count_nonzero(stays)))
    result["provenance"] = dict(
        source_manifest=dict(path=str(export_dir / "manifest.json"), sha256=sha256(export_dir / "manifest.json")),
        script=dict(path=Path(__file__).name, sha256=sha256(__file__)),
        elapsed_s=time.monotonic() - started,
    )
    (output_dir / "manifest.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


# ---- trajectory ------------------------------------------------------------------------------------------------
def move_poses(corrections, times, positions, rotations):
    """Poses of any body rigidly attached to the camera, moved with the corrections. The correction of frame k is the
    world transform D_k = T_new,k T_old,k^-1; between frames the two neighbours' results are blended, outside the
    frames the nearest one applies. rotations are 3 x 3 body-to-world matrices."""
    from scipy.spatial.transform import Rotation, Slerp
    saved = np.load(corrections)
    stamps = saved["timestamp_camera"]
    delta = saved["T_new"] @ np.linalg.inv(saved["T_old"])
    times, positions, rotations = np.asarray(times, float), np.asarray(positions, float), np.asarray(rotations, float)
    upper = np.clip(np.searchsorted(stamps, times), 1, len(stamps) - 1)
    lower = upper - 1
    weight = np.clip((times - stamps[lower]) / (stamps[upper] - stamps[lower]), 0, 1)
    moved = ((1 - weight)[:, None] * (np.einsum("kij,kj->ki", delta[lower, :3, :3], positions) + delta[lower, :3, 3])
             + weight[:, None] * (np.einsum("kij,kj->ki", delta[upper, :3, :3], positions) + delta[upper, :3, 3]))
    turned = np.empty_like(rotations)
    for n in range(len(times)):
        pair = Rotation.from_matrix(delta[[lower[n], upper[n]], :3, :3])
        turned[n] = Slerp([0, 1], pair)(weight[n]).as_matrix() @ rotations[n]
    return moved, turned


def refine_trajectory(corrections, tum_in, tum_out):
    """Move a TUM trajectory (t x y z qx qy qz qw) with the corrections."""
    from scipy.spatial.transform import Rotation
    rows = np.atleast_2d(np.loadtxt(tum_in))
    position, rotation = move_poses(corrections, rows[:, 0], rows[:, 1:4], Rotation.from_quat(rows[:, 4:8]).as_matrix())
    out = rows.copy()
    out[:, 1:4], out[:, 4:8] = position, Rotation.from_matrix(rotation).as_quat()
    np.savetxt(tum_out, out, fmt="%.9f")
    return len(out)


def refine_cameras(corrections, record_in, record_out):
    """Move the camera record of the display flow (T_G_C poses with timestamps_camera) with the corrections."""
    record = json.loads(Path(record_in).read_text())
    poses = np.asarray(record["T_G_C"], dtype=np.float64)
    if len(poses):
        position, rotation = move_poses(corrections, record["timestamps_camera"], poses[:, :3, 3], poses[:, :3, :3])
        poses[:, :3, 3], poses[:, :3, :3] = position, rotation
    record["T_G_C"] = poses.tolist()
    record["offline"] = dict(corrections=str(Path(corrections).resolve()), sha256=sha256(corrections))
    Path(record_out).write_text(json.dumps(record))
    return len(poses)


# ---- command line ----------------------------------------------------------------------------------------------
def overrides_from(args):
    overrides = {}
    for text in args.set or []:
        key, value = text.split("=", 1)
        if key not in DEFAULTS:
            raise SystemExit("unknown parameter: " + key)
        overrides[key] = json.loads(value)
    if getattr(args, "parameters", None):
        overrides = dict(json.loads(Path(args.parameters).read_text()), **overrides)
    for key, value in overrides.items():
        if key not in DEFAULTS:
            raise SystemExit("unknown parameter: " + key)
        if isinstance(DEFAULTS[key], tuple):
            overrides[key] = tuple(value)
    return overrides


def run(export_dir, rgb_grid, output_dir, keep=None, overrides=None, descriptors=None, cameras=None, log=print):
    """All steps: output_dir becomes the refined export, with the module's records in output_dir/offline."""
    output_dir = Path(output_dir)
    if (output_dir / "manifest.json").exists():
        raise FileExistsError("refined export exists: %s" % output_dir)
    records = output_dir / "offline"
    summary = solve(export_dir, rgb_grid, records, keep, overrides, log, descriptors)
    p = dict(DEFAULTS, **(overrides or {}))
    fused = None
    if p["fusion"]:
        saved = np.load(records / "corrections.npz")
        fused = agreement.fuse(Export(export_dir, keep), saved["T_new"], saved["sigma"], p, log)
        summary["fusion"] = fused.record
    if cameras:
        refine_cameras(records / "corrections.npz", cameras, records / "cameras.json")
    result = apply(export_dir, records / "corrections.npz", output_dir, fused)
    summary["timing_s"]["total_s"] = summary["timing_s"]["total_s"] + (fused.record["seconds"] if fused else 0.0) \
        + result["provenance"]["elapsed_s"]
    (records / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(json.dumps(dict(points=result["points"], kept=result["offline"].get("keep", {}).get("kept"),
                        bounds_xyz=result["bounds_xyz"])))
    return summary


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)      # progress lines reach a log file as they are printed
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def salad_arguments(sub):
        sub.add_argument("--salad-backbone", type=Path, help="dinov2_vitb14_pretrain.pth")
        sub.add_argument("--salad-weights", type=Path, help="dino_salad.ckpt")
        sub.add_argument("--device", help="Device of the descriptor model (default: cuda when available)")

    def descriptors_of(args, directory):
        """The descriptor file of a run: the given one, or SALAD descriptors written into the records directory."""
        salad = (args.salad_backbone, args.salad_weights)
        if args.descriptors or not any(salad):
            return args.descriptors
        if not all(salad):
            raise SystemExit("--salad-backbone and --salad-weights go together")
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "descriptors.npy", describe(args.rgb_grid, *salad, device=args.device))
        return directory / "descriptors.npy"

    sub = commands.add_parser("run")
    sub.add_argument("--export", type=Path, required=True, help="Full-resolution export directory")
    sub.add_argument("--rgb-grid", type=Path, required=True, help="rgb-grid.npy of the same frames (Depth grid)")
    sub.add_argument("--keep", type=Path, help="Point mask; only kept points serve the steps and can stay after fusion")
    sub.add_argument("--parameters", type=Path, help="JSON file of parameter overrides")
    sub.add_argument("--set", action="append", metavar="KEY=JSON", help="Override one parameter, e.g. fusion=false")
    sub.add_argument("--descriptors", type=Path, help="Per-frame descriptors (describe): adds appearance retrieval")
    salad_arguments(sub)
    sub.add_argument("--output-dir", type=Path, required=True, help="Refined export directory")
    sub.add_argument("--cameras", type=Path, help="Camera record to move too (written to OUTPUT_DIR/offline/cameras.json)")
    sub = commands.add_parser("describe")
    sub.add_argument("--rgb-grid", type=Path, required=True)
    sub.add_argument("--output", type=Path, required=True)
    salad_arguments(sub)
    for name in ("trajectory", "cameras"):
        sub = commands.add_parser(name)
        sub.add_argument("--corrections", type=Path, required=True)
        sub.add_argument("--input", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        if (args.output_dir / "manifest.json").exists():
            raise SystemExit("refined export exists: %s" % args.output_dir)
        run(args.export, args.rgb_grid, args.output_dir, args.keep, overrides_from(args),
            descriptors_of(args, args.output_dir / "offline"), args.cameras)
    elif args.command == "describe":
        if not (args.salad_backbone and args.salad_weights):
            raise SystemExit("describe needs --salad-backbone and --salad-weights")
        np.save(args.output, describe(args.rgb_grid, args.salad_backbone, args.salad_weights, device=args.device))
    elif args.command == "trajectory":
        print(refine_trajectory(args.corrections, args.input, args.output), "poses")
    else:
        print(refine_cameras(args.corrections, args.input, args.output), "cameras")


if __name__ == "__main__":
    main()
