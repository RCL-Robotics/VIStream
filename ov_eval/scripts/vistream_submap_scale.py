#!/usr/bin/env python3
"""ScaRF-SLAM submap scale optimization for VIStream Depth frames.

ScaRF-SLAM (ori-drs/ScaRF-SLAM e0a34267, mapping_app.py and
mapping/scale_optimization.optimize_submap_scales_gtsam) keeps the SLAM poses
fixed and gives every submap of predictions one scale. After each new submap
it optimizes the latest 3 submaps, every 5 submaps the latest 10, and at the
end all of them (its "final global" step). Each solve estimates multiplicative
deltas with a prior of 0.03 on the window's middle submap and a weak pull of
weight 0.01 towards 1.

VIStream port, applied offline to a run's HDF5. A frame k of submap m gets
metric Depth c_k sigma_m d_k, where c_k is the runtime Pose-derived Depth scale
and sigma_m the correction, so a point moves to C_k + sigma_m (p - C_k) about
its own camera centre. It differs from ScaRF in three ways:

- Submaps: keyframes follow ScaRF's rule (at least keyframe_interval_s since
  the last keyframe and at least keyframe_distance_m or keyframe_angle_deg of
  motion); a ScaRF batch of 6 keyframes shares one with its predecessor, so a
  submap adds 5 keyframes and owns every Depth frame from its first keyframe
  up to the next submap's. Submaps never span two model-session epochs.
- Correspondences: ScaRF matches image features; here a high-confidence pixel
  of frame i is lifted with the current scales, projected into frame j with
  the fixed poses and paired with j's pixel there when both depths agree within
  depth_gate. Adjacent submaps are linked by their 2 + 2 boundary keyframes;
  submaps at least 2 apart by up to covisible_pairs keyframe pairs whose
  centres are within covisible_distance_m, whose optical axes differ by at most
  covisible_angle_deg and whose projected overlap is at least covisible_overlap.
- Residual: the log depth ratio along j's optical axis, Huber huber_log. ScaRF's
  3D point distance shrinks with the scales themselves, which biases the
  solved scales downward.

Points per frame pair follow ScaRF: 1000 in the latest-3 solve, 200 in the
periodic latest-10 solve and 100 in the final global solve.

--base-sigma starts from another per-frame correction b_k instead of 1, such as
the estimator Depth scale's sigma.npz (vistream_depth_scale.py): frames get
c_k b_k sigma_m d_k, and the saved sigma is b_k sigma_m (base_sigma and
submap_sigma are saved too), so the rescale stage applies both at once.
"""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from vistream_pose_scale import runtime_row_sessions, runtime_scale_rows


CORRECTION_TYPE = "scarf_submap_scale"
DEFAULT_DEFINITION = dict(
    type=CORRECTION_TYPE,
    final_global=True,
    keyframe_interval_s=0.32,
    keyframe_distance_m=0.3,
    keyframe_angle_deg=10.0,
    keyframes_per_submap=5,
    depth_gate=0.10,
    max_depth_m=40.0,
    covisible_distance_m=4.0,
    covisible_angle_deg=30.0,
    covisible_overlap=0.30,
    covisible_pairs=3,
    huber_log=0.05,
    anchor_sigma=0.03,
    regularizer_weight=0.01,
    iterations=30,
    seed=20261015,
)
INTEGER_KEYS = ("keyframes_per_submap", "covisible_pairs", "iterations", "seed")
# (submaps per solve, points per frame pair) of ScaRF's online schedule.
LATEST_SOLVE, PERIODIC_SOLVE, PERIODIC_EVERY, GLOBAL_POINTS = (3, 1000), (10, 200), 5, 100


def validate_definition(definition):
    """A complete submap-scale definition with valid parameters, or an error."""
    if not isinstance(definition, dict) or definition.get("type") != CORRECTION_TYPE:
        raise ValueError("Prediction correction must have type " + CORRECTION_TYPE)
    expected = set(DEFAULT_DEFINITION) | {"name"}
    if set(definition) - expected or set(DEFAULT_DEFINITION) - set(definition):
        raise ValueError("Submap scale needs exactly: " + ", ".join(sorted(expected)))
    if not isinstance(definition["final_global"], bool):
        raise ValueError("final_global must be true or false")
    for key in INTEGER_KEYS:
        value = definition[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < (0 if key == "seed" else 1):
            raise ValueError(key + " must be a positive integer")
    for key in set(DEFAULT_DEFINITION) - set(INTEGER_KEYS) - {"type", "final_global"}:
        value = definition[key]
        if isinstance(value, bool) or not np.isfinite(float(value)) or value <= 0:
            raise ValueError(key + " must be finite and positive")
    return definition


def load_run(path, base_sigma=None, hold_previous=False):
    """Depth frames with a runtime scale, in time order: metric Depth, confidence,
    intrinsics, T_G_C, runtime scale and model-session epoch. base_sigma maps run
    rows to a correction already applied to the runtime scale (default 1). With
    hold_previous, a frame the estimator left without a scale joins with the scale
    and the session of the newest earlier frame that has one
    (vistream_pose_scale.hold_previous_scale); held marks these frames."""
    with h5py.File(path, "r") as h5:
        rec, policy = h5["reconstruction"], h5["pose_depth_scale"]
        index, times, runtime, held = runtime_scale_rows(h5, hold_previous)
        scale = np.full(len(rec["timestamp_camera"]), np.nan)
        scale[index] = runtime
        policy_times = policy["timestamp_camera"][:]
        nearest = np.clip(np.searchsorted(policy_times, times), 1, len(policy_times) - 1)
        nearest -= np.abs(policy_times[nearest - 1] - times) <= np.abs(policy_times[nearest] - times)
        if np.max(np.abs(policy_times[nearest] - times)[~held]) > 1e-4:
            raise ValueError("pose_depth_scale timestamps do not cover the Depth frames")
        epoch = policy["model_session_epoch"][:][nearest]
        if held.any():
            # A held frame has no record of its own; the hold rule keeps it in the session it names.
            epoch[held] = runtime_row_sessions(h5, times)[held]
        if base_sigma is not None and not set(index.tolist()) <= set(base_sigma):
            raise ValueError("base sigma does not cover the Depth frames")
        base = np.array([base_sigma[f] for f in index.tolist()]) if base_sigma is not None else np.ones(len(index))
        depth = np.empty((len(index), *rec["depth_model"].shape[1:]), np.float32)
        confidence = np.empty_like(depth)
        for row, frame in enumerate(index):
            depth[row] = rec["depth_model"][frame] * np.float32(scale[frame] * base[row])
            confidence[row] = rec["confidence"][frame]
        return dict(
            frame_index=index,
            timestamp_camera=times,
            epoch=epoch,
            depth=depth,
            confidence=confidence,
            intrinsics=rec["intrinsics"][:][index],
            T_G_C=rec["T_G_C"][:][index],
            runtime_scale=scale[index],
            base_sigma=base,
            held=held,
        )


def keyframes(run, d):
    """ScaRF keyframe selection in time order; a new epoch starts a keyframe."""
    poses, times, epoch = run["T_G_C"], run["timestamp_camera"], run["epoch"]
    selected = [0]
    for frame in range(1, len(times)):
        last = selected[-1]
        if epoch[frame] != epoch[last]:
            selected.append(frame)
            continue
        if times[frame] - times[last] < d["keyframe_interval_s"]:
            continue
        axes = np.clip(poses[last][:3, 2] @ poses[frame][:3, 2], -1.0, 1.0)
        moved = np.linalg.norm(poses[frame][:3, 3] - poses[last][:3, 3])
        if moved >= d["keyframe_distance_m"] or np.degrees(np.arccos(axes)) >= d["keyframe_angle_deg"]:
            selected.append(frame)
    return np.array(selected)


def submaps(run, selected, d):
    """Submaps as dicts: first and end frame, keyframes and epoch."""
    groups = []
    for frame in selected:
        new_epoch = groups and run["epoch"][frame] != run["epoch"][groups[-1][0]]
        if not groups or len(groups[-1]) == d["keyframes_per_submap"] or new_epoch:
            groups.append([frame])
        else:
            groups[-1].append(frame)
    ends = [group[0] for group in groups[1:]] + [len(run["timestamp_camera"])]
    return [
        dict(start=int(g[0]), end=int(e), keyframes=np.array(g), epoch=int(run["epoch"][g[0]]))
        for g, e in zip(groups, ends)
    ]


class Associator:
    """Projective pixel pairs between two frames under given scales."""

    def __init__(self, run, d):
        self.run, self.d = run, d
        self.rng = np.random.default_rng(d["seed"])
        self.height, self.width = run["depth"].shape[1:]
        self.pools = {}

    def pool(self, frame):
        if frame not in self.pools:
            depth = self.run["depth"][frame].ravel()
            confidence = self.run["confidence"][frame].ravel()
            ok = np.isfinite(depth) & (depth > 1e-3) & (depth < self.d["max_depth_m"])
            if ok.any():
                ok &= confidence >= np.median(confidence[ok])
            self.pools[frame] = np.flatnonzero(ok)
        return self.pools[frame]

    def rays(self, frame, pixels):
        """World-frame vectors R d K^-1 [u, v, 1] of flat pixel indices."""
        row, column = np.divmod(pixels, self.width)
        z = self.run["depth"][frame].ravel()[pixels].astype(np.float64)
        k = self.run["intrinsics"][frame]
        camera = np.stack(
            ((column - k[0, 2]) * z / k[0, 0], (row - k[1, 2]) * z / k[1, 1], z), axis=1
        )
        return camera @ self.run["T_G_C"][frame][:3, :3].T

    def pairs(self, i, j, scale_i, scale_j, count):
        """Observations of frame i in frame j: (a0, a1, log d_j, overlap), where
        the projected depth along j's axis is a0 + scale_i * a1."""
        pixels = self.pool(i)
        if len(pixels) > 8 * count:
            pixels = self.rng.choice(pixels, 8 * count, replace=False)
        pose_i, pose_j = self.run["T_G_C"][i], self.run["T_G_C"][j]
        world = pose_i[:3, 3] + scale_i * self.rays(i, pixels)
        local = (world - pose_j[:3, 3]) @ pose_j[:3, :3]
        z = local[:, 2]
        k = self.run["intrinsics"][j]
        front = z > 0.1
        safe = np.where(front, z, 1.0)
        u = np.round(k[0, 0] * local[:, 0] / safe + k[0, 2]).astype(np.int64)
        v = np.round(k[1, 1] * local[:, 1] / safe + k[1, 2]).astype(np.int64)
        inside = front & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        target = v[inside] * self.width + u[inside]
        depth_j = scale_j * self.run["depth"][j].ravel()[target].astype(np.float64)
        agree = (
            np.isfinite(depth_j)
            & (depth_j > 1e-3)
            & (np.abs(z[inside] - depth_j) < self.d["depth_gate"] * z[inside])
        )
        source, target = pixels[inside][agree], target[agree]
        if len(source) > count:
            keep = self.rng.choice(len(source), count, replace=False)
            source, target = source[keep], target[keep]
        axis = pose_j[:3, 2]
        a0 = float((pose_i[:3, 3] - pose_j[:3, 3]) @ axis)
        a1 = self.rays(i, source) @ axis
        log_depth = np.log(self.run["depth"][j].ravel()[target].astype(np.float64))
        return a0, a1, log_depth, float(inside.mean()) if len(inside) else 0.0


def links(run, maps, associator, d):
    """(submap a, submap b, frame i, frame j, kind) for adjacent and covisible submaps."""
    owner = np.empty(len(run["timestamp_camera"]), np.int64)
    for m, submap in enumerate(maps):
        owner[submap["start"] : submap["end"]] = m
    out = []
    for a in range(len(maps) - 1):
        if maps[a + 1]["epoch"] != maps[a]["epoch"]:
            continue
        for i in maps[a]["keyframes"][-2:]:
            for j in maps[a + 1]["keyframes"][:2]:
                out.append((a, a + 1, int(i), int(j), "adjacent"))
    frames = np.concatenate([m["keyframes"] for m in maps])
    centres = run["T_G_C"][frames][:, :3, 3]
    axes = run["T_G_C"][frames][:, :3, 2]
    candidates = {}
    for x in range(len(frames)):
        near = np.flatnonzero(np.linalg.norm(centres - centres[x], axis=1) < d["covisible_distance_m"])
        for y in near[near > x]:
            a, b = owner[frames[x]], owner[frames[y]]
            if b - a < 2 or maps[a]["epoch"] != maps[b]["epoch"]:
                continue
            angle = np.degrees(np.arccos(np.clip(axes[x] @ axes[y], -1.0, 1.0)))
            if angle > d["covisible_angle_deg"]:
                continue
            overlap = associator.pairs(frames[x], frames[y], 1.0, 1.0, 200)[3]
            if overlap >= d["covisible_overlap"]:
                candidates.setdefault((int(a), int(b)), []).append(
                    (overlap, int(frames[x]), int(frames[y]))
                )
    for (a, b), found in sorted(candidates.items()):
        for _, i, j in sorted(found, reverse=True)[: d["covisible_pairs"]]:
            out.append((a, b, i, j, "covisible"))
    return out


def solve(scales, selected, edges, associator, points, d):
    """IRLS over log-deltas of the selected submaps; returns updated scales."""
    selected = list(selected)
    position = {m: k for k, m in enumerate(selected)}
    observations = []
    for a, b, i, j, _ in edges:
        if a in position and b in position:
            for x, y, p, q in ((i, j, a, b), (j, i, b, a)):
                a0, a1, log_depth, _ = associator.pairs(x, y, scales[p], scales[q], points // 2)
                if len(a1):
                    observations.append((position[p], position[q], a0, a1, log_depth))
    if not observations:
        return scales
    n = len(selected)
    base = scales[selected]
    delta = np.zeros(n)
    anchor = n // 2
    for _ in range(d["iterations"]):
        s = base * np.exp(delta)
        hessian, gradient = np.zeros((n, n)), np.zeros(n)
        for p, q, a0, a1, log_depth in observations:
            projected = np.maximum(a0 + s[p] * a1, 1e-3)
            error = np.log(projected) - np.log(s[q]) - log_depth
            weight = np.minimum(1.0, d["huber_log"] / np.maximum(np.abs(error), 1e-12))
            jacobian = s[p] * a1 / projected
            hessian[p, p] += np.sum(weight * jacobian * jacobian)
            hessian[q, q] += np.sum(weight)
            hessian[p, q] -= np.sum(weight * jacobian)
            hessian[q, p] = hessian[p, q]
            gradient[p] += np.sum(weight * jacobian * error)
            gradient[q] -= np.sum(weight * error)
        hessian[anchor, anchor] += d["anchor_sigma"] ** -2
        gradient[anchor] += delta[anchor] * d["anchor_sigma"] ** -2
        hessian += d["regularizer_weight"] * np.eye(n)
        gradient += d["regularizer_weight"] * delta
        step = np.linalg.solve(hessian, -gradient)
        delta += step
        if np.max(np.abs(step)) < 1e-6:
            break
    out = scales.copy()
    out[selected] = base * np.exp(delta)
    return out


def correct(run, definition):
    """Per-frame correction sigma (aligned with run['frame_index']) and a record."""
    d = validate_definition(definition)
    selected = keyframes(run, d)
    maps = submaps(run, selected, d)
    associator = Associator(run, d)
    edges = links(run, maps, associator, d)
    scales = np.ones(len(maps))
    for m in range(1, len(maps)):
        size, points = LATEST_SOLVE
        scales = solve(scales, range(max(0, m - size + 1), m + 1), edges, associator, points, d)
        if (m + 1) % PERIODIC_EVERY == 0:
            size, points = PERIODIC_SOLVE
            scales = solve(scales, range(max(0, m - size + 1), m + 1), edges, associator, points, d)
    if d["final_global"]:
        scales = solve(scales, range(len(maps)), edges, associator, GLOBAL_POINTS, d)
    sigma = np.ones(len(run["timestamp_camera"]))
    submap = np.empty(len(sigma), np.int64)
    for m, entry in enumerate(maps):
        sigma[entry["start"] : entry["end"]] = scales[m]
        submap[entry["start"] : entry["end"]] = m
    record = dict(
        frames=len(sigma),
        keyframes=len(selected),
        submaps=len(maps),
        adjacent_links=sum(edge[4] == "adjacent" for edge in edges),
        covisible_links=sum(edge[4] == "covisible" for edge in edges),
        submap_scale_percentiles=dict(
            zip(("p0", "p5", "p50", "p95", "p100"), np.percentile(scales, [0, 5, 50, 95, 100]).tolist())
        ),
    )
    return sigma, submap, record


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def write_correction(run_path, definition, output_dir, base_sigma_path=None, hold_previous=False):
    """Compute and save sigma.npz and correction.json for one run."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    run = load_run(run_path, read_correction(base_sigma_path) if base_sigma_path else None, hold_previous)
    sigma, submap, record = correct(run, definition)
    np.savez(
        output_dir / "sigma.npz",
        frame_index=run["frame_index"],
        timestamp_camera=run["timestamp_camera"],
        runtime_scale=run["runtime_scale"],
        submap=submap,
        sigma=run["base_sigma"] * sigma,
        base_sigma=run["base_sigma"],
        submap_sigma=sigma,
        held=run["held"].astype(np.uint8),
    )
    record.update(
        hold_previous=bool(hold_previous),
        held_frames=int(run["held"].sum()),
        definition=definition,
        module_sha256=sha256(__file__),
        sigma_sha256=sha256(output_dir / "sigma.npz"),
    )
    if base_sigma_path:
        record["base_sigma"] = dict(path=str(Path(base_sigma_path).resolve()), sha256=sha256(base_sigma_path))
    (output_dir / "correction.json").write_text(json.dumps(record, indent=1) + "\n")
    return sigma, record


def read_correction(path):
    """frame_index -> sigma of a saved sigma.npz."""
    data = np.load(path)
    return dict(zip(data["frame_index"].tolist(), data["sigma"].tolist()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run.vistream.h5")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-final-global", action="store_true", help="Step 3 only (sliding windows)")
    parser.add_argument("--base-sigma", type=Path, help="sigma.npz of a correction to start from, e.g. the feature "
                                                        "anchor's; the saved sigma includes it")
    parser.add_argument("--hold-previous", action="store_true",
                        help="a Depth frame without a runtime scale takes the newest earlier frame's")
    args = parser.parse_args(argv)
    definition = dict(DEFAULT_DEFINITION, final_global=not args.no_final_global)
    _, record = write_correction(args.run, definition, args.output_dir, args.base_sigma, args.hold_previous)
    print(json.dumps({k: v for k, v in record.items() if k != "definition"}, indent=1))


if __name__ == "__main__":
    main()
