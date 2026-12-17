#!/usr/bin/env python3
"""Extract the camera-pose sidecar of one complete new VIStream run.

The run must be complete according to its run_manifest.env, and the sidecar
records the SHA-256 of the run.vistream.h5 and capture.bag it was matched
against. GT is never read, and the run directory is never modified.
"""

import argparse
from dataclasses import dataclass
import importlib.metadata
import json
from pathlib import Path
import sys
from typing import List, Mapping, Sequence, Tuple

import h5py
import numpy as np

from evaluate_vistream_reconstruction import sha256_file, write_json_atomic
from vistream_names import CAPTURE_BAG, run_file, topic_aliases


@dataclass(frozen=True)
class ModelPoseSession:
    index: int
    timestamps: np.ndarray
    positions_c0: np.ndarray
    first_message_pose_count: int


def _is_identity_model_w2c(row: np.ndarray) -> bool:
    rotation = row[1:10].reshape(3, 3)
    translation = row[10:13]
    return bool(
        np.linalg.norm(rotation - np.eye(3), ord="fro") < 2.0e-4
        and np.linalg.norm(translation) < 2.0e-4
    )


def _decode_model_pose_message(message: object) -> np.ndarray:
    values = np.asarray(message.data, dtype=np.float64).reshape(-1)
    if len(values) == 0 or len(values) % 17 != 0:
        raise ValueError("model-pose message length must be a positive multiple of 17")
    rows = values.reshape(-1, 17)
    if not np.isfinite(rows).all() or np.any(np.diff(rows[:, 0]) <= 0.0):
        raise ValueError("model-pose message contains invalid or unordered rows")
    return rows


def _nearest_indices(reference: np.ndarray, queries: np.ndarray) -> np.ndarray:
    upper = np.clip(
        np.searchsorted(reference, queries, side="left"), 0, len(reference) - 1
    )
    lower = np.maximum(upper - 1, 0)
    choose_upper = np.abs(reference[upper] - queries) < np.abs(
        reference[lower] - queries
    )
    return np.where(choose_upper, upper, lower)


def select_hdf5_model_pose_session(
    sessions: Sequence[ModelPoseSession],
    hdf5_timestamps: np.ndarray,
    tolerance_s: float,
) -> Tuple[np.ndarray, Mapping[str, object]]:
    target_times = np.asarray(hdf5_timestamps, dtype=np.float64).reshape(-1)
    if len(target_times) < 3 or np.any(np.diff(target_times) <= 0.0):
        raise ValueError("HDF5 reconstruction timestamps must be strictly ordered")
    candidates: List[Tuple[int, float, int, ModelPoseSession, np.ndarray]] = []
    for session in sessions:
        indices = _nearest_indices(target_times, session.timestamps)
        deltas = np.abs(target_times[indices] - session.timestamps)
        keep = deltas <= tolerance_s
        matched_indices = indices[keep]
        if len(matched_indices) < 3 or np.any(np.diff(matched_indices) <= 0):
            continue
        duration = float(session.timestamps[keep][-1] - session.timestamps[keep][0])
        candidates.append(
            (int(np.count_nonzero(keep)), duration, session.index, session, keep)
        )
    if not candidates:
        raise ValueError(
            "no model-pose session matches at least three HDF5 Depth frames"
        )
    _, _, _, selected, keep = max(candidates, key=lambda candidate: candidate[:3])
    rows = np.column_stack((selected.timestamps[keep], selected.positions_c0[keep]))
    return rows, {
        "discovered_session_count": int(len(sessions)),
        "selected_session_index": int(selected.index),
        "selected_session_pose_count": int(len(selected.timestamps)),
        "selected_first_message_pose_count": int(selected.first_message_pose_count),
        "matched_hdf5_depth_pose_count": int(len(rows)),
        "hdf5_timestamp_tolerance_s": float(tolerance_s),
    }


def invert_model_poses(rows):
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :3] = rows[:, 1:10].reshape(-1, 3, 3).transpose(0, 2, 1)
    poses[:, :3, 3] = np.asarray(
        [-r @ t for r, t in zip(poses[:, :3, :3], rows[:, 10:13])]
    )
    return poses


def read_sessions(path, topic):
    import rosbag

    groups, counts, current = [], [], []
    last = -np.inf
    with rosbag.Bag(str(path), "r") as bag:
        for _, message, _ in bag.read_messages(topics=topic_aliases(topic)):
            rows = _decode_model_pose_message(message)
            if current and (
                (len(rows) > 1 and _is_identity_model_w2c(rows[0]))
                or rows[0, 0] <= last
            ):
                groups.append(np.asarray(current))
                current = []
            if not current:
                counts.append(len(rows))
            current.extend(rows)
            last = rows[-1, 0]
    if current:
        groups.append(np.asarray(current))
    sessions = []
    for index, rows in enumerate(groups):
        if len(rows) < 3 or np.any(np.diff(rows[:, 0]) <= 0):
            continue
        poses = invert_model_poses(rows)
        rot = poses[:, :3, :3]
        np.testing.assert_allclose(
            rot.transpose(0, 2, 1) @ rot,
            np.broadcast_to(np.eye(3), rot.shape),
            atol=0.002,
            rtol=0,
        )
        np.testing.assert_allclose(np.linalg.det(rot), 1, atol=0.002, rtol=0)
        sessions.append(
            ModelPoseSession(index, rows[:, 0], poses[:, :3, 3], counts[index])
        )
    return groups, sessions


# The runner appends status lines to run_manifest.env, so the last assignment
# of a key wins; completed.marker is written only after packaging.
COMPLETE_RUN = dict(
    status="complete", serial_completed="true", async_log_validation="passed"
)
RUN_OUTPUTS = ("run.vistream.h5", CAPTURE_BAG)


def read_run_manifest(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def require_complete_run(directory):
    """Return the manifest of a run whose replay, validation and packaging completed."""
    path = directory / "run_manifest.env"
    if not path.is_file():
        raise ValueError("Run has no run_manifest.env: " + str(directory))
    manifest = read_run_manifest(path)
    for key, expected in COMPLETE_RUN.items():
        if manifest.get(key) != expected:
            raise ValueError("Incomplete run: %s=%s" % (key, manifest.get(key)))
    if not (directory / "completed.marker").is_file():
        raise ValueError("Run has no completed.marker: " + str(directory))
    return manifest


def require_complete_artifact(h5):
    if (
        h5.attrs.get("schema_name") != "vistream.run"
        or int(h5.attrs.get("schema_version", 0)) != 1
        or h5.attrs.get("status") != "complete"
    ):
        raise ValueError("Expected a complete vistream.run version 1 artifact")


def match_predictions(groups, sessions, h5, tolerance):
    """One continuous span of eligible VIO/model pairs."""
    rec, track = h5["reconstruction"], h5["tracking"]
    depth_times, times = rec["timestamp_camera"][:], track["timestamp_camera"][:]
    if np.any(np.diff(times) <= 0):
        raise ValueError("Tracking timestamps are not strictly increasing")
    _, selection = select_hdf5_model_pose_session(
        sessions, np.unique(depth_times), tolerance
    )
    full = groups[selection["selected_session_index"]]
    ti = _nearest_indices(times, full[:, 0])
    matched = (np.abs(times[ti] - full[:, 0]) <= tolerance) & track[
        "evaluation_eligible"
    ][:].astype(bool)[ti]
    model_ids = np.flatnonzero(matched)
    if (
        len(model_ids) < 3
        or np.any(np.diff(model_ids) != 1)
        or np.any(np.diff(ti[model_ids]) <= 0)
    ):
        raise ValueError(
            "Selected eligible VIO/model prediction span is not continuous"
        )
    ti = ti[model_ids]
    rows = full[model_ids]
    poses = track["T_G_C"][:][ti]
    # Depth rows may be stored out of time order (late initialization Depth).
    # Depth presence does not choose the span; every matched Depth frame is
    # checked against the matched pose and intrinsics.
    di = _nearest_indices(np.sort(depth_times), rows[:, 0])
    di = np.argsort(depth_times, kind="stable")[di]
    has_depth = np.abs(depth_times[di] - rows[:, 0]) <= tolerance
    matched_di = di[has_depth]
    np.testing.assert_array_equal(rec["T_G_C"][:][matched_di], poses[has_depth])
    k = rec["intrinsics"][:][matched_di]
    np.testing.assert_allclose(
        rows[has_depth, 13:17], k[:, [0, 1, 0, 1], [0, 1, 2, 2]], atol=1e-10, rtol=0
    )
    arrays = dict(
        model_rows=rows,
        model_indices=model_ids,
        timestamps_camera=times[ti],
        timestamps_imu=track["timestamp_imu"][:][ti],
        tracking_indices=ti,
        T_vio=poses,
        T_hs=invert_model_poses(rows),
    )
    return arrays, selection, int(has_depth.sum())


def extract(directory, output, tolerance, topic):
    manifest = require_complete_run(directory)
    inputs = {name: sha256_file(run_file(directory, name)) for name in RUN_OUTPUTS}
    groups, sessions = read_sessions(run_file(directory, CAPTURE_BAG), topic)
    with h5py.File(directory / "run.vistream.h5", "r") as h5:
        require_complete_artifact(h5)
        arrays, selection, depth_frames = match_predictions(
            groups, sessions, h5, tolerance
        )
    output.mkdir(parents=True, exist_ok=False)
    path = output / "poses.npz"
    np.savez_compressed(path, **arrays)
    model_ids = arrays["model_indices"]
    provenance = dict(
        run_dir_name=directory.name,
        inputs=inputs,
        run_manifest={
            key: manifest.get(key)
            for key in (*COMPLETE_RUN, "commit", "branch", "repository_dirty")
        },
        selection=selection,
        output_sha256=sha256_file(path),
        matched_predictions=len(model_ids),
        first_prediction_index=int(model_ids[0]),
        last_prediction_index=int(model_ids[-1]),
        matched_depth_frames=depth_frames,
        gt_used_for_selection=False,
        pose_source="tracking/evaluation_eligible and all consecutive matched model predictions",
        extractor_sha256=sha256_file(Path(__file__)),
        environment=dict(
            python=sys.version,
            packages={n: importlib.metadata.version(n) for n in ["numpy", "h5py"]},
        ),
    )
    write_json_atomic(output / "provenance.json", provenance)
    return provenance


def pose_protocol(path):
    """Tolerance and topic of the pose protocol, directly or as inherited."""
    import yaml

    cfg = yaml.safe_load(path.read_text())
    if "inherits_pose_protocol" in cfg:
        return pose_protocol(path.parent / cfg["inherits_pose_protocol"])
    return cfg["camera_timestamp_tolerance_s"], cfg["model_pose_topic"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New sidecar directory"
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        required=True,
        help="Pose protocol, or a reconstruction protocol inheriting one",
    )
    args = parser.parse_args()
    tolerance, topic = pose_protocol(args.protocol)
    sys.path.append("/opt/ros/noetic/lib/python3/dist-packages")
    provenance = extract(args.run_dir, args.output, tolerance, topic)
    print("EXTRACTED", json.dumps(provenance), flush=True)


if __name__ == "__main__":
    main()
