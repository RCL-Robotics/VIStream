#!/usr/bin/env python3
"""Depth scale state: the estimator's own per-frame Depth scale, replayed for the display flow.

The estimator keeps one log Depth scale per model-inference frame in its window, constrained
by the camera-local model depth at the frame's landmarks (ov_msckf StreamDepthScale.h), and
publishes every state after every update on /vistream_estimator/vistream_depth_scale (layout
vistream.depth-scale.v1): the frame's camera timestamp, chunk id, the newest optimizer frame
of that update, log scale, scale, accepted landmark count, whether the frame had at least
opt_depth_scale_min_landmarks of them, and how many solves observed it.

A frame takes its state once it is `delay_s` old (newest - timestamp >= delay), or as soon
as a record of any frame shows the optimizer has moved past timestamp + delay, so frames
stay in time order and each frame only uses what the estimator had published by then. A
Depth frame without a state (no landmark samples) takes the runtime Pose-derived scale times
the median state / runtime ratio of the last `fallback_memory` frames that had one.

Run as a script on a run file and the capture bag that recorded the topic (capture.bag
beside run.vistream.h5), it replays the records in their recorded order and applies the rule
to every Depth frame with a runtime scale, in time order: a frame takes the newest record of
its state at the moment the rule lets it go. It saves sigma.npz with sigma = state scale /
runtime scale per frame, the per-frame correction format that rescale_vistream_fullres.py and
vistream_submap_scale.py --base-sigma read.

  vistream_depth_scale.py --run run.vistream.h5 --bag capture.bag --output-dir DIR
"""

import argparse
import hashlib
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vistream_names import ESTIMATOR_DEPTH_SCALE_TOPIC, topic_aliases
from vistream_pose_scale import runtime_scale_rows

TOPIC = ESTIMATOR_DEPTH_SCALE_TOPIC
LAYOUT_PREFIX = "vistream.depth-scale.v1"
COLUMNS = ("timestamp_camera", "chunk_id", "newest_timestamp", "log_scale", "scale", "landmarks", "observed", "updates")

DEFAULT_DEFINITION = dict(delay_s=1.0, fallback_memory=25)


@dataclass
class DepthScaleRecord:
    timestamp_camera: float
    chunk_id: int
    newest_timestamp: float
    log_scale: float
    scale: float
    landmarks: int
    observed: bool
    updates: int

    @property
    def age(self):
        return self.newest_timestamp - self.timestamp_camera


def parse_depth_scale_message(message):
    """Decode a std_msgs/Float64MultiArray of layout vistream.depth-scale.v1."""
    label = message.layout.dim[0].label if message.layout.dim else ""
    if not label.startswith(LAYOUT_PREFIX):
        raise ValueError("unexpected depth-scale layout: %r" % label)
    data = np.asarray(message.data, dtype=np.float64)
    if len(data) != len(COLUMNS):
        raise ValueError("depth-scale message has %d values, expected %d" % (len(data), len(COLUMNS)))
    return DepthScaleRecord(float(data[0]), int(round(data[1])), float(data[2]), float(data[3]), float(data[4]),
                            int(round(data[5])), bool(data[6] > 0.5), int(round(data[7])))


def _key(timestamp):
    return int(round(float(timestamp) * 1e6))


class DepthScaleStateSource:
    """Latest state per frame, the delay rule, and the hybrid fallback; feed frames in time order."""

    def __init__(self, definition=None, tolerance_s=1e-5):
        self.definition = dict(DEFAULT_DEFINITION, **(definition or {}))
        self.tolerance = tolerance_s
        self.latest = {}            # frame key -> newest DepthScaleRecord
        self.newest = -np.inf       # newest optimizer frame seen in any record
        self.recent = deque(maxlen=self.definition["fallback_memory"])   # log(state / runtime)

    def add(self, record):
        key = _key(record.timestamp_camera)
        current = self.latest.get(key)
        if current is None or record.newest_timestamp >= current.newest_timestamp:
            self.latest[key] = record
        self.newest = max(self.newest, float(record.newest_timestamp))
        while len(self.latest) > 4000:
            self.latest.pop(next(iter(self.latest)))

    def status(self, timestamp):
        """("ready", record), ("ready", None) when no state will serve this frame, or ("wait", None)."""
        delay = self.definition["delay_s"] - self.tolerance
        record = self.latest.get(_key(timestamp))
        if record is not None and record.age >= delay:
            return "ready", record
        if self.newest >= timestamp + delay:
            return "ready", record
        return "wait", None

    def scale(self, runtime_scale, record, held=False):
        """Return (scale, record dict) for a frame with the runtime scale and its state record (or None).

        ``held`` marks a runtime scale that is an earlier frame's (the estimator gave this frame none):
        it serves the fallback but does not enter the fallback memory."""
        result = dict(runtime_scale=float(runtime_scale))
        if held:
            result["runtime_held"] = True
        if record is not None and np.isfinite(record.scale) and record.scale > 0:
            scale = float(record.scale)
            result.update(source="state", landmarks=int(record.landmarks), observed=bool(record.observed),
                          updates=int(record.updates), age=float(record.age))
            if not held and np.isfinite(runtime_scale) and runtime_scale > 0:
                self.recent.append(np.log(scale / runtime_scale))
        else:
            factor = float(np.exp(np.median(self.recent))) if self.recent else 1.0
            scale = float(runtime_scale) * factor
            result.update(source="fallback", fallback_factor=factor)
        result["scale"] = scale
        return scale, result


def read_records(bag_path, topic=TOPIC):
    """All Depth scale records of a capture bag, in recorded order."""
    import rosbag

    with rosbag.Bag(str(bag_path)) as bag:
        return [parse_depth_scale_message(message) for _, message, _ in bag.read_messages(topics=topic_aliases(topic))]


def run_frame_states(run_path, records, definition=None, tolerance_s=1e-5, hold_previous=False):
    """State scale of every Depth frame of a run file with a valid runtime scale, in time order.

    Replays `records` in their order through DepthScaleStateSource and lets a frame go as soon as its status is
    ready after all records of one update (one newest_timestamp, published together) are in, so each frame takes
    the record the estimator had published when the frame was released. Frames still waiting after the last record take their newest
    record, if any. With hold_previous, a frame the estimator left without a scale joins with the runtime scale
    of the newest earlier frame that has one (vistream_pose_scale.hold_previous_scale). Returns arrays
    frame_index (run row), timestamp_camera, runtime_scale, state_scale, observed (1 when a state was applied,
    0 for the fallback), landmarks, age (record age in s when applied, NaN for the fallback) and held (1 when
    runtime_scale is an earlier frame's)."""
    import h5py

    with h5py.File(str(run_path), "r") as h5:
        index, times, runtime, held = runtime_scale_rows(h5, hold_previous)
    source = DepthScaleStateSource(definition, tolerance_s)
    out = {key: [] for key in ("state_scale", "observed", "landmarks", "age")}

    def let_go(k, record):
        scale, info = source.scale(runtime[k], record, bool(held[k]))
        out["state_scale"].append(scale)
        out["observed"].append(info["source"] == "state")
        out["landmarks"].append(info.get("landmarks", 0))
        out["age"].append(info.get("age", np.nan))

    k = 0
    for i, record in enumerate(records):
        source.add(record)
        if i + 1 < len(records) and records[i + 1].newest_timestamp == record.newest_timestamp:
            continue
        while k < len(times):
            status, ready = source.status(times[k])
            if status != "ready":
                break
            let_go(k, ready)
            k += 1
    for k in range(k, len(times)):
        let_go(k, source.latest.get(_key(times[k])))
    return dict(frame_index=index, timestamp_camera=times, runtime_scale=runtime,
                state_scale=np.asarray(out["state_scale"], np.float64),
                observed=np.asarray(out["observed"], np.uint8),
                landmarks=np.asarray(out["landmarks"], np.int64), age=np.asarray(out["age"], np.float64),
                held=held.astype(np.uint8))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def write_sigma(run_path, bag_path, output_dir, definition=None, hold_previous=False):
    """Save sigma.npz (state / runtime scale per frame) and depth-scale.json for one run file and its capture."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    records = read_records(bag_path)
    frames = run_frame_states(run_path, records, definition, hold_previous=hold_previous)
    sigma = frames["state_scale"] / frames["runtime_scale"]
    np.savez(output_dir / "sigma.npz", sigma=sigma, **frames)
    observed = frames["observed"] > 0
    record = dict(
        type="vistream_depth_scale_state",
        records=len(records),
        frames=int(len(frames["frame_index"])),
        state_frames=int(observed.sum()),
        fallback_frames=int((~observed).sum()),
        hold_previous=bool(hold_previous),
        held_frames=int(frames["held"].sum()),
        median_landmarks=float(np.median(frames["landmarks"][observed])) if observed.any() else 0.0,
        median_age_s=float(np.median(frames["age"][observed])) if observed.any() else None,
        sigma_median=float(np.median(sigma)) if len(sigma) else 1.0,
        definition=dict(DEFAULT_DEFINITION, **(definition or {})),
        run=str(Path(run_path).resolve()),
        bag=str(Path(bag_path).resolve()),
        module_sha256=_sha256(__file__),
        sigma_sha256=_sha256(output_dir / "sigma.npz"),
    )
    (output_dir / "depth-scale.json").write_text(json.dumps(record, indent=1) + "\n")
    return frames, record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run.vistream.h5")
    parser.add_argument("--bag", type=Path, required=True, help="capture bag with " + TOPIC)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hold-previous", action="store_true",
                        help="a Depth frame without a runtime scale takes the newest earlier frame's")
    args = parser.parse_args(argv)
    frames, record = write_sigma(args.run, args.bag, args.output_dir, hold_previous=args.hold_previous)
    if not record["state_frames"]:
        parser.error("no Depth frame received a state; does the capture hold " + TOPIC + "?")
    print(json.dumps({k: v for k, v in record.items() if k != "definition"}, indent=1))


if __name__ == "__main__":
    main()
