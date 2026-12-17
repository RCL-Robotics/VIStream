#!/usr/bin/env python3
"""ScaRF-SLAM range rule for VIStream Depth frames.

ScaRF-SLAM (ori-drs/ScaRF-SLAM e0a34267, mapping_app.py
_update_max_distance_for_batch and the range part of
_filter_prediction_confidence) drops, for each batch of keyframes, every pixel
whose depth exceeds

    tau = max(D, median depth of the batch),
    D = min(spacing_multiplier * max(s, minimum_spacing_m), maximum_distance_m),

where s is the median distance between consecutive keyframes of the batch.
Defaults are ScaRF's: 6 keyframes, 20, 0.3 m (its kf_distance) and 50 m.

VIStream port: a frame's batch is the frame and its batch_frames - 1
predecessors in time (causal), s uses their camera centres, and depth is the
frame's metric camera-z Depth. ScaRF thresholds a whole batch at once and
switches its spacing floor to 1 m in open space; neither is reproduced.
"""

from collections import deque

import numpy as np


FILTER_TYPE = "scarf_batch_range"
DEFAULT_DEFINITION = dict(
    type=FILTER_TYPE,
    batch_frames=6,
    spacing_multiplier=20.0,
    minimum_spacing_m=0.3,
    maximum_distance_m=50.0,
)


def validate_definition(definition):
    """A complete range-rule definition with positive parameters, or an error."""
    if not isinstance(definition, dict) or definition.get("type") != FILTER_TYPE:
        raise ValueError("Prediction filter must have type " + FILTER_TYPE)
    expected = set(DEFAULT_DEFINITION) | {"name"}
    if set(definition) - expected or set(DEFAULT_DEFINITION) - set(definition):
        raise ValueError("Range filter needs exactly: " + ", ".join(sorted(expected)))
    frames = definition["batch_frames"]
    if not isinstance(frames, int) or isinstance(frames, bool) or frames < 1:
        raise ValueError("batch_frames must be a positive integer")
    for key in ("spacing_multiplier", "minimum_spacing_m", "maximum_distance_m"):
        value = definition[key]
        if isinstance(value, bool) or not np.isfinite(float(value)) or value <= 0:
            raise ValueError(key + " must be finite and positive")
    return definition


class BatchRange:
    """Causal per-frame range threshold over the latest batch_frames frames."""

    def __init__(self, definition):
        self.definition = validate_definition(definition)
        self.history = deque(maxlen=definition["batch_frames"])

    def threshold(self, centre, depths):
        """Add a frame (camera centre, metric depths of its valid pixels) and
        return its threshold record: tau, D, batch median depth and spacing."""
        self.history.append(
            (np.asarray(centre, dtype=np.float64), np.asarray(depths, dtype=np.float32))
        )
        centres = np.stack([c for c, _ in self.history])
        spacing = (
            float(np.median(np.linalg.norm(np.diff(centres, axis=0), axis=1)))
            if len(centres) > 1
            else 0.0
        )
        d = self.definition
        cap = min(
            d["spacing_multiplier"] * max(spacing, d["minimum_spacing_m"]),
            d["maximum_distance_m"],
        )
        values = np.concatenate([v for _, v in self.history])
        median = float(np.median(values)) if len(values) else 0.0
        return dict(
            threshold_m=max(cap, median),
            distance_cap_m=cap,
            batch_median_depth_m=median,
            spacing_m=spacing,
            batch_frames=len(self.history),
        )
