#!/usr/bin/env python3
"""ScaRF-SLAM confidence rule for VIStream Depth frames.

ScaRF-SLAM (ori-drs/ScaRF-SLAM e0a34267, mapping_app.py
_filter_prediction_confidence) filters each batch of keyframes in order: sky,
then range, then confidence, then depth edges. The confidence step drops every
pixel whose confidence is at or below the given percentile of the confidences
still nonzero after the sky and range steps (25 in ScaRF).

VIStream port: a frame's batch is the frame and its batch_frames - 1
predecessors in time (causal), as in vistream_range_filter.py. The pool is the
frame's pixels that survived the earlier steps (the caller's pool mask), and the
threshold is the percentile of the pooled confidences of the whole batch.
HorizonStream confidences are at least 1, so "nonzero" is every pooled pixel.
"""

from collections import deque

import numpy as np


FILTER_TYPE = "scarf_batch_confidence"
DEFAULT_DEFINITION = dict(type=FILTER_TYPE, batch_frames=6, percentile=20.0)


def validate_definition(definition):
    """A complete confidence-rule definition, or an error."""
    if not isinstance(definition, dict) or definition.get("type") != FILTER_TYPE:
        raise ValueError("Prediction filter must have type " + FILTER_TYPE)
    expected = set(DEFAULT_DEFINITION) | {"name"}
    if set(definition) - expected or set(DEFAULT_DEFINITION) - set(definition):
        raise ValueError("Confidence filter needs exactly: " + ", ".join(sorted(expected)))
    frames = definition["batch_frames"]
    if not isinstance(frames, int) or isinstance(frames, bool) or frames < 1:
        raise ValueError("batch_frames must be a positive integer")
    value = definition["percentile"]
    if isinstance(value, bool) or not 0 <= float(value) < 100:
        raise ValueError("percentile must be in [0, 100)")
    return definition


class BatchConfidence:
    """Causal per-frame confidence threshold over the latest batch_frames frames."""

    def __init__(self, definition):
        self.definition = validate_definition(definition)
        self.history = deque(maxlen=definition["batch_frames"])

    def threshold(self, confidences):
        """Add a frame (confidences of its pooled pixels) and return its record:
        the threshold (keep confidence > threshold), pool size and batch frames."""
        self.history.append(np.asarray(confidences, dtype=np.float64).ravel())
        values = np.concatenate(list(self.history))
        values = values[np.isfinite(values) & (values != 0)]
        threshold = (
            float(np.percentile(values, self.definition["percentile"]))
            if len(values)
            else float("inf")
        )
        return dict(
            confidence_threshold=threshold,
            batch_pool_points=len(values),
            batch_frames=len(self.history),
        )
