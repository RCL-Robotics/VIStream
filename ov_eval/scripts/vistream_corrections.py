#!/usr/bin/env python3
"""map_from_odom: the result of loop closure, and the one rule by which everything reads it.

The estimator's poses live in its odometry frame, which drifts and is never changed. Loop closure, the first step of
the offline refinement (vistream_offline.py), gives for every Depth frame the transform that takes that frame's
odometry pose and its points to the loop-closed map:

    T_map_camera = map_from_odom T_odom_camera        p_map = map_from_odom p_odom

A table holds one transform per Depth frame in camera-time order. Whatever is stamped t takes the newest entry not
after t: a Depth frame its own, anything newer than the table the last one, anything older the first one. An empty
table is the identity, so a consumer without loop closure shows the odometry unchanged.

The table is read from the corrections.npz that the offline refinement writes (timestamp_camera, T_old (odometry),
T_new (map)): map_from_odom = T_new T_old^-1.
"""

import numpy as np

TOLERANCE_S = 1e-5      # two camera timestamps this close are the same frame


class Corrections:
    def __init__(self, stamps=(), transforms=()):
        self.stamps = np.asarray(stamps, dtype=np.float64).reshape(-1)
        self.transforms = np.asarray(transforms, dtype=np.float64).reshape(-1, 4, 4)
        if len(self.stamps) != len(self.transforms) or np.any(np.diff(self.stamps) <= 0):
            raise ValueError("corrections need one transform per timestamp, in time order")

    def __len__(self):
        return len(self.stamps)

    def rows(self, times):
        """Row of the entry each time takes."""
        return np.clip(np.searchsorted(self.stamps, np.asarray(times, dtype=np.float64) + TOLERANCE_S, side="right") - 1,
                       0, None)

    def at(self, times):
        """map_from_odom at one time (4, 4) or at several (n, 4, 4)."""
        if not len(self):
            return np.broadcast_to(np.eye(4), np.shape(times) + (4, 4)).copy()
        return self.transforms[self.rows(times)]

    @classmethod
    def load(cls, path):
        saved = np.load(path)
        return cls(saved["timestamp_camera"], saved["T_new"] @ np.linalg.inv(saved["T_old"]))
