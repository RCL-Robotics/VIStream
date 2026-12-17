"""Unified output schema shared by every model adapter.

The base ROS node only knows about UnifiedPrediction — it never inspects raw
model output. Each adapter is responsible for translating its model's native
output (different keys, shapes, frame conventions, activation functions, ...)
into this single contract.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class UnifiedPrediction:
    # Required:
    # (S, H, W, 3), aligned to first frame.
    world_points: np.ndarray
    # (S, 3, 4), world-to-camera [R | t].
    extr_w2c: np.ndarray
    # (S, 3, 3), pixel-space intrinsics.
    intr: np.ndarray
    # Optional (S, H, W) uint8 grayscale PointCloud2 intensity field.
    intensity: Optional[np.ndarray]

    # Optional:
    # (S, H, W), camera-z depth in model units.
    depth: Optional[np.ndarray] = None
    # (S, H, W), point-cloud confidence (probability-like).
    conf: Optional[np.ndarray] = None
    # (S, H, W), depth confidence; falls back to `conf` when absent.
    depth_conf: Optional[np.ndarray] = None

    # Diagnostics:
    inference_time_ms: float = 0.0
    model_name: str = "unknown"


def camera_z_depth_from_world_points(
    world_points: np.ndarray, extr_w2c: np.ndarray
) -> np.ndarray:
    """Derive camera-z depth when an adapter exposes only organized world points."""

    points = np.asarray(world_points)
    extrinsics = np.asarray(extr_w2c)
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError(
            "world_points must have shape (S, H, W, 3), got {}".format(points.shape)
        )
    if extrinsics.shape != (points.shape[0], 3, 4):
        raise ValueError(
            "extr_w2c must have shape ({}, 3, 4), got {}".format(
                points.shape[0], extrinsics.shape
            )
        )
    rotation = extrinsics[:, :, :3]
    translation = extrinsics[:, :, 3]
    points_camera = np.einsum("sij,shwj->shwi", rotation, points)
    points_camera += translation[:, None, None, :]
    return points_camera[..., 2].astype(np.float32, copy=False)
