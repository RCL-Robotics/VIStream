import numpy as np


def _confidence_volume(confidence):
    volume = np.asarray(confidence)
    if volume.ndim == 4:
        if volume.shape[-1] != 1:
            raise ValueError("confidence must have shape (S, H, W) or (S, H, W, 1)")
        volume = volume[..., 0]
    elif volume.ndim != 3:
        raise ValueError("confidence must have shape (S, H, W) or (S, H, W, 1)")
    if any(size == 0 for size in volume.shape):
        raise ValueError("confidence dimensions must be non-empty")
    if not np.issubdtype(volume.dtype, np.number) or np.issubdtype(
        volume.dtype, np.complexfloating
    ):
        raise TypeError("confidence must contain real numeric values")
    return volume


def _finite_scalar(value, name):
    scalar = np.asarray(value)
    if scalar.ndim != 0:
        raise ValueError(f"{name} must be a scalar")
    if not np.issubdtype(scalar.dtype, np.number) or np.issubdtype(
        scalar.dtype, np.complexfloating
    ):
        raise TypeError(f"{name} must be numeric")
    try:
        scalar = float(scalar)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be numeric") from error
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    return scalar


def expp1_confidence_to_logit(confidence, epsilon=1e-6):
    """Recover a numerically bounded raw logit from ``1 + exp(logit)`` confidence."""

    volume = _confidence_volume(confidence)
    epsilon = _finite_scalar(epsilon, "epsilon")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    scores = np.full(volume.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(volume) & (volume >= 1.0)
    if valid.any():
        shifted = np.maximum(volume[valid].astype(np.float64) - 1.0, epsilon)
        scores[valid] = np.log(shifted).astype(np.float32)
    return scores


def apply_confidence_gate_to_points(points, gate):
    """Return a point-cloud copy with rejected pixels marked as invalid geometry."""

    point_volume = np.asarray(points)
    gate_volume = _confidence_volume(gate)
    if point_volume.ndim != 4 or point_volume.shape[-1] != 3:
        raise ValueError("points must have shape (S, H, W, 3)")
    if point_volume.shape[:3] != gate_volume.shape:
        raise ValueError(
            f"point and gate shapes do not match: {point_volume.shape[:3]} vs "
            f"{gate_volume.shape}"
        )
    if not np.issubdtype(point_volume.dtype, np.number) or np.issubdtype(
        point_volume.dtype, np.complexfloating
    ):
        raise TypeError("points must contain real numeric values")

    filtered = point_volume.copy()
    accepted = np.isfinite(gate_volume) & (gate_volume > 0.0)
    filtered[~accepted] = 0.0
    return filtered
